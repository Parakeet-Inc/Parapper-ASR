use std::{collections::VecDeque, path::Path};

use anyhow::{Result, anyhow};
use ort::{inputs, session::Session, value::TensorRef};
use serde::{Deserialize, Serialize};

use crate::{
    init_onnx_runtime,
    nc_contract::UL_UNAS,
    noise_spectrum::{HOP_SIZE, NoiseSpectrum},
};

const CONV_CACHE_LEN: usize = UL_UNAS.conv_cache.shape[1];
const TFA_CACHE_LEN: usize = UL_UNAS.tfa_cache.shape[1];
const INTER_CACHE_LEN: usize = UL_UNAS.inter_cache.shape[1];

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
pub enum NoiseCancellationModel {
    #[serde(rename = "ul_unas")]
    #[default]
    UlUnas,
}

pub trait NoiseCancellationEngine: Send {
    /// Processes one audio chunk.
    ///
    /// # Errors
    ///
    /// Returns an error when the concrete model cannot process the chunk.
    fn process(&mut self, samples: &[f32]) -> Result<Vec<f32>>;

    /// Returns the streaming output delay relative to the input timeline.
    ///
    /// The caller uses this value when VAD consumes enhanced audio while ASR
    /// consumes the corresponding unmodified audio.
    fn output_delay_samples(&self) -> usize;
}

pub struct UlUnasNoiseCancellationEngine {
    session: Session,
    spectrum: NoiseSpectrum,
    next_hop: Vec<f32>,
    pending: VecDeque<f32>,
    conv_cache: Vec<f32>,
    tfa_cache: Vec<f32>,
    inter_cache: Vec<f32>,
}

impl UlUnasNoiseCancellationEngine {
    /// Loads the UL-UNAS noise-cancellation model.
    ///
    /// # Errors
    ///
    /// Returns an error when the model artifact is missing or its ONNX session cannot be loaded.
    pub fn new(model_dir: &Path) -> Result<Self> {
        init_onnx_runtime();

        let model_path = model_dir.join(UL_UNAS.filename);
        if !model_path.is_file() {
            return Err(anyhow!(
                "Noise cancellation model not found: {}",
                model_path.display()
            ));
        }

        let mut builder = Session::builder()
            .map_err(|err| anyhow!("Failed to create UL-UNAS session builder: {err}"))?
            .with_intra_threads(1)
            .map_err(|err| anyhow!("Failed to configure UL-UNAS session: {err}"))?
            .with_inter_threads(1)
            .map_err(|err| anyhow!("Failed to configure UL-UNAS inter-op threads: {err}"))?
            .with_parallel_execution(false)
            .map_err(|err| anyhow!("Failed to configure UL-UNAS execution mode: {err}"))?
            .with_intra_op_spinning(false)
            .map_err(|err| anyhow!("Failed to configure UL-UNAS intra-op spinning: {err}"))?
            .with_inter_op_spinning(false)
            .map_err(|err| anyhow!("Failed to configure UL-UNAS inter-op spinning: {err}"))?;
        let session = builder.commit_from_file(&model_path).map_err(|err| {
            anyhow!(
                "Failed to load UL-UNAS model {}: {err}",
                model_path.display()
            )
        })?;

        Ok(Self {
            session,
            spectrum: NoiseSpectrum::new(),
            next_hop: Vec::with_capacity(HOP_SIZE),
            pending: VecDeque::new(),
            conv_cache: vec![0.0; CONV_CACHE_LEN],
            tfa_cache: vec![0.0; TFA_CACHE_LEN],
            inter_cache: vec![0.0; INTER_CACHE_LEN],
        })
    }

    fn process_frame(&mut self, next_hop: &[f32]) -> Result<Vec<f32>> {
        let spectrum = self.spectrum.analyze(next_hop)?;
        let enhanced = self.run_model(&spectrum)?;
        self.spectrum.synthesize(&enhanced)
    }

    fn run_model(&mut self, mix: &[f32]) -> Result<Vec<f32>> {
        let mix = TensorRef::from_array_view((UL_UNAS.spectrum_shape(), mix))?;
        let conv_cache =
            TensorRef::from_array_view((UL_UNAS.conv_cache.shape, self.conv_cache.as_slice()))?;
        let tfa_cache =
            TensorRef::from_array_view((UL_UNAS.tfa_cache.shape, self.tfa_cache.as_slice()))?;
        let inter_cache =
            TensorRef::from_array_view((UL_UNAS.inter_cache.shape, self.inter_cache.as_slice()))?;

        let outputs = self.session.run(inputs![
            UL_UNAS.spectrum_input => mix,
            UL_UNAS.conv_cache.input => conv_cache,
            UL_UNAS.tfa_cache.input => tfa_cache,
            UL_UNAS.inter_cache.input => inter_cache,
        ])?;

        let read_output = |name: &str, expected_shape: &[usize]| {
            let (shape, data) = outputs
                .get(name)
                .ok_or_else(|| anyhow!("UL-UNAS did not return {name}"))?
                .try_extract_tensor::<f32>()?;
            if !shape
                .iter()
                .map(|axis| usize::try_from(*axis).ok())
                .eq(expected_shape.iter().copied().map(Some))
            {
                return Err(anyhow!(
                    "UL-UNAS returned unexpected {name} shape: {shape:?}"
                ));
            }
            Ok(data)
        };
        let enhanced = read_output(UL_UNAS.spectrum_output, &UL_UNAS.spectrum_shape())?;
        let conv_cache = read_output(UL_UNAS.conv_cache.output, &UL_UNAS.conv_cache.shape)?;
        let tfa_cache = read_output(UL_UNAS.tfa_cache.output, &UL_UNAS.tfa_cache.shape)?;
        let inter_cache = read_output(UL_UNAS.inter_cache.output, &UL_UNAS.inter_cache.shape)?;
        self.conv_cache.copy_from_slice(conv_cache);
        self.tfa_cache.copy_from_slice(tfa_cache);
        self.inter_cache.copy_from_slice(inter_cache);

        Ok(enhanced.to_vec())
    }
}

impl NoiseCancellationEngine for UlUnasNoiseCancellationEngine {
    fn process(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }

        self.pending.extend(samples.iter().copied());
        let mut output = Vec::with_capacity(samples.len());
        while self.pending.len() >= HOP_SIZE {
            let mut next_hop = std::mem::take(&mut self.next_hop);
            next_hop.clear();
            next_hop.extend(self.pending.drain(..HOP_SIZE));
            output.extend(self.process_frame(&next_hop)?);
            self.next_hop = next_hop;
        }
        Ok(output)
    }

    fn output_delay_samples(&self) -> usize {
        UL_UNAS.output_delay_samples()
    }
}
