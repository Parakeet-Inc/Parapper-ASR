#[cfg(feature = "vad-ort")]
use std::path::Path;

#[cfg(feature = "vad-ort")]
use anyhow::{Result, anyhow};
#[cfg(feature = "vad-ort")]
use ort::{
    inputs,
    session::Session,
    value::{Tensor, TensorRef},
};
use serde::{Deserialize, Serialize};

#[cfg(feature = "vad-ort")]
use crate::init_onnx_runtime;

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SileroVadContract {
    pub filename: &'static str,
    pub sample_rate_hz: u32,
    pub chunk_samples: usize,
    pub context_samples: usize,
    pub state_shape: [usize; 3],
    pub audio_input: &'static str,
    pub rate_input: &'static str,
    pub state_input: &'static str,
    pub probability_output: &'static str,
    pub state_output: &'static str,
}

impl SileroVadContract {
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn chunk_millis(self) -> u32 {
        ((self.chunk_samples * 1000) / self.sample_rate_hz as usize) as u32
    }

    #[must_use]
    pub const fn input_samples(self) -> usize {
        self.chunk_samples + self.context_samples
    }
}

pub const SILERO: SileroVadContract = SileroVadContract {
    filename: "silero_vad.onnx",
    sample_rate_hz: crate::SAMPLE_RATE_HZ,
    chunk_samples: 512,
    context_samples: 64,
    state_shape: [2, 1, 128],
    audio_input: "input",
    rate_input: "sr",
    state_input: "state",
    probability_output: "output",
    state_output: "stateN",
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VadResult {
    pub probability: f32,
    pub is_speech: bool,
}

pub trait VadEngine: Send {
    /// Calculates speech probability for one audio chunk.
    ///
    /// # Errors
    ///
    /// Returns an error when the concrete VAD model cannot process the chunk.
    fn process(&mut self, samples: &[f32]) -> anyhow::Result<VadResult>;
    fn set_threshold(&mut self, _threshold: f32) {}
}

#[cfg(feature = "vad-ort")]
pub struct OnnxRuntimeSileroVadEngine {
    session: Session,
    state: Vec<f32>,
    context: Vec<f32>,
    threshold: f32,
}

#[cfg(feature = "vad-ort")]
impl OnnxRuntimeSileroVadEngine {
    /// Loads a Silero VAD ONNX model.
    ///
    /// # Errors
    ///
    /// Returns an error when the artifact is missing or the ONNX session cannot be loaded.
    pub fn new(model_path: &Path, threshold: f32) -> Result<Self> {
        init_onnx_runtime();

        if !model_path.is_file() {
            return Err(anyhow!("VAD model not found: {}", model_path.display()));
        }

        let session = Session::builder()
            .map_err(|err| anyhow!("Failed to create VAD session builder: {err}"))?
            .with_intra_threads(1)
            .map_err(|err| anyhow!("Failed to configure VAD session: {err}"))?
            .commit_from_file(model_path)
            .map_err(|err| anyhow!("Failed to load VAD model {}: {err}", model_path.display()))?;

        Ok(Self {
            session,
            state: vec![0.0; SILERO.state_shape.into_iter().product()],
            context: vec![0.0; SILERO.context_samples],
            threshold,
        })
    }
}

#[cfg(feature = "vad-ort")]
impl VadEngine for OnnxRuntimeSileroVadEngine {
    fn process(&mut self, samples: &[f32]) -> Result<VadResult> {
        if samples.is_empty() {
            return Ok(VadResult {
                probability: 0.0,
                is_speech: false,
            });
        }

        let mut chunk = [0.0; SILERO.chunk_samples];
        let copy_len = samples.len().min(SILERO.chunk_samples);
        chunk[..copy_len].copy_from_slice(&samples[..copy_len]);

        let mut input_samples = Vec::with_capacity(SILERO.input_samples());
        input_samples.extend_from_slice(&self.context);
        input_samples.extend_from_slice(&chunk);

        let input = TensorRef::from_array_view((
            [1_usize, SILERO.input_samples()],
            input_samples.as_slice(),
        ))?;
        let sr = Tensor::from_array(((), vec![i64::from(SILERO.sample_rate_hz)]))?;
        let state = TensorRef::from_array_view((SILERO.state_shape, self.state.as_slice()))?;

        let outputs = self.session.run(inputs![
            SILERO.audio_input => input,
            SILERO.rate_input => sr,
            SILERO.state_input => state,
        ])?;

        let (_, out) = outputs
            .get(SILERO.probability_output)
            .ok_or_else(|| anyhow!("Silero did not return its speech probability"))?
            .try_extract_tensor::<f32>()?;
        let (state_shape, state_out) = outputs
            .get(SILERO.state_output)
            .ok_or_else(|| anyhow!("Silero did not return its recurrent state"))?
            .try_extract_tensor::<f32>()?;

        let [probability] = out else {
            return Err(anyhow!("Silero did not return a single speech probability"));
        };
        if !state_shape
            .iter()
            .map(|axis| usize::try_from(*axis).ok())
            .eq(SILERO.state_shape.into_iter().map(Some))
        {
            return Err(anyhow!(
                "Silero returned an unexpected recurrent state shape"
            ));
        }
        self.state.copy_from_slice(state_out);
        self.context
            .copy_from_slice(&chunk[SILERO.chunk_samples - SILERO.context_samples..]);

        Ok(VadResult {
            probability: *probability,
            is_speech: *probability > self.threshold,
        })
    }

    fn set_threshold(&mut self, threshold: f32) {
        self.threshold = threshold;
    }
}

#[cfg(all(test, feature = "vad-ort"))]
mod tests {
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use crate::init_onnx_runtime;

    #[test]
    fn onnx_runtime_initializes_without_hanging() {
        let (sender, receiver) = mpsc::channel();
        let started_at = Instant::now();
        thread::spawn(move || {
            init_onnx_runtime();
            let _ = sender.send(());
        });

        match receiver.recv_timeout(Duration::from_secs(5)) {
            Ok(()) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => {
                panic!(
                    "ONNX Runtime initialization did not finish within {:?}",
                    started_at.elapsed()
                );
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                panic!("ONNX Runtime initialization thread stopped without returning a result");
            }
        }
    }
}
