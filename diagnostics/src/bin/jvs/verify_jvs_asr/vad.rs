use std::path::Path;

use anyhow::{Result, anyhow, bail};
use ort::{
    execution_providers::CPUExecutionProvider,
    inputs,
    session::Session,
    value::{Tensor, TensorRef},
};
use serde::Serialize;

use super::audio::ASR_SAMPLE_RATE;

const SILERO_CHUNK_SAMPLES: usize = 512;
const SILERO_CONTEXT_SAMPLES: usize = 64;
const SILERO_INPUT_SAMPLES: usize = SILERO_CONTEXT_SAMPLES + SILERO_CHUNK_SAMPLES;
const SILERO_STATE_LEN: usize = 2 * 128;

#[derive(Debug, Clone, Serialize)]
pub(super) struct RawVadFrame {
    start: usize,
    end: usize,
    probability: f32,
    is_speech: bool,
}

pub(super) struct RawSileroVadEngine {
    session: Session,
    state: Vec<f32>,
    context: Vec<f32>,
    threshold: f32,
}

impl RawSileroVadEngine {
    pub(super) fn new(model_path: &Path, threshold: f32) -> Result<Self> {
        if !model_path.is_file() {
            bail!("VAD model not found: {}", model_path.display());
        }

        ort::init()
            .with_name("verify_jvs_asr")
            .with_telemetry(false)
            .with_execution_providers([CPUExecutionProvider::default().build()])
            .commit();

        let session = Session::builder()
            .map_err(|err| anyhow!("Failed to create VAD session builder: {err}"))?
            .with_intra_threads(1)
            .map_err(|err| anyhow!("Failed to configure VAD session: {err}"))?
            .commit_from_file(model_path)
            .map_err(|err| anyhow!("Failed to load VAD model {}: {err}", model_path.display()))?;

        Ok(Self {
            session,
            state: vec![0.0; SILERO_STATE_LEN],
            context: vec![0.0; SILERO_CONTEXT_SAMPLES],
            threshold,
        })
    }

    pub(super) fn process_audio(&mut self, audio: &[f32]) -> Result<Vec<RawVadFrame>> {
        self.reset_state();
        let mut frames = Vec::new();
        for start in (0..audio.len()).step_by(SILERO_CHUNK_SAMPLES) {
            let end = (start + SILERO_CHUNK_SAMPLES).min(audio.len());
            let probability = self.process_chunk(&audio[start..end])?;
            frames.push(RawVadFrame {
                start,
                end,
                probability,
                is_speech: probability > self.threshold,
            });
        }
        Ok(frames)
    }

    fn reset_state(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    fn process_chunk(&mut self, samples: &[f32]) -> Result<f32> {
        if samples.is_empty() {
            return Ok(0.0);
        }

        let mut chunk = [0.0; SILERO_CHUNK_SAMPLES];
        chunk[..samples.len()].copy_from_slice(samples);

        let mut input_samples = Vec::with_capacity(SILERO_INPUT_SAMPLES);
        input_samples.extend_from_slice(&self.context);
        input_samples.extend_from_slice(&chunk);

        let input = TensorRef::from_array_view((
            [1_usize, SILERO_INPUT_SAMPLES],
            input_samples.as_slice(),
        ))?;
        let sr = Tensor::from_array(((), vec![i64::from(ASR_SAMPLE_RATE)]))?;
        let state = TensorRef::from_array_view(([2_usize, 1, 128], self.state.as_slice()))?;

        let outputs = self.session.run(inputs![
            "input" => input,
            "sr" => sr,
            "state" => state,
        ])?;

        let (_, out) = outputs[0].try_extract_tensor::<f32>()?;
        let (_, state_out) = outputs[1].try_extract_tensor::<f32>()?;

        if state_out.len() == self.state.len() {
            self.state.copy_from_slice(state_out);
        }
        self.context
            .copy_from_slice(&chunk[SILERO_CHUNK_SAMPLES - SILERO_CONTEXT_SAMPLES..]);

        Ok(out.first().copied().unwrap_or(0.0))
    }
}

pub(super) fn speech_span_from_raw_vad(
    frames: &[RawVadFrame],
    audio_len: usize,
) -> Option<std::ops::Range<usize>> {
    let first = frames.iter().find(|frame| frame.is_speech)?;
    let last = frames.iter().rev().find(|frame| frame.is_speech)?;
    Some(first.start.min(audio_len)..last.end.min(audio_len)).filter(|range| !range.is_empty())
}
