use crate::decoder::tdt::TDT_DURATIONS;
use anyhow::{Result, bail};

/// One fused prediction-network/joint step of an onnx-asr TDT export.
///
/// The fused graph consumes one encoder frame, the previous label, and the
/// predictor LSTM state in a single call, returning the joint logits together
/// with the state after consuming that label. This shape cannot implement the
/// pinned `TdtNetwork` trait (its `predictor` must return the successor state
/// before the joiner runs), so greedy decoding is mirrored here instead.
pub trait FusedTdtStep {
    type State: Clone;

    fn initial_state(&self) -> Self::State;

    /// Runs one fused step.
    ///
    /// # Errors
    ///
    /// Returns an error when the model-specific fused graph cannot run.
    fn step(
        &mut self,
        encoder_frame: &[f32],
        token: usize,
        state: &Self::State,
    ) -> Result<(Vec<f32>, Self::State)>;

    /// Runs one sparse frontier as a batch.
    ///
    /// The default keeps scripted/reference networks small; the ORT adapter
    /// overrides it with one real batched session invocation.
    ///
    /// # Errors
    ///
    /// Returns an error for mismatched batch cardinalities or a scalar step
    /// failure.
    fn step_batch(
        &mut self,
        encoder_frames: &[Vec<f32>],
        tokens: &[usize],
        states: &[&Self::State],
    ) -> Result<Vec<(Vec<f32>, Self::State)>> {
        if encoder_frames.len() != tokens.len() || tokens.len() != states.len() {
            bail!("fused TDT batch inputs have mismatched lengths");
        }
        encoder_frames
            .iter()
            .zip(tokens)
            .zip(states)
            .map(|((frame, &token), state)| self.step(frame, token, state))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedTdtHypothesis<S> {
    pub score: f32,
    pub token_ids: Vec<usize>,
    pub timestamps: Vec<usize>,
    pub durations: Vec<usize>,
    pub state: S,
    pub last_frame: usize,
}

pub(super) fn split_logits(logits: &[f32], token_classes: usize) -> Result<(&[f32], &[f32])> {
    if logits.len() != token_classes + TDT_DURATIONS.len() {
        bail!(
            "fused TDT joint returned {} logits, expected {} token and {} duration logits",
            logits.len(),
            token_classes,
            TDT_DURATIONS.len()
        );
    }
    Ok(logits.split_at(token_classes))
}
