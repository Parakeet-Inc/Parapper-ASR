use anyhow::Result;
use std::time::Duration;

pub trait RnntNetwork {
    type State: Clone;

    fn vocabulary_size(&self) -> usize;

    fn initial_state(&self) -> Self::State;
    /// Runs one predictor step.
    ///
    /// # Errors
    ///
    /// Returns an error when the model-specific predictor cannot run.
    fn predictor(&mut self, token: usize, state: &Self::State) -> Result<(Vec<f32>, Self::State)>;

    /// Combines one encoder frame with a predictor output.
    ///
    /// # Errors
    ///
    /// Returns an error when the model-specific joiner cannot run.
    fn joiner(&mut self, encoder_frame: &[f32], predictor: &[f32]) -> Result<Vec<f32>>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct RnntHypothesis<S> {
    pub token_ids: Vec<usize>,
    pub timestamps: Vec<usize>,
    pub state: S,
    pub last_token: Option<usize>,
    pub frame_offset: usize,
}

impl<S> RnntHypothesis<S> {
    #[must_use]
    pub fn new(state: S) -> Self {
        Self {
            token_ids: Vec::new(),
            timestamps: Vec::new(),
            state,
            last_token: None,
            frame_offset: 0,
        }
    }
}

/// A frame-synchronous hypothesis for a stateless two-token RNN-T predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct StatelessRnntHypothesis {
    pub score: f32,
    pub token_ids: Vec<usize>,
    pub timestamps: Vec<usize>,
}

/// Counters for checking stateless RNN-T search and the compact network-output path.
///
/// The ordinary decoder does not read the clock. Call the explicitly profiled
/// entry point to verify backend behavior so production inference keeps its original
/// hot path.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StatelessRnntSearchProfile {
    pub frames: usize,
    pub network_context_rows: usize,
    pub logit_values: usize,
    pub network_output_bytes: usize,
    pub scalar_exp_terms_evaluated: usize,
    pub scalar_exp_terms_skipped: usize,
    pub candidates_generated: usize,
    pub log_softmax: Duration,
    pub top_token_selection: Duration,
}

/// Compact log-probability data returned by a network-side TopK/Gather path.
#[derive(Debug, Clone, PartialEq)]
pub struct StatelessRnntCompactScores {
    /// Top emitting tokens for each unique predictor context row.
    pub top_tokens: Vec<Vec<(usize, f32)>>,
    /// Scores parallel to the requested token IDs for each row.
    pub requested_scores: Vec<Vec<f32>>,
    /// Total bytes transferred from the network session.
    pub network_output_bytes: usize,
}

/// Selects the bounded top-token data structure for diagnostic ablation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StatelessRnntTopTokenAlgorithm {
    /// Search the sorted top list for every vocabulary item.
    BinarySearch,
    /// Reject items below the current floor before searching the sorted list.
    #[default]
    CutoffBinarySearch,
    /// Keep the current worst retained item at a binary-heap root and replace it.
    WorstFirstHeap,
}

/// Selects where joiner logits become log probabilities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StatelessRnntScoreNormalization {
    /// Normalize and overwrite every vocabulary value inside the search.
    FullLogSoftmax,
    /// Retain raw logits and subtract one scalar normalizer only on access.
    #[default]
    SparseLogNormalizer,
    /// Skip terms whose `exp(logit - row_max)` is below `1e-8`.
    SparseLogNormalizerEpsilon1e8,
    /// Skip terms whose `exp(logit - row_max)` is below `1e-7`.
    SparseLogNormalizerEpsilon1e7,
    /// Skip terms whose `exp(logit - row_max)` is below `1e-6`.
    SparseLogNormalizerEpsilon1e6,
    /// The network already returned one log-softmax row per context.
    PrecomputedLogProbabilities,
}

/// Controls which hypothesis identity owns one stateless RNN-T beam slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StatelessRnntPruning {
    /// Keep one acoustic top-1 history for each `(token count, last two tokens)` state.
    #[default]
    StateDominance,
    /// Merge exact full prefixes first, then refill the beam to its requested width.
    FullPrefix,
    /// Select global top-K paths first and merge exact prefixes without refilling, as sherpa does.
    Sherpa,
}

/// Length normalization applied when ranking partial or final hypotheses.
///
/// The initial two-token predictor context remains part of the denominator so
/// `PerToken` preserves the icefall/sherpa final-ranking convention.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StatelessRnntLengthNormalization {
    #[default]
    Raw,
    Quarter,
    Half,
    ThreeQuarters,
    PerToken,
}

impl StatelessRnntLengthNormalization {
    #[must_use]
    pub const fn exponent_quarters(self) -> u8 {
        match self {
            Self::Raw => 0,
            Self::Quarter => 1,
            Self::Half => 2,
            Self::ThreeQuarters => 3,
            Self::PerToken => 4,
        }
    }
}

/// Diagnostic controls for the stateless RNN-T modified beam search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatelessRnntBeamConfig {
    pub beam_size: usize,
    pub initial_context: [i64; 2],
    pub additional_non_emitting_id: Option<usize>,
    pub pruning: StatelessRnntPruning,
    pub deduplicate_contexts: bool,
    pub search_length_normalization: StatelessRnntLengthNormalization,
    pub final_length_normalization: StatelessRnntLengthNormalization,
}

impl StatelessRnntBeamConfig {
    /// The contract used by the `ReazonSpeech` ONNX-producing reference.
    #[must_use]
    pub fn model_reference(beam_size: usize, blank_id: usize) -> Self {
        let blank = token_context_id(blank_id);
        Self {
            beam_size,
            initial_context: [blank, blank],
            additional_non_emitting_id: None,
            pruning: StatelessRnntPruning::StateDominance,
            deduplicate_contexts: true,
            search_length_normalization: StatelessRnntLengthNormalization::Raw,
            final_length_normalization: StatelessRnntLengthNormalization::PerToken,
        }
    }
}

pub(super) fn token_context_id(token_id: usize) -> i64 {
    i64::try_from(token_id).unwrap_or(i64::MAX)
}

/// Scores a batch of two-token predictor contexts against one encoder frame.
///
/// Implementations should return frame-major logits with shape
/// `[contexts.len(), vocab_size]`. Batching is useful on CPU as it avoids one
/// ONNX Runtime call per active hypothesis; it does not assume a GPU provider.
pub trait StatelessRnntNetwork {
    /// Reports whether this network can serve the compact TopK/Gather contract.
    ///
    /// This avoids building dynamic gather requests on the ordinary dense
    /// production path.
    fn supports_compact_log_probabilities(&self) -> bool {
        false
    }

    /// Runs the predictor and joiner for every active context.
    ///
    /// # Errors
    ///
    /// Returns an error when model inference fails.
    fn logits(&mut self, encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>>;

    /// Optionally computes exact `TopK` and selected-token log probabilities
    /// without returning a full vocabulary row to the search implementation.
    ///
    /// `requested_token_ids` includes blank and every token needed for exact
    /// prefix recombination. The default keeps the dense-logit path.
    ///
    /// # Errors
    ///
    /// Returns an error when compact model inference fails.
    fn compact_log_probabilities(
        &mut self,
        _encoder_frame: &[f32],
        _contexts: &[[i64; 2]],
        _requested_token_ids: &[Vec<usize>],
        _emitting_limit: usize,
        _blank_id: usize,
        _additional_non_emitting_id: Option<usize>,
    ) -> Result<Option<StatelessRnntCompactScores>> {
        Ok(None)
    }
}
