mod audio;
mod manifest;
mod parakeet_ja;
mod reazon;
mod records;
mod runner;
mod transcriber;

#[cfg(test)]
mod tests;

pub use audio::{CanonicalWav, CanonicalWavError, decode_canonical_pcm16_wav};
pub use manifest::{
    AudioFormatContract, DatasetIdentity, DerivedAudio, ManifestValidationError,
    NormalizationIdentity, ReferenceText, RunnerManifestV1, RunnerSampleV1,
};
pub use parakeet_ja::run_parakeet_ja_accuracy_sweep;
pub use parapper_models::asr::backend::parakeet_ja::{
    FusedTdtDagConfig, FusedTdtDurationExpansion, FusedTdtHotwordCandidatePolicy,
    FusedTdtJaOrtEngine, HybridParakeetJaOrtEngine, OnnxAsrCtcJaOrtEngine,
    ParakeetJaDecodingStrategy, ctc_gate_hotword_paths, select_ctc_anchor_candidate,
};
pub use reazon::run_reazon_accuracy_sweep;
pub use records::{EvalRecordV1, EvalRunSummary};
pub use runner::run_manifest;
pub use transcriber::{CachedParakeetJaTranscriber, CachedReazonTranscriber, EvalTranscriber};
