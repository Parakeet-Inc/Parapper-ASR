// Pinned tensor dimensions fit i64, and frame timestamps are represented as f32 by the ASR API.
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

//! Japanese Parakeet hybrid backend over Parapper's pinned ONNX release.
//!
//! Fast mode runs the extracted CTC head after the same shared encoder used by
//! accuracy mode. Accuracy mode adds the fused TDT `decoder_joint` graph; its
//! CTC head is used for optional hotword admission. There is deliberately no
//! fallback to the legacy monolithic sherpa-layout CTC artifact.
//!
//! Expected model directory layout (from
//! `nadare/parakeet-tdt_ctc-0.6b-ja-onnx-dynamic-int8@ab9073e4`):
//! `encoder-model.int8.onnx`, `decoder_joint-model.onnx`,
//! `ctc-head-model.onnx`, their external tensor data, and `vocab.txt`.

mod engine;
mod fused_tdt;
#[cfg(test)]
mod tests;

pub use engine::{
    FusedPredictorState, FusedTdtJaOrtEngine, HYBRID_CTC_GATE_REQUIRED_FILES,
    HYBRID_REQUIRED_FILES, HybridParakeetJaOrtEngine, OnnxAsrCtcJaOrtEngine, ParakeetJaCtcOutput,
    ParakeetJaDecodingStrategy, ParakeetJaEncodedAudio, ParakeetJaTdtCandidate,
    ParakeetJaTdtDagOrtAsrEngine, SHARED_CTC_REQUIRED_FILES, SharedEncoderCtcJaOrtEngine,
    ctc_gate_hotword_paths, ctc_local_keyword_score, select_ctc_anchor_candidate,
};

pub use fused_tdt::{
    FusedTdtDagConfig, FusedTdtDagResult, FusedTdtDurationExpansion,
    FusedTdtHotwordCandidatePolicy, FusedTdtHypothesis, FusedTdtStep, greedy_fused_tdt,
    variable_width_dag_fused_tdt, variable_width_dag_fused_tdt_with_hotword_policy,
    variable_width_dag_fused_tdt_with_hotwords,
};
