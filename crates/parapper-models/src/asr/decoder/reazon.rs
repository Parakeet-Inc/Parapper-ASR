use crate::{AsrTranscript, asr::contracts::KANARIA};

use super::{
    hotword::HotwordContextGraph,
    reazon_hotword::{FRAME_SHIFT_MS, transcript_from_tokens_with_hotwords},
    rnnt::{StatelessRnntBeamConfig, StatelessRnntPruning},
};

#[must_use]
pub fn beam_config(
    beam_size: usize,
    initial_context: [i64; 2],
    has_hotwords: bool,
) -> StatelessRnntBeamConfig {
    let mut config = StatelessRnntBeamConfig::model_reference(beam_size, KANARIA.blank_id);
    config.initial_context = initial_context;
    if has_hotwords {
        config.pruning = StatelessRnntPruning::FullPrefix;
    }
    config
}

#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "transcript timestamps are measured in f32 seconds"
)]
pub fn transcript(
    tokens: &[String],
    token_ids: &[usize],
    timestamp_frames: &[usize],
    hotwords: Option<&HotwordContextGraph>,
) -> AsrTranscript {
    if let Some(graph) = hotwords {
        return transcript_from_tokens_with_hotwords(
            tokens,
            token_ids,
            Some(timestamp_frames),
            graph,
        );
    }
    let timestamps = timestamp_frames
        .iter()
        .map(|&frame| frame as f32 * (FRAME_SHIFT_MS as f32 / 1_000.0))
        .collect::<Vec<_>>();
    let pieces = token_ids
        .iter()
        .map(|&id| tokens[id].clone())
        .collect::<Vec<_>>();
    AsrTranscript::from_parts(pieces.concat(), pieces, Some(&timestamps), None)
}
