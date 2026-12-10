use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};

use super::hotword::{
    HotwordContextGraph, HotwordEntry, HotwordPathKind, HotwordTokenPath, normalize_reading,
};
use crate::{AsrTranscript, asr::contracts::KANARIA};

pub(crate) const FRAME_SHIFT_MS: u32 = KANARIA.encoder_frame_ms;
#[allow(
    clippy::cast_precision_loss,
    reason = "40 ms is exactly representable as f32"
)]
const FRAME_SECONDS: f32 = FRAME_SHIFT_MS as f32 / 1_000.0;

/// Default phrase likelihood multiplier for Kanaria and `ReazonSpeech`.
pub const DEFAULT_HOTWORD_PHRASE_MULTIPLIER: f32 = 100.0;

/// Compiles the same surface and reading token paths used by the native decoder.
///
/// # Errors
///
/// Returns an error if an entry has no valid path or has an invalid score.
pub fn reazon_hotword_graph(
    tokens: &[String],
    entries: &[HotwordEntry],
) -> Result<HotwordContextGraph> {
    let ids = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), id))
        .collect();
    let paths = tokenize_reazon_hotword_entries(entries, &ids, "Kanaria")?;
    HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        paths,
        DEFAULT_HOTWORD_PHRASE_MULTIPLIER,
    )
}

/// Rewrites matching token paths to the configured surface, preserving their time span.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "encoder frame indices use seconds in transcript output"
)]
pub fn transcript_from_tokens_with_hotwords(
    tokens: &[String],
    token_ids: &[usize],
    timestamp_frames: Option<&[usize]>,
    graph: &HotwordContextGraph,
) -> AsrTranscript {
    let matches = graph.find_matches(token_ids);
    let has_timestamps = timestamp_frames.is_some();
    let timestamps = timestamp_frames
        .unwrap_or_default()
        .iter()
        .map(|&frame| frame as f32 * FRAME_SECONDS)
        .collect::<Vec<_>>();
    let mut token_texts = Vec::new();
    let mut output_timestamps = Vec::new();
    let mut output_durations = Vec::new();
    let mut cursor = 0;
    for matched in matches {
        while cursor < matched.start_token {
            token_texts.push(tokens[token_ids[cursor]].clone());
            output_timestamps.push(timestamps.get(cursor).copied().unwrap_or_default());
            output_durations.push(None);
            cursor += 1;
        }
        token_texts.push(matched.surface);
        output_timestamps.push(
            timestamps
                .get(matched.start_token)
                .copied()
                .unwrap_or_default(),
        );
        let start = timestamps
            .get(matched.start_token)
            .copied()
            .unwrap_or_default();
        let end = timestamps
            .get(matched.end_token.saturating_sub(1))
            .copied()
            .unwrap_or(start);
        output_durations.push(Some((end - start).max(0.0) + FRAME_SECONDS));
        cursor = matched.end_token;
    }
    while cursor < token_ids.len() {
        token_texts.push(tokens[token_ids[cursor]].clone());
        output_timestamps.push(timestamps.get(cursor).copied().unwrap_or_default());
        output_durations.push(None);
        cursor += 1;
    }
    let mut transcript = AsrTranscript::from_parts(
        token_texts.concat(),
        token_texts,
        has_timestamps.then_some(output_timestamps.as_slice()),
        None,
    );
    if has_timestamps {
        for (token, duration) in transcript.tokens.iter_mut().zip(output_durations) {
            token.duration_sec = duration;
        }
    }
    transcript
}

pub(crate) fn tokenize_reazon_hotword_entries(
    entries: &[HotwordEntry],
    token_ids: &HashMap<&str, usize>,
    label: &str,
) -> Result<Vec<HotwordTokenPath>> {
    entries
        .iter()
        .enumerate()
        .try_fold(Vec::new(), |mut paths, (entry_id, entry)| {
            if entry.surface.trim().is_empty() {
                bail!("hotword surface must not be empty");
            }
            match tokenize_reazon_hotword_text(&entry.surface, token_ids, "surface", label) {
                Ok(surface_tokens) => paths.push(HotwordTokenPath {
                    tokens: surface_tokens,
                    entry_id,
                    surface: entry.surface.clone(),
                    kind: HotwordPathKind::Surface,
                    phrase_score: entry.phrase_score,
                }),
                Err(error) if entry.readings.is_empty() => return Err(error),
                Err(_) => {}
            }
            for reading in &entry.readings {
                let normalized = normalize_reading(reading);
                if normalized.trim().is_empty() {
                    bail!("hotword reading must not be empty");
                }
                let hiragana_tokens =
                    tokenize_reazon_hotword_text(&normalized, token_ids, "reading", label)?;
                paths.push(HotwordTokenPath {
                    tokens: hiragana_tokens,
                    entry_id,
                    surface: entry.surface.clone(),
                    kind: HotwordPathKind::Reading,
                    phrase_score: entry.phrase_score,
                });
                let katakana = to_katakana(&normalized);
                if katakana != normalized {
                    paths.push(HotwordTokenPath {
                        tokens: tokenize_reazon_hotword_text(
                            &katakana, token_ids, "reading", label,
                        )?,
                        entry_id,
                        surface: entry.surface.clone(),
                        kind: HotwordPathKind::Reading,
                        phrase_score: entry.phrase_score,
                    });
                }
            }
            Ok(paths)
        })
}

fn tokenize_reazon_hotword_text(
    text: &str,
    token_ids: &HashMap<&str, usize>,
    kind: &str,
    label: &str,
) -> Result<Vec<usize>> {
    let tokens = text
        .chars()
        .filter(|character| !character.is_whitespace())
        .map(|character| {
            let token = character.to_string();
            token_ids.get(token.as_str()).copied().ok_or_else(|| {
                anyhow!("{label} hotword {kind} contains out-of-vocabulary character {character:?}")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if tokens.is_empty() {
        bail!("{label} hotword {kind} must contain at least one non-whitespace character");
    }
    Ok(tokens)
}

fn to_katakana(text: &str) -> String {
    text.chars()
        .map(|character| match character {
            '\u{3041}'..='\u{3096}' => char::from_u32(character as u32 + 0x60).unwrap_or(character),
            _ => character,
        })
        .collect()
}
