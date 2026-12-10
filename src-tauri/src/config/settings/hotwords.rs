use super::{AsrHotword, normalization::non_empty_trimmed};
use anyhow::{Result, bail};
use unicode_normalization::UnicodeNormalization;

pub(super) fn normalize_asr_hotwords(hotwords: Vec<AsrHotword>) -> Vec<AsrHotword> {
    hotwords
        .into_iter()
        .filter_map(|mut hotword| {
            hotword.surface = non_empty_trimmed(&hotword.surface)?;
            hotword.readings = hotword
                .readings
                .into_iter()
                .filter_map(|reading| non_empty_trimmed(&reading))
                .map(|reading| katakana_to_hiragana(&reading))
                .filter(|reading| !reading.is_empty())
                .collect();
            hotword.readings.sort();
            hotword.readings.dedup();
            hotword.score = hotword
                .score
                .filter(|score| score.is_finite() && *score > 0.0);
            Some(hotword)
        })
        .collect()
}

/// Converts standard full-width katakana to hiragana without changing other
/// scripts.  Keeping this small and dependency-free is sufficient for the
/// persisted Japanese hotword form; the model tokenizer handles the final
/// vocabulary lookup.
fn katakana_to_hiragana(value: &str) -> String {
    value
        .nfkc()
        .map(|character| {
            let code = character as u32;
            if (0x30a1..=0x30f6).contains(&code) {
                char::from_u32(code - 0x60).unwrap_or(character)
            } else {
                character
            }
        })
        .collect()
}

fn normalize_hotword_reading(value: &str) -> String {
    katakana_to_hiragana(value.trim())
}

pub(super) fn validate_asr_hotwords(hotwords: &[AsrHotword]) -> Result<()> {
    let mut paths = Vec::<(String, &str)>::new();
    for (index, hotword) in hotwords.iter().enumerate() {
        let surface = hotword.surface.trim();
        if surface.is_empty() {
            bail!("asr_hotwords[{index}].surface must not be empty");
        }
        paths.push((hotword_path(surface), surface));
        if let Some(score) = hotword.score
            && (!score.is_finite() || score <= 0.0)
        {
            bail!("asr_hotwords[{index}].score must be a finite positive number");
        }
        for (reading_index, reading) in hotword.readings.iter().enumerate() {
            let normalized = normalize_hotword_reading(reading);
            if normalized.is_empty() {
                bail!("asr_hotwords[{index}].readings[{reading_index}] must not be empty");
            }
            paths.push((hotword_path(&normalized), surface));
            let katakana = hiragana_to_katakana(&normalized);
            if katakana != normalized {
                paths.push((hotword_path(&katakana), surface));
            }
        }
    }

    let mut path_owners = std::collections::HashMap::<&str, &str>::new();
    for (path, surface) in &paths {
        if let Some(previous_surface) = path_owners.insert(path, surface)
            && previous_surface != *surface
        {
            bail!(
                "ASR hotword token path {path:?} conflicts between {previous_surface:?} and {surface:?}"
            );
        }
    }
    Ok(())
}

fn hotword_path(value: &str) -> String {
    value
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect()
}

fn hiragana_to_katakana(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            let code = character as u32;
            if (0x3041..=0x3096).contains(&code) {
                char::from_u32(code + 0x60).unwrap_or(character)
            } else {
                character
            }
        })
        .collect()
}
