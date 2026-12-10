use std::path::Path;

use anyhow::{Result, bail};
use parapper_models::asr::{
    AsrEngine as _, AsrModel, AsrPrecision, backend::reazon_ort::ReazonSpeechOrtAsrEngine,
};
use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use super::audio::ASR_SAMPLE_RATE;

const ENCODER_FILE: &str = "encoder-epoch-99-avg-1.int8.onnx";
const DECODER_FILE: &str = "decoder-epoch-99-avg-1.onnx";
const JOINER_FILE: &str = "joiner-epoch-99-avg-1.int8.onnx";
const TOKENS_FILE: &str = "tokens.txt";

pub(super) fn validate_model_dir(model_dir: &Path) -> Result<()> {
    for file_name in [ENCODER_FILE, DECODER_FILE, JOINER_FILE, TOKENS_FILE] {
        let path = model_dir.join(file_name);
        if !path.is_file() {
            bail!("ASR model file not found: {}", path.display());
        }
    }
    Ok(())
}

pub(super) fn create_recognizer(
    model_dir: &Path,
    num_threads: i32,
) -> Result<ReazonSpeechOrtAsrEngine> {
    ReazonSpeechOrtAsrEngine::new(
        model_dir,
        AsrModel::ReazonSpeechK2V2,
        AsrPrecision::Int8Float32,
        num_threads,
    )
}

#[derive(Debug, Clone)]
pub(super) struct RecognizedTranscript {
    pub(super) text: String,
    pub(super) tokens: Vec<RecognizedToken>,
}

impl RecognizedTranscript {
    pub(super) fn first_token_start_sample(&self) -> Option<usize> {
        self.tokens
            .iter()
            .find_map(|token| token.start_sec)
            .map(seconds_to_sample)
    }

    pub(super) fn last_token_end_sample(&self) -> Option<usize> {
        self.tokens
            .iter()
            .filter_map(RecognizedToken::end_sec)
            .next_back()
            .map(seconds_to_sample)
    }

    pub(super) fn token_preview(&self) -> String {
        self.tokens
            .iter()
            .take(8)
            .map(|token| {
                format!(
                    "{:?}@{:?}+{:?}",
                    token.text,
                    token.start_sec.map(seconds_to_sample),
                    token.duration_sec.map(seconds_to_sample)
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(super) fn last_token_preview(&self) -> String {
        let mut tokens = self.tokens.iter().rev().take(8).collect::<Vec<_>>();
        tokens.reverse();
        tokens
            .into_iter()
            .map(|token| {
                format!(
                    "{:?}@{:?}+{:?}",
                    token.text,
                    token.start_sec.map(seconds_to_sample),
                    token.duration_sec.map(seconds_to_sample)
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(super) fn estimate_first_token_from_following_speech_run(
        &self,
        speech_ranges: &[std::ops::Range<usize>],
    ) -> Option<usize> {
        let first = self.tokens.first()?.start_sample()?;
        let second = self.tokens.get(1)?.start_sample()?;
        let second_run = speech_ranges.iter().find(|range| range.contains(&second))?;
        if second_run.contains(&first) {
            return None;
        }

        let points = self
            .tokens
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(index, token)| {
                let sample = token.start_sample()?;
                second_run
                    .contains(&sample)
                    .then_some((index as f64, sample as f64))
            })
            .take(8)
            .collect::<Vec<_>>();
        estimate_y_at_x_zero(&points)
            .map(|sample| sample.clamp(second_run.start, second_run.end.saturating_sub(1)))
    }

    pub(super) fn estimate_last_token_from_previous_speech_run(
        &self,
        speech_ranges: &[std::ops::Range<usize>],
    ) -> Option<usize> {
        let last_index = self.tokens.len().checked_sub(1)?;
        let last = self.tokens.get(last_index)?.start_sample()?;
        let previous_run = self.tokens.iter().rev().find_map(|token| {
            let sample = token.start_sample()?;
            speech_ranges.iter().find(|range| range.contains(&sample))
        })?;
        if previous_run.contains(&last) {
            return None;
        }

        let points = self
            .tokens
            .iter()
            .enumerate()
            .rev()
            .skip(1)
            .filter_map(|(index, token)| {
                let sample = token.start_sample()?;
                previous_run
                    .contains(&sample)
                    .then_some((index as f64, sample as f64))
            })
            .take(8)
            .collect::<Vec<_>>();
        estimate_y_at_x(&points, last_index as f64)?;
        Some(previous_run.end)
    }

    pub(super) fn silence_token_report(
        &self,
        speech_ranges: &[std::ops::Range<usize>],
        audio_len: usize,
    ) -> String {
        let mut tokens = self
            .tokens
            .iter()
            .filter_map(|token| {
                let sample = token.start_sample()?;
                (!is_in_any_range(sample, speech_ranges)).then_some((sample, token.text.as_str()))
            })
            .collect::<Vec<_>>();
        tokens.sort_by_key(|(sample, _)| *sample);
        if tokens.is_empty() {
            return "none".to_string();
        }
        let text = tokens
            .iter()
            .map(|(_, token)| *token)
            .collect::<Vec<_>>()
            .join("");
        let preview = tokens
            .iter()
            .take(16)
            .map(|(sample, token)| format!("{token}@{sample}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "count={} chars={} audio_len={} preview=[{}]",
            tokens.len(),
            text,
            audio_len,
            preview
        )
    }
}

#[derive(Debug, Clone)]
pub(super) struct RecognizedToken {
    pub(super) text: String,
    start_sec: Option<f32>,
    duration_sec: Option<f32>,
}

impl RecognizedToken {
    pub(super) fn start_sample(&self) -> Option<usize> {
        self.start_sec.map(seconds_to_sample)
    }

    fn end_sec(&self) -> Option<f32> {
        let start = self.start_sec?;
        Some(start + self.duration_sec.unwrap_or(0.0).max(0.0))
    }
}

fn seconds_to_sample(seconds: f32) -> usize {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0;
    }
    (seconds * ASR_SAMPLE_RATE as f32).round().max(0.0) as usize
}

fn estimate_y_at_x_zero(points: &[(f64, f64)]) -> Option<usize> {
    estimate_y_at_x(points, 0.0)
}

fn estimate_y_at_x(points: &[(f64, f64)], x: f64) -> Option<usize> {
    if points.len() < 2 {
        return None;
    }
    let n = points.len() as f64;
    let mean_x = points.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = points.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let denominator = points
        .iter()
        .map(|(x, _)| (x - mean_x).powi(2))
        .sum::<f64>();
    if denominator <= f64::EPSILON {
        return None;
    }
    let slope = points
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>()
        / denominator;
    let y = mean_y + slope * (x - mean_x);
    y.is_finite().then_some(y.round().max(0.0) as usize)
}

fn is_in_any_range(sample: usize, ranges: &[std::ops::Range<usize>]) -> bool {
    ranges.iter().any(|range| range.contains(&sample))
}

pub(super) fn transcribe(
    recognizer: &mut ReazonSpeechOrtAsrEngine,
    samples: &[f32],
) -> Result<RecognizedTranscript> {
    let result = recognizer.recognize(samples)?;
    let tokens = result
        .tokens
        .into_iter()
        .map(|token| RecognizedToken {
            text: token.text,
            start_sec: token.start_sec,
            duration_sec: token.duration_sec,
        })
        .collect();
    Ok(RecognizedTranscript {
        text: result.text.trim().to_string(),
        tokens,
    })
}

pub(super) fn normalize_for_jvs_asr_check(text: &str) -> String {
    text.nfkc()
        .filter(|ch| !ch.is_whitespace() && !is_combining_mark(*ch) && !is_ignored_punctuation(*ch))
        .collect()
}

fn is_ignored_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '、' | '。'
            | '，'
            | '．'
            | ','
            | '.'
            | '!'
            | '?'
            | '！'
            | '？'
            | ':'
            | ';'
            | '：'
            | '；'
            | '"'
            | '\''
            | '“'
            | '”'
            | '‘'
            | '’'
            | '('
            | ')'
            | '（'
            | '）'
            | '['
            | ']'
            | '「'
            | '」'
            | '『'
            | '』'
    )
}

pub(super) fn char_error_rate(expected: &str, actual: &str) -> f64 {
    let expected = expected.chars().collect::<Vec<_>>();
    let actual = actual.chars().collect::<Vec<_>>();
    if expected.is_empty() {
        return if actual.is_empty() { 0.0 } else { 1.0 };
    }

    let mut previous = (0..=actual.len()).collect::<Vec<_>>();
    let mut current = vec![0; actual.len() + 1];
    for (expected_index, expected_char) in expected.iter().enumerate() {
        current[0] = expected_index + 1;
        for (actual_index, actual_char) in actual.iter().enumerate() {
            let substitution = usize::from(expected_char != actual_char);
            current[actual_index + 1] = (previous[actual_index + 1] + 1)
                .min(current[actual_index] + 1)
                .min(previous[actual_index] + substitution);
        }
        std::mem::swap(&mut previous, &mut current);
    }

    previous[actual.len()] as f64 / expected.len() as f64
}
