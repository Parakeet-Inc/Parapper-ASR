use anyhow::{Context, Result};
use parapper_models::asr::backend::reazon_ort::ReazonSpeechOrtAsrEngine;

use super::{
    args::Args,
    audio::{ASR_SAMPLE_RATE, frames_for_millis},
    corpus::JvsSample,
    recognition::{RecognizedTranscript, char_error_rate, normalize_for_jvs_asr_check, transcribe},
};

#[derive(Debug)]
pub(super) struct LegacyInterimEvaluation {
    pub(super) recognized: RecognizedTranscript,
    pub(super) recognized_normalized: String,
    pub(super) cer: f64,
    pub(super) asr_samples: usize,
    pub(super) duplicated_samples: usize,
    pub(super) split_count: usize,
}

struct LegacyInterimAudio {
    audio: Vec<f32>,
    duplicated_samples: usize,
    split_count: usize,
}

pub(super) fn evaluate_legacy_interim_rerecognition(
    asr: &mut ReazonSpeechOrtAsrEngine,
    sample: &JvsSample,
    continuous_audio: &[f32],
    speech_ranges: &[std::ops::Range<usize>],
    expected_normalized: &str,
    args: &Args,
) -> Result<LegacyInterimEvaluation> {
    let scenario = legacy_interim_rerecognition_audio(
        continuous_audio,
        speech_ranges,
        args.interim_result_silence_ms,
        args.turn_check_silence_ms,
    );
    let recognized = transcribe(asr, &scenario.audio)
        .with_context(|| format!("Failed to transcribe legacy interim scenario {}", sample.id))?;
    let recognized_normalized = normalize_for_jvs_asr_check(&recognized.text);
    let cer = char_error_rate(expected_normalized, &recognized_normalized);
    Ok(LegacyInterimEvaluation {
        recognized,
        recognized_normalized,
        cer,
        asr_samples: scenario.audio.len(),
        duplicated_samples: scenario.duplicated_samples,
        split_count: scenario.split_count,
    })
}

fn legacy_interim_rerecognition_audio(
    continuous_audio: &[f32],
    speech_ranges: &[std::ops::Range<usize>],
    interim_result_silence_ms: u32,
    turn_check_silence_ms: u32,
) -> LegacyInterimAudio {
    let interim_result_silence_samples =
        frames_for_millis(ASR_SAMPLE_RATE, interim_result_silence_ms);
    let turn_check_silence_samples = frames_for_millis(ASR_SAMPLE_RATE, turn_check_silence_ms);
    let mut audio = Vec::with_capacity(continuous_audio.len());
    let mut cursor = 0usize;
    let mut duplicated_samples = 0usize;
    let mut split_count = 0usize;

    for pair in speech_ranges.windows(2) {
        let previous = &pair[0];
        let next = &pair[1];
        if previous.end > next.start || next.start > continuous_audio.len() {
            continue;
        }
        let silence = previous.end..next.start;
        let silence_samples = silence.end.saturating_sub(silence.start);
        if silence_samples >= interim_result_silence_samples
            && silence_samples < turn_check_silence_samples
        {
            audio.extend_from_slice(&continuous_audio[cursor..next.start]);
            audio.extend_from_slice(&continuous_audio[silence]);
            duplicated_samples = duplicated_samples.saturating_add(silence_samples);
            split_count = split_count.saturating_add(1);
            cursor = next.start;
        }
    }

    audio.extend_from_slice(&continuous_audio[cursor..]);
    LegacyInterimAudio {
        audio,
        duplicated_samples,
        split_count,
    }
}
