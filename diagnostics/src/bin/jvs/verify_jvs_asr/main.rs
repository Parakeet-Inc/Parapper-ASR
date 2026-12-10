#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

//! JVS nonparallel wav を direct ONNX Runtime / `ReazonSpeech` にかける ASR engine 単体評価ツール。
//!
//! この binary は VAD plot、連結 wav、CER、token timestamp の診断用であり、
//! `RecognitionSession` の segmenter / `TurnDraft` / UI output 統合経路は通さない。

mod args;
mod audio;
mod corpus;
mod legacy_interim;
mod recognition;
mod report;
mod vad;

#[path = "../../../verify_jvs_asr_constants.rs"]
mod verify_jvs_asr_constants;

use anyhow::{Context, Result, bail};

use args::Args;
use audio::{
    ASR_SAMPLE_RATE, add_asr_edge_silence, frames_for_millis, read_wav_mono_f32,
    resample_to_asr_rate,
};
use corpus::{collect_jvs_nonparallel_samples, group_samples};
use legacy_interim::evaluate_legacy_interim_rerecognition;
use recognition::{
    char_error_rate, create_recognizer, normalize_for_jvs_asr_check, transcribe, validate_model_dir,
};
use report::{
    AudioStats, EvaluatedSample, PartDiagnostic, PlotRange, PlotRecord, PlotToken, finish_report,
};
use vad::{RawSileroVadEngine, speech_span_from_raw_vad};

const ASR_EDGE_FADE_MS: u32 = 10;

fn main() -> Result<()> {
    let args = Args::parse()?;
    let samples = group_samples(collect_jvs_nonparallel_samples(&args)?, &args);
    if samples.is_empty() {
        bail!(
            "No JVS nonparallel samples found under {}",
            args.jvs_root.display()
        );
    }

    validate_model_dir(&args.model_dir)?;
    let mut recognizer = create_recognizer(&args.model_dir, args.num_threads)?;
    let mut raw_vad = if args.plot_json.is_some() || args.trim_by_vad {
        Some(RawSileroVadEngine::new(
            &args.vad_model,
            args.vad_threshold,
        )?)
    } else {
        None
    };

    let mut evaluated = Vec::new();
    let mut plot_records = Vec::new();
    for sample in samples {
        let mut audio = Vec::new();
        let mut part_diagnostics = Vec::new();
        let mut speech_ranges = Vec::new();
        let mut sample_cursor = 0usize;
        for (index, part) in sample.parts.iter().enumerate() {
            if index > 0 && args.concat_silence_ms > 0 {
                let silence_len = frames_for_millis(ASR_SAMPLE_RATE, args.concat_silence_ms);
                audio.resize(audio.len() + silence_len, 0.0);
                sample_cursor += silence_len;
            }
            let wav = read_wav_mono_f32(&part.wav_path)
                .with_context(|| format!("Failed to read {}", part.wav_path.display()))?;
            let mut resampled = resample_to_asr_rate(&wav.samples, wav.sample_rate)
                .with_context(|| format!("Failed to resample {}", part.wav_path.display()))?;
            if args.trim_by_vad {
                let frames = raw_vad
                    .as_mut()
                    .expect("raw VAD engine must be available when --trim-by-vad is set")
                    .process_audio(&resampled)?;
                if let Some(range) = speech_span_from_raw_vad(&frames, resampled.len()) {
                    resampled = resampled[range].to_vec();
                }
            }
            if args.verbose {
                let standalone_recognized = transcribe(&mut recognizer, &resampled)
                    .with_context(|| format!("Failed to transcribe standalone {}", part.id))?;
                let standalone_expected_normalized = normalize_for_jvs_asr_check(&part.expected);
                let standalone_recognized_normalized =
                    normalize_for_jvs_asr_check(&standalone_recognized.text);
                let standalone_cer = char_error_rate(
                    &standalone_expected_normalized,
                    &standalone_recognized_normalized,
                );
                part_diagnostics.push(PartDiagnostic {
                    id: part.id.clone(),
                    source_sample_rate: wav.sample_rate,
                    source_samples: wav.samples.len(),
                    asr_samples: resampled.len(),
                    timeline_start_sample: sample_cursor,
                    timeline_end_sample: sample_cursor + resampled.len(),
                    expected: part.expected.clone(),
                    standalone_recognized,
                    standalone_cer,
                });
            }
            sample_cursor += resampled.len();
            speech_ranges.push(sample_cursor - resampled.len()..sample_cursor);
            audio.extend(resampled);
        }
        if args.trailing_silence_ms > 0 {
            let silence_len = frames_for_millis(ASR_SAMPLE_RATE, args.trailing_silence_ms);
            audio.resize(audio.len() + silence_len, 0.0);
        }
        if args.asr_edge_silence_ms > 0 {
            add_asr_edge_silence(
                &mut audio,
                &mut speech_ranges,
                args.asr_edge_silence_ms,
                ASR_EDGE_FADE_MS,
            );
        }
        let audio_stats = AudioStats::from_audio_and_speech_ranges(&audio, &speech_ranges);
        let raw_vad_frames = raw_vad
            .as_mut()
            .map(|vad| vad.process_audio(&audio))
            .transpose()?
            .unwrap_or_default();
        let raw_recognized = transcribe(&mut recognizer, &audio)
            .with_context(|| format!("Failed to transcribe {}", sample.id))?;
        let display_transcript = raw_recognized.clone();
        let expected_normalized = normalize_for_jvs_asr_check(&sample.expected);
        let recognized_normalized = normalize_for_jvs_asr_check(&display_transcript.text);
        let legacy_interim = args
            .compare_interim_rerecognition
            .then(|| {
                evaluate_legacy_interim_rerecognition(
                    &mut recognizer,
                    &sample,
                    &audio,
                    &speech_ranges,
                    &expected_normalized,
                    &args,
                )
            })
            .transpose()?;
        let first_token_start_sample = raw_recognized.first_token_start_sample();
        let last_token_end_sample = raw_recognized.last_token_end_sample();
        let token_count = raw_recognized.tokens.len();
        let cer = char_error_rate(&expected_normalized, &recognized_normalized);
        if args.plot_json.is_some() {
            plot_records.push(PlotRecord {
                id: sample.id.clone(),
                expected: sample.expected.clone(),
                raw_text: raw_recognized.text.clone(),
                recognized_text: display_transcript.text.clone(),
                sample_rate: ASR_SAMPLE_RATE,
                vad_threshold: args.vad_threshold,
                audio: audio.clone(),
                speech_ranges: speech_ranges
                    .iter()
                    .map(|range| PlotRange {
                        start: range.start,
                        end: range.end,
                    })
                    .collect(),
                raw_vad_frames,
                tokens: raw_recognized
                    .tokens
                    .iter()
                    .map(|token| PlotToken {
                        text: token.text.clone(),
                        sample: token.start_sample(),
                    })
                    .collect(),
            });
        }
        evaluated.push(EvaluatedSample {
            speaker: sample.speaker,
            id: sample.id,
            expected: sample.expected,
            recognized: display_transcript,
            raw_recognized,
            expected_normalized,
            recognized_normalized,
            cer,
            asr_samples: audio.len(),
            speech_ranges,
            parts: part_diagnostics,
            audio_stats,
            first_token_start_sample,
            last_token_end_sample,
            token_count,
            legacy_interim,
        });
    }

    finish_report(&args, &evaluated, &plot_records)
}
