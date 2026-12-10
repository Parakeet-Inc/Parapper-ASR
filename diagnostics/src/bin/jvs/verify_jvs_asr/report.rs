use std::{fs, path::Path};

use anyhow::{Context, Result, bail};
use serde::Serialize;

use super::{
    args::Args, audio::ASR_SAMPLE_RATE, legacy_interim::LegacyInterimEvaluation,
    recognition::RecognizedTranscript, vad::RawVadFrame,
    verify_jvs_asr_constants::LEGACY_INTERIM_SUMMARY_PREFIX,
};

pub(super) fn finish_report(
    args: &Args,
    evaluated: &[EvaluatedSample],
    plot_records: &[PlotRecord],
) -> Result<()> {
    let total_cer = evaluated.iter().map(|sample| sample.cer).sum::<f64>() / evaluated.len() as f64;
    let exact_count = evaluated
        .iter()
        .filter(|sample| sample.expected_normalized == sample.recognized_normalized)
        .count();
    let exact_rate = exact_count as f64 / evaluated.len() as f64;

    if let Some(path) = &args.plot_json {
        write_plot_json(path, plot_records)?;
        println!("plot json: {}", path.display());
    }

    println!("JVS root: {}", args.jvs_root.display());
    println!("model dir: {}", args.model_dir.display());
    println!("samples: {}", evaluated.len());
    println!(
        "concat size: {}, concat silence: {} ms, trailing silence: {} ms",
        args.concat_size, args.concat_silence_ms, args.trailing_silence_ms
    );
    println!("mean CER: {total_cer:.4}");
    println!(
        "exact normalized match: {exact_count}/{} ({exact_rate:.2})",
        evaluated.len()
    );
    if args.compare_interim_rerecognition {
        print_legacy_interim_summary(evaluated, total_cer);
    }

    for sample in evaluated
        .iter()
        .filter(|sample| args.verbose || sample.expected_normalized != sample.recognized_normalized)
        .take(args.print_failures)
    {
        println!();
        if sample.expected_normalized == sample.recognized_normalized {
            println!("match {} {}", sample.speaker, sample.id);
        } else {
            println!("mismatch {} {}", sample.speaker, sample.id);
        }
        println!(
            "concat audio: {} samples ({:.2} sec)",
            sample.asr_samples,
            sample.asr_samples as f32 / ASR_SAMPLE_RATE as f32
        );
        println!("{}", sample.audio_stats.report());
        for part in &sample.parts {
            println!(
                "  part {} timeline={}..{} source={}Hz/{} samples asr={} samples ({:.2} sec) standalone_CER={:.4}",
                part.id,
                part.timeline_start_sample,
                part.timeline_end_sample,
                part.source_sample_rate,
                part.source_samples,
                part.asr_samples,
                part.asr_samples as f32 / ASR_SAMPLE_RATE as f32,
                part.standalone_cer
            );
            println!("    standalone expected:   {}", part.expected);
            println!(
                "    standalone recognized: {}",
                part.standalone_recognized.text
            );
            println!(
                "    standalone tokens: count={} first={:?} last={:?}",
                part.standalone_recognized.tokens.len(),
                part.standalone_recognized.first_token_start_sample(),
                part.standalone_recognized.last_token_end_sample()
            );
            println!(
                "    standalone first tokens: {}",
                part.standalone_recognized.token_preview()
            );
        }
        println!(
            "concat tokens: count={} first={:?} last={:?}",
            sample.token_count, sample.first_token_start_sample, sample.last_token_end_sample
        );
        println!(
            "raw concat first tokens: {}",
            sample.raw_recognized.token_preview()
        );
        println!(
            "raw concat last tokens: {}",
            sample.raw_recognized.last_token_preview()
        );
        println!(
            "estimated first token from same speech run: {:?}",
            sample
                .raw_recognized
                .estimate_first_token_from_following_speech_run(&sample.speech_ranges())
        );
        println!(
            "estimated last token from same speech run: {:?}",
            sample
                .raw_recognized
                .estimate_last_token_from_previous_speech_run(&sample.speech_ranges())
        );
        println!(
            "timestamp/VAD disagreement range: leading={:?} trailing={:?}",
            sample.timestamp_vad_leading_disagreement(),
            sample.timestamp_vad_trailing_disagreement()
        );
        println!(
            "tokens on VAD silence: {}",
            sample
                .raw_recognized
                .silence_token_report(&sample.speech_ranges(), sample.asr_samples)
        );
        println!(
            "timestamp/VAD disagreement after estimated first token: leading={:?}",
            sample.timestamp_vad_leading_disagreement_after_first_token_estimation()
        );
        if let Some(legacy) = &sample.legacy_interim {
            println!(
                "legacy interim duplicated-padding: splits={} duplicated={} samples asr={} samples ({:.2} sec) CER={:.4}",
                legacy.split_count,
                legacy.duplicated_samples,
                legacy.asr_samples,
                legacy.asr_samples as f32 / ASR_SAMPLE_RATE as f32,
                legacy.cer
            );
            println!("legacy interim recognized: {}", legacy.recognized.text);
            println!(
                "legacy interim normalized: {}",
                legacy.recognized_normalized
            );
        }
        println!("expected:   {}", sample.expected);
        println!("raw recognized: {}", sample.raw_recognized.text);
        println!("recognized: {}", sample.recognized.text);
        println!("expected normalized:   {}", sample.expected_normalized);
        println!("recognized normalized: {}", sample.recognized_normalized);
        println!("CER: {:.4}", sample.cer);
    }

    if total_cer > args.max_cer {
        bail!(
            "JVS ASR mean CER {total_cer:.4} exceeded threshold {:.4}",
            args.max_cer
        );
    }
    if exact_rate < args.min_exact_rate {
        bail!(
            "JVS ASR exact normalized match rate {exact_rate:.4} was below threshold {:.4}",
            args.min_exact_rate
        );
    }

    Ok(())
}

fn print_legacy_interim_summary(evaluated: &[EvaluatedSample], continuous_cer: f64) {
    let legacy = evaluated
        .iter()
        .filter_map(|sample| sample.legacy_interim.as_ref())
        .collect::<Vec<_>>();
    if legacy.is_empty() {
        return;
    }

    let legacy_cer = legacy.iter().map(|sample| sample.cer).sum::<f64>() / legacy.len() as f64;
    let duplicated_samples = legacy
        .iter()
        .map(|sample| sample.duplicated_samples)
        .sum::<usize>();
    let split_count = legacy
        .iter()
        .map(|sample| sample.split_count)
        .sum::<usize>();
    println!(
        "{LEGACY_INTERIM_SUMMARY_PREFIX}: {legacy_cer:.4} (delta {:+.4})",
        legacy_cer - continuous_cer
    );
    println!(
        "legacy interim duplicated-padding splits: {split_count}, duplicated samples: {duplicated_samples}"
    );
}

fn write_plot_json(path: &Path, records: &[PlotRecord]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(records)?;
    fs::write(path, json).with_context(|| format!("Failed to write {}", path.display()))
}

#[derive(Serialize)]
pub(super) struct PlotRecord {
    pub(super) id: String,
    pub(super) expected: String,
    pub(super) raw_text: String,
    pub(super) recognized_text: String,
    pub(super) sample_rate: u32,
    pub(super) vad_threshold: f32,
    pub(super) audio: Vec<f32>,
    pub(super) speech_ranges: Vec<PlotRange>,
    pub(super) raw_vad_frames: Vec<RawVadFrame>,
    pub(super) tokens: Vec<PlotToken>,
}

#[derive(Serialize)]
pub(super) struct PlotRange {
    pub(super) start: usize,
    pub(super) end: usize,
}

#[derive(Serialize)]
pub(super) struct PlotToken {
    pub(super) text: String,
    pub(super) sample: Option<usize>,
}

#[derive(Debug)]
pub(super) struct EvaluatedSample {
    pub(super) speaker: String,
    pub(super) id: String,
    pub(super) expected: String,
    pub(super) recognized: RecognizedTranscript,
    pub(super) raw_recognized: RecognizedTranscript,
    pub(super) expected_normalized: String,
    pub(super) recognized_normalized: String,
    pub(super) cer: f64,
    pub(super) asr_samples: usize,
    pub(super) speech_ranges: Vec<std::ops::Range<usize>>,
    pub(super) parts: Vec<PartDiagnostic>,
    pub(super) audio_stats: AudioStats,
    pub(super) first_token_start_sample: Option<usize>,
    pub(super) last_token_end_sample: Option<usize>,
    pub(super) token_count: usize,
    pub(super) legacy_interim: Option<LegacyInterimEvaluation>,
}

impl EvaluatedSample {
    fn speech_ranges(&self) -> Vec<std::ops::Range<usize>> {
        self.speech_ranges.clone()
    }

    fn timestamp_vad_leading_disagreement(&self) -> Option<std::ops::Range<usize>> {
        let before_sample = self.first_token_start_sample?;
        self.timestamp_vad_leading_disagreement_before(before_sample)
    }

    fn timestamp_vad_leading_disagreement_after_first_token_estimation(
        &self,
    ) -> Option<std::ops::Range<usize>> {
        let before_sample = self
            .raw_recognized
            .estimate_first_token_from_following_speech_run(&self.speech_ranges())?;
        self.timestamp_vad_leading_disagreement_before(before_sample)
    }

    fn timestamp_vad_leading_disagreement_before(
        &self,
        before_sample: usize,
    ) -> Option<std::ops::Range<usize>> {
        leading_gap_before(before_sample, &self.speech_ranges())
    }

    fn timestamp_vad_trailing_disagreement(&self) -> Option<std::ops::Range<usize>> {
        let after_sample = self.last_token_end_sample?;
        if after_sample >= self.asr_samples {
            return None;
        }
        self.speech_ranges
            .iter()
            .find(|range| range.end > after_sample)
            .map(|range| range.start.max(after_sample)..range.end)
            .filter(|range| !range.is_empty())
    }
}

fn leading_gap_before(
    before_sample: usize,
    speech_ranges: &[std::ops::Range<usize>],
) -> Option<std::ops::Range<usize>> {
    if before_sample == 0 {
        return None;
    }
    let previous = speech_ranges
        .iter()
        .filter(|range| range.end <= before_sample)
        .collect::<Vec<_>>();
    if let (Some(first), Some(last)) = (previous.first(), previous.last()) {
        return Some(first.start..last.end).filter(|range| !range.is_empty());
    }
    speech_ranges
        .iter()
        .find(|range| range.start < before_sample && before_sample <= range.end)
        .map(|range| range.start..range.end.min(before_sample))
        .filter(|range| !range.is_empty())
}

#[derive(Debug)]
pub(super) struct AudioStats {
    speech: SignalStats,
    silence: SignalStats,
    silence_ranges: Vec<std::ops::Range<usize>>,
}

impl AudioStats {
    pub(super) fn from_audio_and_speech_ranges(
        audio: &[f32],
        speech_ranges: &[std::ops::Range<usize>],
    ) -> Self {
        let silence_ranges = complement_ranges(audio.len(), speech_ranges);
        Self {
            speech: SignalStats::from_ranges(audio, speech_ranges),
            silence: SignalStats::from_ranges(audio, &silence_ranges),
            silence_ranges,
        }
    }

    fn report(&self) -> String {
        format!(
            "volume speech={} silence={} silence_ranges={}",
            self.speech.report(),
            self.silence.report(),
            self.silence_ranges
                .iter()
                .map(|range| format!("{}..{}", range.start, range.end))
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}

#[derive(Debug)]
struct SignalStats {
    samples: usize,
    rms: f32,
    peak: f32,
    mean_abs: f32,
}

impl SignalStats {
    fn from_ranges(audio: &[f32], ranges: &[std::ops::Range<usize>]) -> Self {
        let mut samples = 0usize;
        let mut sum_square = 0.0f64;
        let mut sum_abs = 0.0f64;
        let mut peak = 0.0f32;
        for range in ranges {
            for sample in &audio[range.start.min(audio.len())..range.end.min(audio.len())] {
                let abs = sample.abs();
                samples += 1;
                sum_square += f64::from(*sample) * f64::from(*sample);
                sum_abs += f64::from(abs);
                peak = peak.max(abs);
            }
        }
        if samples == 0 {
            return Self {
                samples: 0,
                rms: 0.0,
                peak: 0.0,
                mean_abs: 0.0,
            };
        }
        Self {
            samples,
            rms: (sum_square / samples as f64).sqrt() as f32,
            peak,
            mean_abs: (sum_abs / samples as f64) as f32,
        }
    }

    fn report(&self) -> String {
        format!(
            "samples={} rms={:.6} peak={:.6} mean_abs={:.6}",
            self.samples, self.rms, self.peak, self.mean_abs
        )
    }
}

fn complement_ranges(len: usize, ranges: &[std::ops::Range<usize>]) -> Vec<std::ops::Range<usize>> {
    let mut sorted = ranges.to_vec();
    sorted.sort_by_key(|range| range.start);
    let mut complement = Vec::new();
    let mut cursor = 0usize;
    for range in sorted {
        let start = range.start.min(len);
        let end = range.end.min(len);
        if cursor < start {
            complement.push(cursor..start);
        }
        cursor = cursor.max(end);
    }
    if cursor < len {
        complement.push(cursor..len);
    }
    complement
}

#[derive(Debug)]
pub(super) struct PartDiagnostic {
    pub(super) id: String,
    pub(super) source_sample_rate: u32,
    pub(super) source_samples: usize,
    pub(super) asr_samples: usize,
    pub(super) timeline_start_sample: usize,
    pub(super) timeline_end_sample: usize,
    pub(super) expected: String,
    pub(super) standalone_recognized: RecognizedTranscript,
    pub(super) standalone_cer: f64,
}
