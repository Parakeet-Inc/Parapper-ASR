use super::driver_steps::{frames_for_millis, push_silence_chunks};
use crate::core_regression_tests::*;

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};
fn test_env_path(key: &str) -> PathBuf {
    std::env::var_os(key).map_or_else(
        || {
            control_test_dotenv().get(key).map_or_else(
                || {
                    panic!(
                        "{key} must be set in the process environment or a local .env file for this diagnostic test"
                    )
                },
                PathBuf::from,
            )
        },
        PathBuf::from,
    )
}

fn control_test_dotenv() -> &'static HashMap<String, String> {
    static ENV: OnceLock<HashMap<String, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        control_test_dotenv_paths()
            .into_iter()
            .find_map(|path| path.is_file().then(|| parse_dotenv_file(&path)))
            .unwrap_or_default()
    })
}

fn control_test_dotenv_paths() -> [PathBuf; 2] {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("engine crate should be nested under the workspace crates directory");
    [workspace_root.join(".env"), manifest_dir.join(".env")]
}

fn parse_dotenv_file(path: &Path) -> HashMap<String, String> {
    let contents = fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    parse_dotenv_contents(&contents)
}

fn parse_dotenv_contents(contents: &str) -> HashMap<String, String> {
    contents
        .lines()
        .filter_map(parse_dotenv_line)
        .collect::<HashMap<_, _>>()
}

fn parse_dotenv_line(line: &str) -> Option<(String, String)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let line = line.strip_prefix("export ").unwrap_or(line);
    let (key, value) = line.split_once('=')?;
    let key = key.trim();
    if key.is_empty() {
        return None;
    }
    Some((key.to_string(), unquote_dotenv_value(value.trim())))
}

fn unquote_dotenv_value(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .or_else(|| {
            value
                .strip_prefix('\'')
                .and_then(|value| value.strip_suffix('\''))
        })
        .unwrap_or(value)
        .to_string()
}

struct JvsPart {
    id: String,
    text: String,
    samples: Vec<f32>,
    sample_rate: u32,
}

struct FleursPart {
    locale: String,
    wav_path: PathBuf,
    samples: Vec<f32>,
    sample_rate: u32,
}

fn read_jvs_nonparallel_part(id: &str) -> JvsPart {
    let jvs_root = test_env_path("JVS_ROOT");
    let nonpara = jvs_root.join("jvs001").join("nonpara30");
    assert!(
        nonpara.is_dir(),
        "JVS nonparallel directory does not exist: {}",
        nonpara.display()
    );
    let text = read_jvs_transcript(&nonpara.join("transcripts_utf8.txt"), id);
    let wav = read_pcm16_wav_mono_f32(&nonpara.join("wav24kHz16bit").join(format!("{id}.wav")));
    JvsPart {
        id: id.to_string(),
        text,
        samples: wav.0,
        sample_rate: wav.1,
    }
}

fn read_jvs_transcript(path: &Path, id: &str) -> String {
    fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()))
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find_map(|(line_id, text)| (line_id == id).then(|| text.to_string()))
        .unwrap_or_else(|| panic!("JVS transcript id {id} was not found in {}", path.display()))
}

fn read_short_fleurs_dev_parts(locale: &str, count: usize) -> Vec<FleursPart> {
    let fleurs_root = test_env_path("FLEURS_R_ROOT");
    let split_dir = fleurs_root.join(locale).join("dev").join("dev");
    assert!(
        split_dir.is_dir(),
        "FLEURS-R dev wav directory does not exist: {}",
        split_dir.display()
    );
    let mut wav_paths = fs::read_dir(&split_dir)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", split_dir.display()))
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
        })
        .collect::<Vec<_>>();
    wav_paths.sort_by_key(|path| {
        fs::metadata(path)
            .unwrap_or_else(|err| panic!("failed to stat {}: {err}", path.display()))
            .len()
    });

    wav_paths
        .into_iter()
        .take(count)
        .map(|wav_path| read_fleurs_part(locale, wav_path))
        .collect()
}

fn read_fleurs_part(locale: &str, wav_path: PathBuf) -> FleursPart {
    let (samples, sample_rate) = read_pcm16_wav_mono_f32(&wav_path);
    let samples = resample_linear_for_test(&samples, sample_rate, crate::SAMPLE_RATE_HZ);
    FleursPart {
        locale: locale.to_string(),
        wav_path,
        samples,
        sample_rate: crate::SAMPLE_RATE_HZ,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test WAV resampling converts bounded sample positions between integer indices and fractional interpolation weights"
)]
fn resample_linear_for_test(samples: &[f32], source_rate: u32, target_rate: u32) -> Vec<f32> {
    if source_rate == target_rate {
        return samples.to_vec();
    }
    let target_len = (samples.len() as u128 * u128::from(target_rate))
        .div_ceil(u128::from(source_rate)) as usize;
    (0..target_len)
        .map(|index| {
            let position = index as f64 * f64::from(source_rate) / f64::from(target_rate);
            let left = position.floor() as usize;
            let right = (left + 1).min(samples.len().saturating_sub(1));
            let fraction = (position - left as f64) as f32;
            samples.get(left).copied().unwrap_or(0.0) * (1.0 - fraction)
                + samples.get(right).copied().unwrap_or(0.0) * fraction
        })
        .collect()
}

fn read_pcm16_wav_mono_f32(path: &Path) -> (Vec<f32>, u32) {
    let bytes =
        fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    assert!(bytes.len() >= 12, "wav is too short: {}", path.display());
    assert_eq!(
        &bytes[0..4],
        b"RIFF",
        "wav must be RIFF: {}",
        path.display()
    );
    assert_eq!(
        &bytes[8..12],
        b"WAVE",
        "wav must be WAVE: {}",
        path.display()
    );

    let mut cursor = 12;
    let mut channels = None;
    let mut sample_rate = None;
    let mut bits_per_sample = None;
    let mut data = None;
    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = usize::try_from(u32::from_le_bytes(
            bytes[cursor + 4..cursor + 8]
                .try_into()
                .expect("chunk size should have 4 bytes"),
        ))
        .expect("wav chunk size should fit usize");
        cursor += 8;
        let chunk_end = cursor.saturating_add(chunk_size).min(bytes.len());
        match chunk_id {
            b"fmt " => {
                assert!(
                    chunk_size >= 16,
                    "fmt chunk is too small in {}",
                    path.display()
                );
                let audio_format = u16::from_le_bytes(
                    bytes[cursor..cursor + 2]
                        .try_into()
                        .expect("audio format should have 2 bytes"),
                );
                assert_eq!(audio_format, 1, "wav must be PCM: {}", path.display());
                channels = Some(u16::from_le_bytes(
                    bytes[cursor + 2..cursor + 4]
                        .try_into()
                        .expect("channels should have 2 bytes"),
                ));
                sample_rate = Some(u32::from_le_bytes(
                    bytes[cursor + 4..cursor + 8]
                        .try_into()
                        .expect("sample rate should have 4 bytes"),
                ));
                bits_per_sample = Some(u16::from_le_bytes(
                    bytes[cursor + 14..cursor + 16]
                        .try_into()
                        .expect("bits per sample should have 2 bytes"),
                ));
            }
            b"data" => {
                data = Some(cursor..chunk_end);
            }
            _ => {}
        }
        cursor = chunk_end + (chunk_size % 2);
    }

    let channels = channels.expect("wav fmt chunk should define channels");
    let channel_count = usize::from(channels);
    let sample_rate = sample_rate.expect("wav fmt chunk should define sample rate");
    assert_eq!(
        bits_per_sample,
        Some(16),
        "wav must be 16-bit PCM: {}",
        path.display()
    );
    let data = data.unwrap_or_else(|| panic!("wav data chunk not found: {}", path.display()));
    let frame_bytes = channel_count * 2;
    let mut samples = Vec::with_capacity((data.end - data.start) / frame_bytes);
    for frame in bytes[data].chunks_exact(frame_bytes) {
        let mut sum = 0.0_f32;
        for channel in 0..channel_count {
            let offset = channel * 2;
            let sample = i16::from_le_bytes(
                frame[offset..offset + 2]
                    .try_into()
                    .expect("PCM16 sample should have 2 bytes"),
            );
            sum += f32::from(sample) / 32768.0;
        }
        samples.push(sum / f32::from(channels));
    }
    (samples, sample_rate)
}

fn push_jvs_speech_chunks(
    runtime: &mut RecognitionDriver,
    config: &SttEngineConfig,
    samples: &[f32],
    sample_rate: u32,
) {
    let chunk_len = frames_for_millis(sample_rate, config.segmentation.vad_interval_ms);
    for chunk in samples.chunks(chunk_len) {
        runtime.push_vad_frame(chunk, vad(true));
        runtime.step();
    }
}

fn push_fleurs_speech_chunks(
    runtime: &mut RecognitionDriver,
    config: &SttEngineConfig,
    part: &FleursPart,
) {
    push_jvs_speech_chunks(runtime, config, &part.samples, part.sample_rate);
}
fn assert_output_phrase_contains_jvs_parts(output: &PhraseOutputSnapshot, parts: &[JvsPart]) {
    let mut search_from = 0;
    for part in parts {
        assert!(
            output.text.contains(part.text.trim_end_matches('。'))
                || output.text.contains(&part.text),
            "UI text for turn {} segment {} should keep JVS part {} visible\ntext: {}",
            output.turn_id,
            output.segment_id,
            part.id,
            output.text
        );
        let fingerprint = jvs_audio_fingerprint(part);
        let position = find_subsequence_approx(&output.phrase, &fingerprint, search_from)
                .unwrap_or_else(|| {
                    panic!(
                        "UI phrase audio for turn {} segment {} is missing JVS part {} ({} samples); output phrase has {} samples",
                        output.turn_id,
                        output.segment_id,
                        part.id,
                        part.samples.len(),
                        output.phrase.len()
                    )
                });
        search_from = position + fingerprint.len();
    }
}

fn assert_output_phrase_contains_fleurs_parts(output: &PhraseOutputSnapshot, parts: &[FleursPart]) {
    let mut search_from = 0;
    for part in parts {
        for fingerprint in fleurs_audio_fingerprints(part) {
            let position = find_subsequence_approx(&output.phrase, &fingerprint, search_from)
                .unwrap_or_else(|| {
                    panic!(
                        "UI phrase audio for turn {} segment {} is missing FLEURS part {} ({}, {} samples); output phrase has {} samples",
                        output.turn_id,
                        output.segment_id,
                        part.locale,
                        part.wav_path.display(),
                        part.samples.len(),
                        output.phrase.len()
                    )
                });
            search_from = position + fingerprint.len();
        }
    }
}

fn jvs_audio_fingerprint(part: &JvsPart) -> Vec<f32> {
    let len = part.samples.len().min(2048);
    assert!(len > 0, "JVS part {} should not be empty", part.id);
    let start = part.samples.len() / 2 - len / 2;
    part.samples[start..start + len].to_vec()
}

fn fleurs_audio_fingerprints(part: &FleursPart) -> [Vec<f32>; 2] {
    [
        fleurs_audio_fingerprint_at(part, 1, 4),
        fleurs_audio_fingerprint_at(part, 1, 2),
    ]
}

fn fleurs_audio_fingerprint_at(
    part: &FleursPart,
    numerator: usize,
    denominator: usize,
) -> Vec<f32> {
    let len = part.samples.len().min(2048);
    assert!(
        len > 0,
        "FLEURS part {} should not be empty",
        part.wav_path.display()
    );
    let center = part.samples.len().saturating_mul(numerator) / denominator.max(1);
    let start = center
        .saturating_sub(len / 2)
        .min(part.samples.len().saturating_sub(len));
    part.samples[start..start + len].to_vec()
}

fn find_subsequence_approx(haystack: &[f32], needle: &[f32], start: usize) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() || start > haystack.len() - needle.len() {
        return None;
    }
    (start..=haystack.len() - needle.len()).find(|&index| {
        haystack[index..index + needle.len()]
            .iter()
            .zip(needle.iter())
            .all(|(left, right)| (left - right).abs() <= 1.0e-6)
    })
}
#[test]
#[ignore = "requires local JVS corpus; verifies UI output phrase audio coverage, not ASR accuracy"]
fn jvs_ui_phrase_audio_coverage_keeps_each_spoken_part_visible_across_interim_overwrites() {
    // This is a RecognitionSession/UI-output coverage test, not an ASR accuracy test.
    // ASR text is scripted so the assertion can focus on whether each JVS wav part
    // remains present in RecognizedTextOutput.phrase across interim replacement/finalization.
    let part_ids = ["BASIC5000_0408", "BASIC5000_1140"];
    let jvs_parts = part_ids
        .iter()
        .map(|id| read_jvs_nonparallel_part(id))
        .collect::<Vec<_>>();
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .vad_interval_ms(32)
        .turn_check_silence_ms(192)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(64)
        .rerecognize_full_on_complete(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, config) = builder.build();

    push_jvs_speech_chunks(
        &mut runtime,
        &config,
        &jvs_parts[0].samples,
        jvs_parts[0].sample_rate,
    );
    push_silence_chunks(&mut runtime, &config, jvs_parts[0].sample_rate, 2);
    let second_part_first_chunk_len = frames_for_millis(
        jvs_parts[1].sample_rate,
        config.segmentation.vad_interval_ms,
    )
    .min(jvs_parts[1].samples.len());
    runtime.push_vad_frame(
        &jvs_parts[1].samples[..second_part_first_chunk_len],
        vad(true),
    );
    runtime.step();
    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::InterimDisplay);
    asr_handle.complete_next_with_text(&jvs_parts[0].text);
    runtime.step();

    {
        let current_outputs = outputs.lock().expect("outputs should be readable");
        let latest = current_outputs
            .last()
            .expect("interim output should be emitted");
        assert!(!latest.is_final);
        assert_output_phrase_contains_jvs_parts(latest, &jvs_parts[..1]);
    }

    if second_part_first_chunk_len < jvs_parts[1].samples.len() {
        push_jvs_speech_chunks(
            &mut runtime,
            &config,
            &jvs_parts[1].samples[second_part_first_chunk_len..],
            jvs_parts[1].sample_rate,
        );
    }

    push_silence_chunks(
        &mut runtime,
        &config,
        jvs_parts[0].sample_rate,
        chunks_for_ms(jvs_parts[0].sample_rate, config.turn.check_silence_ms),
    );
    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::CompletionCheck);
    asr_handle.complete_next_with_text(&jvs_parts[1].text);
    runtime.step();
    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::Rerecognition);
    let final_text = jvs_parts
        .iter()
        .map(|part| part.text.as_str())
        .collect::<String>();
    asr_handle.complete_next_with_text(&final_text);
    runtime.step();

    let outputs = outputs.lock().expect("outputs should be readable");
    assert_eq!(outputs.len(), 2);
    assert!(!outputs[0].is_final);
    assert!(outputs[1].is_final);
    assert_output_phrase_contains_jvs_parts(&outputs[0], &jvs_parts[..1]);
    assert_output_phrase_contains_jvs_parts(&outputs[1], &jvs_parts[..2]);
    assert!(
        outputs[0].phrase.len() < outputs[1].phrase.len(),
        "UI phrase audio should grow across interim replacement and final: {:?}",
        outputs
            .iter()
            .map(|output| output.phrase.len())
            .collect::<Vec<_>>()
    );
}

#[test]
#[ignore = "requires local FLEURS-R corpus; verifies final saved phrase audio coverage across timing combinations, not ASR accuracy"]
fn fleurs_short_sentence_sequence_final_phrase_keeps_source_audio_in_order_for_timing_matrix() {
    let parts = read_short_fleurs_dev_parts("en_us", FLEURS_MATRIX_PART_COUNT);
    assert_eq!(parts.len(), FLEURS_MATRIX_PART_COUNT);

    for interim_silence_ms in [None, Some(64), Some(128)] {
        for turn_check_silence_ms in [128, 256, 512] {
            for gap_ms in [64, 128, 256] {
                run_fleurs_timing_matrix_case(
                    &parts,
                    FleursTimingCase {
                        interim_silence: interim_silence_ms,
                        turn_check_silence: turn_check_silence_ms,
                        gap: gap_ms,
                    },
                );
            }
        }
    }
}

const FLEURS_MATRIX_PART_COUNT: usize = 3;
const FLEURS_MATRIX_SEGMENT_START_MS: u32 = 128;

#[derive(Clone, Copy)]
struct FleursTimingCase {
    interim_silence: Option<u32>,
    turn_check_silence: u32,
    gap: u32,
}

fn run_fleurs_timing_matrix_case(parts: &[FleursPart], case: FleursTimingCase) {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(case.turn_check_silence)
        .segment_start_speech_ms(FLEURS_MATRIX_SEGMENT_START_MS)
        .interim_display(case.interim_silence.is_some())
        .rerecognize_full_on_complete(true);
    if let Some(interim_silence_ms) = case.interim_silence {
        builder = builder.interim_result_silence_ms(interim_silence_ms);
    }
    let internal_completion_count = usize::from(case.gap >= case.turn_check_silence) * 2;
    let mut decisions = vec![
        TurnDecision {
            is_end_of_turn: false,
            confidence: 0.99,
        };
        internal_completion_count
    ];
    decisions.push(TurnDecision {
        is_end_of_turn: true,
        confidence: 0.99,
    });
    let _ = builder.use_scripted_decisions(decisions);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, config) = builder.build();
    let chunk_len = frames_for_millis(parts[0].sample_rate, config.segmentation.vad_interval_ms);
    let expected_final_len = parts.iter().map(|part| part.samples.len()).sum::<usize>()
        + (chunks_for_ms(parts[0].sample_rate, case.gap) * 2
            + chunks_for_ms(parts[0].sample_rate, case.turn_check_silence))
            * chunk_len;

    push_fleurs_speech_chunks(&mut runtime, &config, &parts[0]);
    push_fleurs_gap_then_next_part(
        &mut runtime,
        &config,
        &asr_handle,
        &parts[1],
        case,
        "fleurs-0",
    );
    push_fleurs_gap_then_next_part(
        &mut runtime,
        &config,
        &asr_handle,
        &parts[2],
        case,
        "fleurs-1",
    );

    push_silence_chunks(
        &mut runtime,
        &config,
        parts[2].sample_rate,
        chunks_for_ms(parts[2].sample_rate, case.turn_check_silence),
    );
    complete_namo_turn_check_asr(
        &mut runtime,
        &asr_handle,
        case,
        "first pass",
        "fleurs final",
    );

    let outputs = outputs.lock().expect("phrase outputs should be readable");
    let final_output = outputs
        .last()
        .expect("final output should be emitted after rerecognition");
    assert!(final_output.is_final);
    assert_eq!(
        final_output.phrase.len(),
        expected_final_len,
        "{}: final phrase audio must contain observed FLEURS audio plus observed silence only",
        case.label()
    );
    assert_output_phrase_contains_fleurs_parts(final_output, parts);
    println!(
        "{} final phrase len={} parts={:?}",
        case.label(),
        final_output.phrase.len(),
        parts
            .iter()
            .map(|part| (part.wav_path.display().to_string(), part.samples.len()))
            .collect::<Vec<_>>()
    );
}

fn push_fleurs_gap_then_next_part(
    runtime: &mut RecognitionDriver,
    config: &SttEngineConfig,
    asr_handle: &ManualAsrHandle,
    next_part: &FleursPart,
    case: FleursTimingCase,
    transcript: &str,
) {
    push_silence_chunks(
        runtime,
        config,
        next_part.sample_rate,
        chunks_for_ms(next_part.sample_rate, case.gap),
    );
    if case.gap >= case.turn_check_silence {
        complete_namo_turn_check_asr(runtime, asr_handle, case, transcript, transcript);
        push_fleurs_speech_chunks(runtime, config, next_part);
        return;
    }
    if case
        .interim_silence
        .is_some_and(|interim_silence_ms| case.gap >= interim_silence_ms)
    {
        push_first_fleurs_speech_chunk(runtime, config, next_part);
        assert_next_asr_kind(asr_handle, AsrTaskKind::InterimDisplay, &case);
        asr_handle.complete_next_with_text(transcript);
        runtime.step();
        push_remaining_fleurs_speech_chunks(runtime, config, next_part);
        return;
    }
    push_fleurs_speech_chunks(runtime, config, next_part);
}

fn complete_namo_turn_check_asr(
    runtime: &mut RecognitionDriver,
    asr_handle: &ManualAsrHandle,
    case: FleursTimingCase,
    completion_text: &str,
    rerecognition_text: &str,
) {
    assert_next_asr_kind(asr_handle, AsrTaskKind::CompletionCheck, &case);
    asr_handle.complete_next_with_text(completion_text);
    runtime.step();
    assert_next_asr_kind(asr_handle, AsrTaskKind::Rerecognition, &case);
    asr_handle.complete_next_with_text(rerecognition_text);
    runtime.step();
}

fn push_first_fleurs_speech_chunk(
    runtime: &mut RecognitionDriver,
    config: &SttEngineConfig,
    part: &FleursPart,
) {
    let chunk_len = frames_for_millis(part.sample_rate, config.segmentation.vad_interval_ms);
    let first_len = chunk_len.min(part.samples.len());
    runtime.push_vad_frame(&part.samples[..first_len], vad(true));
    runtime.step();
}

fn push_remaining_fleurs_speech_chunks(
    runtime: &mut RecognitionDriver,
    config: &SttEngineConfig,
    part: &FleursPart,
) {
    let chunk_len = frames_for_millis(part.sample_rate, config.segmentation.vad_interval_ms);
    if part.samples.len() <= chunk_len {
        return;
    }
    push_jvs_speech_chunks(
        runtime,
        config,
        &part.samples[chunk_len..],
        part.sample_rate,
    );
}

fn assert_next_asr_kind(
    asr_handle: &ManualAsrHandle,
    expected: AsrTaskKind,
    case: &FleursTimingCase,
) {
    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1, "{}", case.label());
    assert_eq!(submitted[0].kind, expected, "{}", case.label());
}

fn chunks_for_ms(sample_rate: u32, ms: u32) -> usize {
    let chunk_len = frames_for_millis(sample_rate, 32);
    frames_for_millis(sample_rate, ms).div_ceil(chunk_len)
}

impl FleursTimingCase {
    fn label(self) -> String {
        format!(
            "interim={:?}ms turn_check={}ms gap={}ms",
            self.interim_silence, self.turn_check_silence, self.gap
        )
    }
}
