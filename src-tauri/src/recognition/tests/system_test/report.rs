use std::{fs, path::PathBuf};

use parapper_stt_engine::transcription::{route::RecognitionRoute, task::AsrTaskKind};

use super::{
    asr_recording::AsrRequestRecord,
    matrix::{
        FLEURS_SYSTEM_EDGE_SILENCE_MS, FLEURS_SYSTEM_FINAL_FLUSH_MS,
        FLEURS_SYSTEM_SEGMENT_START_MS, FLEURS_SYSTEM_VAD_INTERVAL_MS, FleursInputPartSummary,
        FleursMatrixSummary, FleursTimingMatrixCase, SystemTurnDetector,
    },
};
use crate::{
    audio::ASR_SAMPLE_RATE,
    config::{AsrLanguage, AsrModel},
    recognition::SegmentCloseReason,
};

#[test]
fn fleurs_matrix_report_persistence_writes_timestamped_and_latest_reports() {
    let text_report = "FLEURS persistence smoke report\n";
    let record = AsrRequestRecord {
        sequence: 1,
        request_id: 42,
        kind: AsrTaskKind::Rerecognition,
        turn_id: Some(7),
        revision: 3,
        first_segment_id: Some(11),
        last_segment_id: Some(12),
        route: RecognitionRoute::from_model(AsrModel::ReazonSpeechK2V2),
        detected_language: Some("ja".to_string()),
        close_reason: Some(SegmentCloseReason::EndSilenceReached),
        range_start: 0,
        range_end: 3200,
        audio_len: 3200,
        source_audio_len: 3000,
        vad_frames: 10,
        source_vad_frames: 9,
        audio_hash: 0xabcd,
        elapsed_millis: 123,
        status: "ok".to_string(),
        text: "保存テスト".to_string(),
    };
    let summaries = vec![FleursMatrixSummary {
        scenario: "persistence_smoke_scenario".to_string(),
        turn_detector: SystemTurnDetector::Namo,
        primary_model: AsrModel::ReazonSpeechK2V2,
        enabled_models: vec![AsrModel::ReazonSpeechK2V2],
        multilingual: false,
        case: FleursTimingMatrixCase {
            interim_silence_ms: Some(64),
            turn_check_silence_ms: 512,
            join_gap_ms: 128,
        },
        input_parts: vec![FleursInputPartSummary {
            locale: "ja_jp".to_string(),
            wav_path: PathBuf::from("fleurs-r/ja_jp/dev/dev/sample.wav"),
            samples: 1600,
        }],
        input_samples: 6400,
        vad_frames: 20,
        speech_frames: 10,
        max_vad_probability: 0.9,
        asr_request_count: 1,
        output_count: 1,
        final_output_count: 1,
        final_text: "保存テスト".to_string(),
        final_phrase_samples: 3000,
        final_rerecognition: Some(record.clone()),
        rerecognitions: vec![record],
        route_models: vec![AsrModel::ReazonSpeechK2V2],
    }];
    let saved_paths = save_fleurs_matrix_report("persistence-smoke", &summaries, text_report);

    assert!(
        saved_paths.text.is_file(),
        "timestamped text report should be saved: {}",
        saved_paths.text.display()
    );
    assert!(
        saved_paths.json.is_file(),
        "timestamped JSON report should be saved: {}",
        saved_paths.json.display()
    );
    assert_eq!(
        fs::read_to_string(&saved_paths.latest_text)
            .expect("latest text report should be readable"),
        text_report
    );

    let latest_json = fs::read_to_string(&saved_paths.latest_json)
        .expect("latest JSON report should be readable");
    let latest_json: serde_json::Value =
        serde_json::from_str(&latest_json).expect("latest JSON report should parse");
    assert_eq!(latest_json["schema_version"].as_u64(), Some(1));
    assert_eq!(latest_json["label"].as_str(), Some("persistence-smoke"));
    assert_eq!(latest_json["scenario_count"].as_u64(), Some(1));
    assert_eq!(
        latest_json["summaries"][0]["comparison_key"].as_str(),
        Some(
            "scenario=persistence_smoke_scenario|td=Namo|primary=ReazonSpeechK2V2|enabled=ReazonSpeechK2V2|multilingual=false|interim=64|turn_check=512|join_gap=128"
        )
    );
    assert_eq!(
        latest_json["summaries"][0]["rerecognitions"][0]["audio_hash_hex"].as_str(),
        Some("000000000000abcd")
    );
}

pub(super) fn print_asr_request_record(record: &AsrRequestRecord) {
    println!(
        "asr[{seq}]: id={id} kind={kind:?} turn={turn:?} rev={rev} segments={first:?}->{last:?} route={language:?}/{model:?} detected={detected:?} close={close:?} range={start}..{end} audio={audio} ({audio_sec:.2}s) source={source} vad={vad}/{source_vad} hash={hash:016x} elapsed={elapsed}ms status={status} text={text}",
        seq = record.sequence,
        id = record.request_id,
        kind = record.kind,
        turn = record.turn_id,
        rev = record.revision,
        first = record.first_segment_id,
        last = record.last_segment_id,
        language = record.route.language,
        model = record.route.model(),
        detected = record.detected_language,
        close = record.close_reason,
        start = record.range_start,
        end = record.range_end,
        audio = record.audio_len,
        audio_sec = seconds(record.audio_len),
        source = record.source_audio_len,
        vad = record.vad_frames,
        source_vad = record.source_vad_frames,
        hash = record.audio_hash,
        elapsed = record.elapsed_millis,
        status = record.status,
        text = one_line(&record.text)
    );
}

pub(super) fn print_fleurs_matrix_report(label: &str, summaries: &[FleursMatrixSummary]) {
    let report = format_fleurs_matrix_report(label, summaries);
    print!("{report}");
    let saved_paths = save_fleurs_matrix_report(label, summaries, &report);
    println!(
        "report_saved: text={} json={} latest_text={} latest_json={}",
        saved_paths.text.display(),
        saved_paths.json.display(),
        saved_paths.latest_text.display(),
        saved_paths.latest_json.display()
    );
}

fn format_fleurs_matrix_report(label: &str, summaries: &[FleursMatrixSummary]) -> String {
    use std::fmt::Write as _;

    let mut report = String::new();
    report.push('\n');
    writeln!(
        &mut report,
        "===== FLEURS {label} VAD+ASR matrix report ====="
    )
    .expect("writing FLEURS text report header should not fail");
    writeln!(&mut report, "scenario_count={}", summaries.len())
        .expect("writing FLEURS text report count should not fail");
    for summary in summaries {
        let final_rerecognition = summary.final_rerecognition.as_ref().map_or_else(
            || "none".to_string(),
            |record| {
                format!(
                    "{} samples ({:.2}s) hash={:016x}",
                    record.audio_len,
                    seconds(record.audio_len),
                    record.audio_hash
                )
            },
        );
        writeln!(
            &mut report,
            "report: scenario={} td={} primary_model={:?} enabled_models={:?} case={} input={} ({:.2}s) vad={}/{} max_vad={:.4} asr_requests={} rerecognitions={} routes={:?} outputs={}/{} final_phrase={} ({:.2}s) final_rerecognition={} final_text={}",
            summary.scenario,
            summary.turn_detector.label(),
            summary.primary_model,
            summary.enabled_models,
            summary.case.label(),
            summary.input_samples,
            seconds(summary.input_samples),
            summary.speech_frames,
            summary.vad_frames,
            summary.max_vad_probability,
            summary.asr_request_count,
            summary.rerecognitions.len(),
            summary.route_models,
            summary.final_output_count,
            summary.output_count,
            summary.final_phrase_samples,
            seconds(summary.final_phrase_samples),
            final_rerecognition,
            one_line(&summary.final_text)
        )
        .expect("writing FLEURS text report row should not fail");
    }
    report
}

struct SavedFleursReportPaths {
    text: PathBuf,
    json: PathBuf,
    latest_text: PathBuf,
    latest_json: PathBuf,
}

fn save_fleurs_matrix_report(
    label: &str,
    summaries: &[FleursMatrixSummary],
    text_report: &str,
) -> SavedFleursReportPaths {
    let generated_at = chrono::Utc::now();
    let run_id = generated_at.format("%Y%m%dT%H%M%S%3fZ").to_string();
    let dir = fleurs_report_dir(label);
    fs::create_dir_all(&dir)
        .unwrap_or_else(|err| panic!("failed to create report directory {}: {err}", dir.display()));

    let text_path = dir.join(format!("{run_id}.txt"));
    let json_path = dir.join(format!("{run_id}.json"));
    let latest_text_path = dir.join("latest.txt");
    let latest_json_path = dir.join("latest.json");
    let json_report = FleursMatrixJsonReport::from_summaries(
        label,
        generated_at.to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
        summaries,
    );
    let json = serde_json::to_string_pretty(&json_report)
        .expect("FLEURS matrix JSON report should serialize");

    write_report_file(&text_path, text_report.as_bytes());
    write_report_file(&json_path, json.as_bytes());
    write_report_file(&latest_text_path, text_report.as_bytes());
    write_report_file(&latest_json_path, json.as_bytes());

    SavedFleursReportPaths {
        text: text_path,
        json: json_path,
        latest_text: latest_text_path,
        latest_json: latest_json_path,
    }
}

fn write_report_file(path: &std::path::Path, bytes: &[u8]) {
    fs::write(path, bytes)
        .unwrap_or_else(|err| panic!("failed to write report {}: {err}", path.display()));
}

fn fleurs_report_dir(label: &str) -> PathBuf {
    workspace_target_dir()
        .join("parapper-system-reports")
        .join("fleurs")
        .join(sanitize_path_component(label))
}

fn workspace_target_dir() -> PathBuf {
    if let Some(target_dir) = std::env::var_os("CARGO_TARGET_DIR") {
        return PathBuf::from(target_dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("src-tauri should have a workspace parent")
        .join("target")
}

fn sanitize_path_component(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

#[derive(serde::Serialize)]
struct FleursMatrixJsonReport {
    schema_version: u32,
    label: String,
    generated_at_utc: String,
    package_name: &'static str,
    package_version: &'static str,
    sample_rate: u32,
    edge_silence_ms: u32,
    final_flush_ms: u32,
    segment_start_ms: u32,
    vad_interval_ms: u32,
    scenario_count: usize,
    summaries: Vec<FleursMatrixJsonSummary>,
}

impl FleursMatrixJsonReport {
    fn from_summaries(
        label: &str,
        generated_at_utc: String,
        summaries: &[FleursMatrixSummary],
    ) -> Self {
        Self {
            schema_version: 1,
            label: label.to_string(),
            generated_at_utc,
            package_name: env!("CARGO_PKG_NAME"),
            package_version: env!("CARGO_PKG_VERSION"),
            sample_rate: ASR_SAMPLE_RATE,
            edge_silence_ms: FLEURS_SYSTEM_EDGE_SILENCE_MS,
            final_flush_ms: FLEURS_SYSTEM_FINAL_FLUSH_MS,
            segment_start_ms: FLEURS_SYSTEM_SEGMENT_START_MS,
            vad_interval_ms: FLEURS_SYSTEM_VAD_INTERVAL_MS,
            scenario_count: summaries.len(),
            summaries: summaries
                .iter()
                .map(FleursMatrixJsonSummary::from_summary)
                .collect(),
        }
    }
}

#[derive(serde::Serialize)]
struct FleursMatrixJsonSummary {
    comparison_key: String,
    scenario: String,
    turn_detector: String,
    primary_model: AsrModel,
    enabled_models: Vec<AsrModel>,
    multilingual: bool,
    interim_silence_ms: Option<u32>,
    turn_check_silence_ms: u32,
    join_gap_ms: u32,
    input_parts: Vec<FleursInputPartJsonSummary>,
    input_samples: usize,
    input_seconds: f64,
    vad_frames: usize,
    speech_frames: usize,
    max_vad_probability: f32,
    asr_request_count: usize,
    output_count: usize,
    final_output_count: usize,
    final_text: String,
    final_phrase_samples: usize,
    final_phrase_seconds: f64,
    route_models: Vec<AsrModel>,
    final_rerecognition: Option<AsrRequestJsonRecord>,
    rerecognitions: Vec<AsrRequestJsonRecord>,
}

impl FleursMatrixJsonSummary {
    fn from_summary(summary: &FleursMatrixSummary) -> Self {
        Self {
            comparison_key: summary_comparison_key(summary),
            scenario: summary.scenario.clone(),
            turn_detector: summary.turn_detector.label().to_string(),
            primary_model: summary.primary_model,
            enabled_models: summary.enabled_models.clone(),
            multilingual: summary.multilingual,
            interim_silence_ms: summary.case.interim_silence_ms,
            turn_check_silence_ms: summary.case.turn_check_silence_ms,
            join_gap_ms: summary.case.join_gap_ms,
            input_parts: summary
                .input_parts
                .iter()
                .map(FleursInputPartJsonSummary::from_summary)
                .collect(),
            input_samples: summary.input_samples,
            input_seconds: seconds(summary.input_samples),
            vad_frames: summary.vad_frames,
            speech_frames: summary.speech_frames,
            max_vad_probability: summary.max_vad_probability,
            asr_request_count: summary.asr_request_count,
            output_count: summary.output_count,
            final_output_count: summary.final_output_count,
            final_text: summary.final_text.clone(),
            final_phrase_samples: summary.final_phrase_samples,
            final_phrase_seconds: seconds(summary.final_phrase_samples),
            route_models: summary.route_models.clone(),
            final_rerecognition: summary
                .final_rerecognition
                .as_ref()
                .map(AsrRequestJsonRecord::from_record),
            rerecognitions: summary
                .rerecognitions
                .iter()
                .map(AsrRequestJsonRecord::from_record)
                .collect(),
        }
    }
}

#[derive(serde::Serialize)]
struct FleursInputPartJsonSummary {
    locale: String,
    wav_path: String,
    samples: usize,
    seconds: f64,
}

impl FleursInputPartJsonSummary {
    fn from_summary(summary: &FleursInputPartSummary) -> Self {
        Self {
            locale: summary.locale.clone(),
            wav_path: summary.wav_path.display().to_string(),
            samples: summary.samples,
            seconds: seconds(summary.samples),
        }
    }
}

#[derive(serde::Serialize)]
struct AsrRequestJsonRecord {
    sequence: usize,
    request_id: u64,
    kind: String,
    turn_id: Option<u64>,
    revision: u64,
    first_segment_id: Option<u64>,
    last_segment_id: Option<u64>,
    route_language: AsrLanguage,
    route_model: AsrModel,
    detected_language: Option<String>,
    close_reason: Option<String>,
    range_start: u64,
    range_end: u64,
    audio_len: usize,
    audio_seconds: f64,
    source_audio_len: usize,
    source_audio_seconds: f64,
    vad_frames: usize,
    source_vad_frames: usize,
    audio_hash: u64,
    audio_hash_hex: String,
    elapsed_millis: u128,
    status: String,
    text: String,
}

impl AsrRequestJsonRecord {
    fn from_record(record: &AsrRequestRecord) -> Self {
        Self {
            sequence: record.sequence,
            request_id: record.request_id,
            kind: format!("{:?}", record.kind),
            turn_id: record.turn_id,
            revision: record.revision,
            first_segment_id: record.first_segment_id,
            last_segment_id: record.last_segment_id,
            route_language: record.route.language,
            route_model: record.route.model(),
            detected_language: record.detected_language.clone(),
            close_reason: record.close_reason.map(|reason| format!("{reason:?}")),
            range_start: record.range_start,
            range_end: record.range_end,
            audio_len: record.audio_len,
            audio_seconds: seconds(record.audio_len),
            source_audio_len: record.source_audio_len,
            source_audio_seconds: seconds(record.source_audio_len),
            vad_frames: record.vad_frames,
            source_vad_frames: record.source_vad_frames,
            audio_hash: record.audio_hash,
            audio_hash_hex: format!("{:016x}", record.audio_hash),
            elapsed_millis: record.elapsed_millis,
            status: record.status.clone(),
            text: record.text.clone(),
        }
    }
}

fn summary_comparison_key(summary: &FleursMatrixSummary) -> String {
    format!(
        "scenario={}|td={}|primary={:?}|enabled={}|multilingual={}|interim={}|turn_check={}|join_gap={}",
        summary.scenario,
        summary.turn_detector.label(),
        summary.primary_model,
        model_list_key(&summary.enabled_models),
        summary.multilingual,
        summary
            .case
            .interim_silence_ms
            .map_or_else(|| "none".to_string(), |ms| ms.to_string()),
        summary.case.turn_check_silence_ms,
        summary.case.join_gap_ms
    )
}

fn model_list_key(models: &[AsrModel]) -> String {
    models
        .iter()
        .map(|model| format!("{model:?}"))
        .collect::<Vec<_>>()
        .join("+")
}

pub(super) fn audio_hash(samples: &[f32]) -> u64 {
    use std::{
        collections::hash_map::DefaultHasher,
        hash::{Hash, Hasher},
    };

    let mut hasher = DefaultHasher::new();
    samples.len().hash(&mut hasher);
    for sample in samples {
        sample.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

pub(super) fn one_line(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
}

#[expect(
    clippy::cast_precision_loss,
    reason = "system report prints human-readable seconds from sample counts"
)]
pub(super) fn seconds(samples: usize) -> f64 {
    samples as f64 / f64::from(ASR_SAMPLE_RATE)
}
