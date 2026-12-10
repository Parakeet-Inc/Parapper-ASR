use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use parapper_models::vad::VadEngine as _;
use parapper_stt_engine::transcription::task::AsrTaskKind;

use super::super::{
    corpus::{FleursPart, diagnostic_models_root, frames_for_millis, read_short_fleurs_dev_parts},
    fixtures::{PhraseOutputSnapshot, RecognitionSessionTestBuilder},
};
use super::{
    asr_recording::{AsrRequestRecord, ReportingEngineAsrRunner},
    report::{one_line, print_fleurs_matrix_report, seconds},
};
use crate::{
    audio::ASR_SAMPLE_RATE,
    config::{AsrModel, ParapperConfig, TurnDetector},
    recognition::{RecognitionDriver, RecognitionDriverHandle},
};

#[test]
#[ignore = "loads real VAD/ASR/TD models and reads local FLEURS-R corpus; runs 2 TD x 4 ASR models x 27 timing cases"]
fn fleurs_single_language_td_model_timing_matrix_system_vad_asr_report() {
    let env = FleursSystemEnv::new();
    let mut summaries = Vec::new();

    for scenario in SINGLE_LANGUAGE_SCENARIOS {
        let parts = read_short_fleurs_dev_parts(scenario.locale, FLEURS_SYSTEM_PART_COUNT);
        assert_eq!(parts.len(), FLEURS_SYSTEM_PART_COUNT);

        for turn_detector in SYSTEM_TURN_DETECTORS {
            for case in timing_matrix_cases() {
                summaries.push(run_fleurs_matrix_case(
                    &env,
                    FleursMatrixRunSpec {
                        scenario: scenario.name.to_string(),
                        parts: &parts,
                        turn_detector: *turn_detector,
                        primary_model: scenario.model,
                        enabled_models: vec![scenario.model],
                        multilingual: false,
                        case,
                    },
                ));
            }
        }
    }

    assert_interim_variants_keep_rerecognition_input(&summaries);
    print_fleurs_matrix_report("single-language", &summaries);
}

#[test]
#[ignore = "loads real VAD/ASR/SLI/TD models and reads local FLEURS-R corpus; runs 2 TD x 1 ASR-set x 27 timing cases"]
fn fleurs_ja_en_language_switch_td_timing_matrix_system_vad_asr_report() {
    let env = FleursSystemEnv::new();
    let ja_parts = read_short_fleurs_dev_parts("ja_jp", 2);
    let en_parts = read_short_fleurs_dev_parts("en_us", 1);
    assert_eq!(ja_parts.len(), 2);
    assert_eq!(en_parts.len(), 1);
    let parts = vec![
        into_indexed_part(ja_parts, 0),
        into_indexed_part(en_parts, 0),
        into_indexed_part(read_short_fleurs_dev_parts("ja_jp", 2), 1),
    ];
    let mut summaries = Vec::new();

    for turn_detector in SYSTEM_TURN_DETECTORS {
        for case in timing_matrix_cases() {
            let summary = run_fleurs_matrix_case(
                &env,
                FleursMatrixRunSpec {
                    scenario: "ja_en_reazonspeech_k2_v2_plus_parakeet_tdt_v2_en".to_string(),
                    parts: &parts,
                    turn_detector: *turn_detector,
                    primary_model: AsrModel::ReazonSpeechK2V2,
                    enabled_models: vec![
                        AsrModel::ReazonSpeechK2V2,
                        AsrModel::NemoParakeetTdt0_6BV2Int8,
                    ],
                    multilingual: true,
                    case,
                },
            );
            assert!(
                summary.route_models.contains(&AsrModel::ReazonSpeechK2V2),
                "{} {} should route at least one request to ReazonSpeech",
                summary.scenario,
                summary.case.label()
            );
            assert!(
                summary
                    .route_models
                    .contains(&AsrModel::NemoParakeetTdt0_6BV2Int8),
                "{} {} should route at least one request to English Parakeet",
                summary.scenario,
                summary.case.label()
            );
            summaries.push(summary);
        }
    }

    assert_interim_variants_keep_rerecognition_input(&summaries);
    print_fleurs_matrix_report("ja-en-language-switch", &summaries);
}

const FLEURS_SYSTEM_PART_COUNT: usize = 3;
pub(super) const FLEURS_SYSTEM_EDGE_SILENCE_MS: u32 = 320;
pub(super) const FLEURS_SYSTEM_FINAL_FLUSH_MS: u32 = 1280;
pub(super) const FLEURS_SYSTEM_SEGMENT_START_MS: u32 = 128;
pub(super) const FLEURS_SYSTEM_VAD_INTERVAL_MS: u32 = 32;

const SYSTEM_TURN_DETECTORS: &[SystemTurnDetector] =
    &[SystemTurnDetector::Simple, SystemTurnDetector::Namo];

const SINGLE_LANGUAGE_SCENARIOS: &[SingleLanguageScenario] = &[
    SingleLanguageScenario {
        name: "ja_reazonspeech_k2_v2",
        locale: "ja_jp",
        model: AsrModel::ReazonSpeechK2V2,
    },
    SingleLanguageScenario {
        name: "ja_parakeet_tdt_ctc_0_6b",
        locale: "ja_jp",
        model: AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8,
    },
    SingleLanguageScenario {
        name: "en_parakeet_tdt_0_6b_v2",
        locale: "en_us",
        model: AsrModel::NemoParakeetTdt0_6BV2Int8,
    },
    SingleLanguageScenario {
        name: "en_parakeet_tdt_0_6b_v3",
        locale: "en_us",
        model: AsrModel::NemoParakeetTdt0_6BV3Int8,
    },
];

#[derive(Clone, Copy)]
struct SingleLanguageScenario {
    name: &'static str,
    locale: &'static str,
    model: AsrModel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SystemTurnDetector {
    Simple,
    Namo,
}

impl SystemTurnDetector {
    fn config(self) -> TurnDetector {
        match self {
            Self::Simple => TurnDetector::Simple,
            Self::Namo => TurnDetector::Namo,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Namo => "Namo",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_field_names,
    reason = "all timing matrix values are milliseconds and the suffix keeps printed parameters unambiguous"
)]
pub(super) struct FleursTimingMatrixCase {
    pub(super) interim_silence_ms: Option<u32>,
    pub(super) turn_check_silence_ms: u32,
    pub(super) join_gap_ms: u32,
}

impl FleursTimingMatrixCase {
    pub(super) fn label(self) -> String {
        format!(
            "interim={:?}ms turn_check={}ms join_gap={}ms",
            self.interim_silence_ms, self.turn_check_silence_ms, self.join_gap_ms
        )
    }

    fn comparable_key(self) -> (u32, u32) {
        (self.turn_check_silence_ms, self.join_gap_ms)
    }
}

fn timing_matrix_cases() -> Vec<FleursTimingMatrixCase> {
    let mut cases = Vec::new();
    for interim_silence_ms in [None, Some(64), Some(128)] {
        for turn_check_silence_ms in [128, 256, 512] {
            for join_gap_ms in [64, 128, 256] {
                cases.push(FleursTimingMatrixCase {
                    interim_silence_ms,
                    turn_check_silence_ms,
                    join_gap_ms,
                });
            }
        }
    }
    cases
}

struct FleursSystemEnv {
    handle: tauri::AppHandle,
    models_root: std::path::PathBuf,
    vad_model: std::path::PathBuf,
}

impl FleursSystemEnv {
    fn new() -> Self {
        use tauri::Manager as _;

        let builder = tauri::Builder::default();
        #[cfg(any(windows, target_os = "linux"))]
        let builder = builder.any_thread();
        let app = builder
            .build(tauri::generate_context!())
            .expect("Tauri production context should build");
        let handle = app.handle().clone();
        let models_root = diagnostic_models_root();
        let vad_model = models_root.join("silero_vad_v6").join("silero_vad.onnx");
        assert!(
            vad_model.is_file(),
            "VAD model should exist: {}",
            vad_model.display()
        );
        Self {
            handle,
            models_root,
            vad_model,
        }
    }
}

struct FleursMatrixRunSpec<'a> {
    scenario: String,
    parts: &'a [FleursPart],
    turn_detector: SystemTurnDetector,
    primary_model: AsrModel,
    enabled_models: Vec<AsrModel>,
    multilingual: bool,
    case: FleursTimingMatrixCase,
}

#[derive(Clone, Debug)]
pub(super) struct FleursInputPartSummary {
    pub(super) locale: String,
    pub(super) wav_path: PathBuf,
    pub(super) samples: usize,
}

#[derive(Clone, Debug)]
pub(super) struct FleursMatrixSummary {
    pub(super) scenario: String,
    pub(super) turn_detector: SystemTurnDetector,
    pub(super) primary_model: AsrModel,
    pub(super) enabled_models: Vec<AsrModel>,
    pub(super) multilingual: bool,
    pub(super) case: FleursTimingMatrixCase,
    pub(super) input_parts: Vec<FleursInputPartSummary>,
    pub(super) input_samples: usize,
    pub(super) vad_frames: usize,
    pub(super) speech_frames: usize,
    pub(super) max_vad_probability: f32,
    pub(super) asr_request_count: usize,
    pub(super) output_count: usize,
    pub(super) final_output_count: usize,
    pub(super) final_text: String,
    pub(super) final_phrase_samples: usize,
    pub(super) final_rerecognition: Option<AsrRequestRecord>,
    pub(super) rerecognitions: Vec<AsrRequestRecord>,
    pub(super) route_models: Vec<AsrModel>,
}

#[expect(
    clippy::too_many_lines,
    reason = "system scenario keeps setup, sequential prints, assertions, and summary capture together"
)]
fn run_fleurs_matrix_case(
    env: &FleursSystemEnv,
    spec: FleursMatrixRunSpec<'_>,
) -> FleursMatrixSummary {
    let model_dir = env
        .models_root
        .join(crate::model::catalog::asr_model_dir_name(
            spec.primary_model,
        ));
    assert!(
        model_dir.is_dir(),
        "ASR model directory should exist: {}",
        model_dir.display()
    );

    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(spec.turn_detector.config())
        .asr_model(spec.primary_model)
        .enabled_asr_models(spec.enabled_models.clone())
        .multilingual(spec.multilingual)
        .vad_interval_ms(FLEURS_SYSTEM_VAD_INTERVAL_MS)
        .segment_start_speech_ms(FLEURS_SYSTEM_SEGMENT_START_MS)
        .turn_check_silence_ms(spec.case.turn_check_silence_ms)
        .interim_display(spec.case.interim_silence_ms.is_some())
        .rerecognize_full_on_complete(true);
    if let Some(interim_silence_ms) = spec.case.interim_silence_ms {
        builder = builder.interim_result_silence_ms(interim_silence_ms);
    }
    if spec.multilingual {
        builder = builder.language_id_runtime();
    }
    {
        let config = builder.config_mut();
        config.asr.precision = spec.primary_model.default_precision();
        config.models.dir = Some(model_dir.display().to_string());
    }

    let records = Arc::new(Mutex::new(Vec::new()));
    let runner_config = builder.config_mut().clone();
    builder = builder.asr_runner(Box::new(ReportingEngineAsrRunner::new(
        env.handle.clone(),
        &runner_config,
        records.clone(),
    )));
    if spec.turn_detector == SystemTurnDetector::Namo {
        builder = builder.turn_decision_runner(Box::new(
            crate::recognition::EngineTurnDecisionRunner::new(&env.handle, &runner_config),
        ));
    }
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, config) = builder.build();
    runtime.update_runtime_parameters(crate::recognition::config::stt_runtime_parameters(&config));

    let input_audio = build_padded_fleurs_sequence(spec.parts, spec.case.join_gap_ms);
    println!();
    println!(
        "===== FLEURS matrix scenario={} td={} primary_model={:?} enabled_models={:?} case={} =====",
        spec.scenario,
        spec.turn_detector.label(),
        spec.primary_model,
        spec.enabled_models,
        spec.case.label()
    );
    println!(
        "params: multilingual={} vad_interval={}ms segment_start={}ms interim={:?}ms turn_check={}ms sentence_edge_silence={}ms join_gap={}ms final_flush={}ms input={} samples ({:.2}s)",
        spec.multilingual,
        config.segmentation.vad_interval_ms,
        config.segmentation.segment_start_speech_ms,
        spec.case.interim_silence_ms,
        spec.case.turn_check_silence_ms,
        FLEURS_SYSTEM_EDGE_SILENCE_MS,
        spec.case.join_gap_ms,
        FLEURS_SYSTEM_FINAL_FLUSH_MS,
        input_audio.len(),
        seconds(input_audio.len())
    );
    for (index, part) in spec.parts.iter().enumerate() {
        println!(
            "part[{index}]: locale={} samples={} ({:.2}s) path={}",
            part.locale,
            part.samples.len(),
            seconds(part.samples.len()),
            part.wav_path.display()
        );
    }

    let vad_summary =
        replay_audio_through_real_vad(&mut runtime, &config, &env.vad_model, &input_audio);
    drain_runtime(&mut runtime, 1000);
    assert!(
        runtime.turn_store.open_turn_id.is_none(),
        "{} {} should not leave an open turn",
        spec.scenario,
        spec.case.label()
    );

    let records = records
        .lock()
        .expect("ASR records should be readable")
        .clone();
    assert!(
        records.iter().all(|record| record.status == "ok"),
        "{} {} should not produce failed ASR records: {:?}",
        spec.scenario,
        spec.case.label(),
        records
            .iter()
            .filter(|record| record.status != "ok")
            .collect::<Vec<_>>()
    );
    let rerecognitions = records
        .iter()
        .filter(|record| record.kind == AsrTaskKind::Rerecognition)
        .cloned()
        .collect::<Vec<_>>();
    assert!(
        !rerecognitions.is_empty(),
        "{} {} should dispatch final rerecognition",
        spec.scenario,
        spec.case.label()
    );
    let final_rerecognition = rerecognitions.last().cloned();
    let route_models = unique_route_models(&records);

    let outputs = outputs.lock().expect("phrase outputs should be readable");
    let final_output_count = outputs.iter().filter(|output| output.is_final).count();
    let final_text = outputs
        .iter()
        .filter(|output| output.is_final)
        .map(|output| output.text.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    let final_phrase_samples = outputs
        .iter()
        .filter(|output| output.is_final)
        .map(|output| output.phrase.len())
        .sum::<usize>();
    assert!(
        final_output_count > 0,
        "{} {} should emit at least one final GUI phrase",
        spec.scenario,
        spec.case.label()
    );
    assert_final_outputs_are_sane(&outputs, &spec.scenario, spec.case, spec.turn_detector);
    println!(
        "outputs: total={} final={} final_phrase_total={} samples ({:.2}s) final_text={}",
        outputs.len(),
        final_output_count,
        final_phrase_samples,
        seconds(final_phrase_samples),
        one_line(&final_text)
    );

    FleursMatrixSummary {
        scenario: spec.scenario,
        turn_detector: spec.turn_detector,
        primary_model: spec.primary_model,
        enabled_models: spec.enabled_models,
        multilingual: spec.multilingual,
        case: spec.case,
        input_parts: spec
            .parts
            .iter()
            .map(|part| FleursInputPartSummary {
                locale: part.locale.clone(),
                wav_path: part.wav_path.clone(),
                samples: part.samples.len(),
            })
            .collect(),
        input_samples: input_audio.len(),
        vad_frames: vad_summary.frames,
        speech_frames: vad_summary.speech_frames,
        max_vad_probability: vad_summary.max_probability,
        asr_request_count: records.len(),
        output_count: outputs.len(),
        final_output_count,
        final_text,
        final_phrase_samples,
        final_rerecognition,
        rerecognitions,
        route_models,
    }
}

fn into_indexed_part(mut parts: Vec<FleursPart>, index: usize) -> FleursPart {
    assert!(
        index < parts.len(),
        "requested FLEURS part index should exist"
    );
    parts.remove(index)
}

fn build_padded_fleurs_sequence(parts: &[FleursPart], join_gap_ms: u32) -> Vec<f32> {
    let edge_silence = vec![0.0; frames_for_millis(ASR_SAMPLE_RATE, FLEURS_SYSTEM_EDGE_SILENCE_MS)];
    let join_gap = vec![0.0; frames_for_millis(ASR_SAMPLE_RATE, join_gap_ms)];
    let final_flush = frames_for_millis(ASR_SAMPLE_RATE, FLEURS_SYSTEM_FINAL_FLUSH_MS);
    let mut audio = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        assert_eq!(part.sample_rate, ASR_SAMPLE_RATE);
        if index > 0 {
            audio.extend_from_slice(&join_gap);
        }
        audio.extend_from_slice(&edge_silence);
        audio.extend_from_slice(&part.samples);
        audio.extend_from_slice(&edge_silence);
    }
    audio.resize(audio.len() + final_flush, 0.0);
    audio
}

#[derive(Clone, Copy)]
struct VadReplaySummary {
    frames: usize,
    speech_frames: usize,
    max_probability: f32,
}

fn replay_audio_through_real_vad(
    runtime: &mut dyn RecognitionDriverHandle,
    config: &ParapperConfig,
    vad_model: &std::path::Path,
    audio: &[f32],
) -> VadReplaySummary {
    let mut vad = parapper_models::vad::OnnxRuntimeSileroVadEngine::new(
        vad_model,
        config.segmentation.vad_threshold,
    )
    .expect("real VAD engine should initialize");
    let chunk_len = frames_for_millis(ASR_SAMPLE_RATE, config.segmentation.vad_interval_ms);
    let mut summary = VadReplaySummary {
        frames: 0,
        speech_frames: 0,
        max_probability: 0.0,
    };

    for chunk in audio.chunks(chunk_len) {
        let mut frame = vec![0.0; chunk_len];
        frame[..chunk.len()].copy_from_slice(chunk);
        let vad_result = vad.process(&frame).expect("real VAD should process frame");
        summary.frames += 1;
        summary.speech_frames += usize::from(vad_result.is_speech);
        summary.max_probability = summary.max_probability.max(vad_result.probability);
        runtime.push_vad_frame(&frame, vad_result);
        runtime.step();
    }
    println!(
        "vad: frames={} speech_frames={} silence_frames={} max_probability={:.4}",
        summary.frames,
        summary.speech_frames,
        summary.frames.saturating_sub(summary.speech_frames),
        summary.max_probability
    );
    summary
}

fn drain_runtime(runtime: &mut RecognitionDriver, max_steps: usize) {
    for _ in 0..max_steps {
        if runtime.requests.in_flight_request.is_none()
            && runtime.pending.asr_segments.is_empty()
            && runtime.pending.turn_check.is_none()
            && runtime.pending.finalization.is_none()
            && runtime.requests.pending_rerecognition_purpose.is_none()
        {
            return;
        }
        runtime.step();
    }
    panic!("runtime did not drain after {max_steps} steps");
}

fn assert_final_outputs_are_sane(
    outputs: &[PhraseOutputSnapshot],
    scenario: &str,
    case: FleursTimingMatrixCase,
    turn_detector: SystemTurnDetector,
) {
    let final_outputs = outputs
        .iter()
        .filter(|output| output.is_final)
        .collect::<Vec<_>>();
    assert!(
        !final_outputs.is_empty(),
        "scenario={} td={} case={} should emit final GUI phrase outputs",
        scenario,
        turn_detector.label(),
        case.label()
    );
    for output in final_outputs {
        assert!(
            !output.phrase.is_empty(),
            "scenario={} td={} case={} final output turn={} segment={} should preserve saved source audio",
            scenario,
            turn_detector.label(),
            case.label(),
            output.turn_id,
            output.segment_id
        );
    }
}

fn assert_interim_variants_keep_rerecognition_input(summaries: &[FleursMatrixSummary]) {
    for baseline in summaries
        .iter()
        .filter(|summary| summary.case.interim_silence_ms.is_none())
    {
        for interim_silence_ms in [64, 128] {
            let matching = summaries
                .iter()
                .find(|summary| {
                    summary.scenario == baseline.scenario
                        && summary.turn_detector == baseline.turn_detector
                        && summary.primary_model == baseline.primary_model
                        && summary.enabled_models == baseline.enabled_models
                        && summary.case.interim_silence_ms == Some(interim_silence_ms)
                        && summary.case.comparable_key() == baseline.case.comparable_key()
                })
                .unwrap_or_else(|| {
                    panic!(
                        "missing interim variant for scenario={} td={} model={:?} interim={}ms turn_check={}ms gap={}ms",
                        baseline.scenario,
                        baseline.turn_detector.label(),
                        baseline.primary_model,
                        interim_silence_ms,
                        baseline.case.turn_check_silence_ms,
                        baseline.case.join_gap_ms
                    )
                });
            assert_eq!(
                baseline.rerecognitions.len(),
                matching.rerecognitions.len(),
                "rerecognition request count changed with interim={}ms for scenario={} td={} model={:?} case={}",
                interim_silence_ms,
                baseline.scenario,
                baseline.turn_detector.label(),
                baseline.primary_model,
                baseline.case.label()
            );
            for (index, (without_interim, with_interim)) in baseline
                .rerecognitions
                .iter()
                .zip(matching.rerecognitions.iter())
                .enumerate()
            {
                assert_eq!(
                    without_interim.audio_len,
                    with_interim.audio_len,
                    "rerecognition[{index}] audio length changed with interim={}ms for scenario={} td={} model={:?} case={}",
                    interim_silence_ms,
                    baseline.scenario,
                    baseline.turn_detector.label(),
                    baseline.primary_model,
                    baseline.case.label()
                );
                assert_eq!(
                    without_interim.audio_hash,
                    with_interim.audio_hash,
                    "rerecognition[{index}] audio samples changed with interim={}ms for scenario={} td={} model={:?} case={}",
                    interim_silence_ms,
                    baseline.scenario,
                    baseline.turn_detector.label(),
                    baseline.primary_model,
                    baseline.case.label()
                );
            }
        }
    }
}

fn unique_route_models(records: &[AsrRequestRecord]) -> Vec<AsrModel> {
    let mut models = Vec::new();
    for record in records {
        if !models.contains(&record.route.model()) {
            models.push(record.route.model());
        }
    }
    models
}
