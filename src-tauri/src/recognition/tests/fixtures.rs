use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use anyhow::{Result, anyhow};
use parapper_models::{asr::AsrTranscript, vad::VadResult};
use parapper_stt_engine::{
    ports::{LanguageDetectionWarningSink, LanguageDetector},
    transcription::{
        route::RecognitionRoute,
        task::{AsrRequest, AsrResult, AsrResultStatus, VadFrameIndex},
    },
    turn::TurnDecision,
};

use crate::{
    config::{AsrLanguage, AsrModel, ParapperConfig, TurnDetector},
    delivery::RecognizedTextOutput,
    recognition::{
        AsrRequestRunner, LanguageIdRuntime, NoopAsrRequestRunner, NoopTurnDecisionRunner,
        NoopTurnOutputSink, RecognitionDriver, RecognitionDriverHandle, RecognitionSession,
        RecognitionShutdownResult, TurnDecisionRunner, TurnOutputSink,
        replay_vad_frames_for_runtime,
    },
};

#[derive(Debug, PartialEq)]
enum RuntimeCall {
    UpdateRuntimeParameters,
    VadFrame { sample: f32, is_speech: bool },
    Step,
}

#[derive(Default)]
struct RecordingRecognitionSession {
    calls: Vec<RuntimeCall>,
    shutdown_called: bool,
}

struct ScriptedAsrRunner {
    transcripts: VecDeque<AsrTranscript>,
    completed: VecDeque<AsrResult>,
}

struct ScriptedTurnDecisionRunner {
    decisions: VecDeque<TurnDecision>,
    texts: Arc<Mutex<Vec<String>>>,
}

struct ScriptedLanguageDetector {
    detected_languages: VecDeque<String>,
    call_audio_lens: Arc<Mutex<Vec<usize>>>,
}

struct TestLanguageIdRuntime;

#[derive(Clone)]
pub(super) struct ManualAsrHandle {
    submitted: Arc<Mutex<VecDeque<AsrRequest>>>,
    completed: Arc<Mutex<VecDeque<AsrResult>>>,
    streaming_reset_count: Arc<Mutex<u32>>,
}

struct ManualAsrRunner {
    submitted: Arc<Mutex<VecDeque<AsrRequest>>>,
    completed: Arc<Mutex<VecDeque<AsrResult>>>,
    streaming_reset_count: Arc<Mutex<u32>>,
}

impl ManualAsrHandle {
    pub(super) fn submitted_requests(&self) -> Vec<AsrRequest> {
        self.submitted
            .lock()
            .expect("submitted ASR requests should be readable")
            .iter()
            .cloned()
            .collect()
    }

    pub(super) fn complete_next_with_text(&self, text: &str) {
        let request = self
            .submitted
            .lock()
            .expect("submitted ASR requests should be writable")
            .pop_front()
            .expect("an ASR request should be waiting for manual completion");
        self.completed
            .lock()
            .expect("completed ASR results should be writable")
            .push_back(AsrResult {
                request_id: request.request_id,
                kind: request.kind,
                target: request.target,
                route: request.route,
                status: AsrResultStatus::Ok(AsrTranscript::from_text(text)),
                completed_at_frame: VadFrameIndex(0),
                elapsed_millis: 0,
            });
    }

    fn complete_request_with_text(&self, request: &AsrRequest, text: &str) {
        self.complete_request_with_text_elapsed(request, text, 0);
    }

    fn complete_request_with_text_elapsed(
        &self,
        request: &AsrRequest,
        text: &str,
        elapsed_millis: u128,
    ) {
        self.completed
            .lock()
            .expect("completed ASR results should be writable")
            .push_back(AsrResult {
                request_id: request.request_id,
                kind: request.kind,
                target: request.target.clone(),
                route: request.route,
                status: AsrResultStatus::Ok(AsrTranscript::from_text(text)),
                completed_at_frame: VadFrameIndex(0),
                elapsed_millis,
            });
    }

    fn fail_request(&self, request: &AsrRequest) {
        self.completed
            .lock()
            .expect("completed ASR results should be writable")
            .push_back(AsrResult {
                request_id: request.request_id,
                kind: request.kind,
                target: request.target.clone(),
                route: request.route,
                status: AsrResultStatus::Failed("scripted ASR failure".to_string()),
                completed_at_frame: VadFrameIndex(0),
                elapsed_millis: 0,
            });
    }

    pub(super) fn push_completed_result(&self, result: AsrResult) {
        self.completed
            .lock()
            .expect("completed ASR results should be writable")
            .push_back(result);
    }

    fn streaming_reset_count(&self) -> u32 {
        *self
            .streaming_reset_count
            .lock()
            .expect("streaming reset count should be readable")
    }
}

impl ManualAsrRunner {
    fn new() -> (Self, ManualAsrHandle) {
        let submitted = Arc::new(Mutex::new(VecDeque::new()));
        let completed = Arc::new(Mutex::new(VecDeque::new()));
        let streaming_reset_count = Arc::new(Mutex::new(0));
        (
            Self {
                submitted: submitted.clone(),
                completed: completed.clone(),
                streaming_reset_count: streaming_reset_count.clone(),
            },
            ManualAsrHandle {
                submitted,
                completed,
                streaming_reset_count,
            },
        )
    }
}

impl AsrRequestRunner for ManualAsrRunner {
    fn reset_streaming_sessions(&mut self) {
        *self
            .streaming_reset_count
            .lock()
            .expect("streaming reset count should be writable") += 1;
    }

    fn submit(&mut self, request: AsrRequest) -> bool {
        self.submitted
            .lock()
            .expect("submitted ASR requests should be writable")
            .push_back(request);
        true
    }

    fn try_recv_result(&mut self) -> Option<AsrResult> {
        self.completed
            .lock()
            .expect("completed ASR results should be writable")
            .pop_front()
    }
}

impl ScriptedTurnDecisionRunner {
    fn new(decisions: Vec<TurnDecision>, texts: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            decisions: decisions.into(),
            texts,
        }
    }
}

impl TurnDecisionRunner for ScriptedTurnDecisionRunner {
    fn decide(
        &mut self,
        _route: RecognitionRoute,
        text: &str,
        _max_context_tokens: u32,
    ) -> Result<TurnDecision> {
        self.texts
            .lock()
            .expect("turn decision texts should be writable")
            .push(text.to_string());
        self.decisions
            .pop_front()
            .ok_or_else(|| anyhow!("scripted turn decision was exhausted"))
    }
}

impl LanguageDetector for ScriptedLanguageDetector {
    fn detect(&mut self, samples: &[f32], _candidates: Option<&[&str]>) -> Result<String> {
        self.call_audio_lens
            .lock()
            .expect("SLI call lengths should be writable")
            .push(samples.len());
        self.detected_languages
            .pop_front()
            .ok_or_else(|| anyhow!("scripted language detector was exhausted"))
    }
}

impl LanguageDetectionWarningSink for TestLanguageIdRuntime {
    fn emit_language_detection_warning(&self, _err: &anyhow::Error) {}
}

impl LanguageIdRuntime for TestLanguageIdRuntime {}

impl ScriptedAsrRunner {
    fn from_texts(texts: Vec<&str>) -> Self {
        Self {
            transcripts: texts.into_iter().map(AsrTranscript::from_text).collect(),
            completed: VecDeque::new(),
        }
    }

    fn from_transcripts(transcripts: Vec<AsrTranscript>) -> Self {
        Self {
            transcripts: transcripts.into(),
            completed: VecDeque::new(),
        }
    }
}

impl AsrRequestRunner for ScriptedAsrRunner {
    fn submit(&mut self, request: AsrRequest) -> bool {
        let transcript = self
            .transcripts
            .pop_front()
            .expect("scripted ASR transcript should be available");
        self.completed.push_back(AsrResult {
            request_id: request.request_id,
            kind: request.kind,
            target: request.target,
            route: request.route,
            status: AsrResultStatus::Ok(transcript),
            completed_at_frame: VadFrameIndex(0),
            elapsed_millis: 0,
        });
        true
    }

    fn try_recv_result(&mut self) -> Option<AsrResult> {
        self.completed.pop_front()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct OutputSnapshot {
    pub(super) text: String,
    pub(super) is_final: bool,
    pub(super) turn_id: u64,
    pub(super) segment_id: u64,
}

impl From<&RecognizedTextOutput> for OutputSnapshot {
    fn from(output: &RecognizedTextOutput) -> Self {
        Self {
            text: output.text.clone(),
            is_final: output.meta.is_final(),
            turn_id: output.meta.source().turn_id,
            segment_id: output.meta.source().segment_id,
        }
    }
}

fn output_snapshot(
    text: impl Into<String>,
    is_final: bool,
    turn_id: u64,
    segment_id: u64,
) -> OutputSnapshot {
    OutputSnapshot {
        text: text.into(),
        is_final,
        turn_id,
        segment_id,
    }
}

struct RecordingOutputSink {
    outputs: Arc<Mutex<Vec<OutputSnapshot>>>,
}

impl TurnOutputSink for RecordingOutputSink {
    fn emit(&mut self, output: RecognizedTextOutput) {
        self.outputs
            .lock()
            .expect("outputs should be writable")
            .push(OutputSnapshot::from(&output));
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct PhraseOutputSnapshot {
    pub(super) id: String,
    pub(super) text: String,
    pub(super) is_final: bool,
    pub(super) source_asr_model: AsrModel,
    pub(super) source_language: AsrLanguage,
    pub(super) detected_language: Option<String>,
    pub(super) turn_session_id: u64,
    pub(super) turn_id: u64,
    pub(super) segment_id: u64,
    pub(super) output_sequence: u64,
    pub(super) phrase: Vec<f32>,
    pub(super) elapsed_millis: u128,
}

impl From<&RecognizedTextOutput> for PhraseOutputSnapshot {
    fn from(output: &RecognizedTextOutput) -> Self {
        Self {
            id: output.meta.id.clone(),
            text: output.text.clone(),
            is_final: output.meta.is_final(),
            source_asr_model: output.source_asr_model,
            source_language: output.source_language,
            detected_language: output.detected_language.clone(),
            turn_session_id: output.meta.source().turn_session_id,
            turn_id: output.meta.source().turn_id,
            segment_id: output.meta.source().segment_id,
            output_sequence: output.meta.source().output_sequence,
            phrase: output.phrase.to_vec(),
            elapsed_millis: output.elapsed_millis,
        }
    }
}

struct RecordingPhraseOutputSink {
    outputs: Arc<Mutex<Vec<PhraseOutputSnapshot>>>,
}

impl TurnOutputSink for RecordingPhraseOutputSink {
    fn emit(&mut self, output: RecognizedTextOutput) {
        self.outputs
            .lock()
            .expect("phrase outputs should be writable")
            .push(PhraseOutputSnapshot::from(&output));
    }
}

impl RecognitionDriverHandle for RecordingRecognitionSession {
    fn update_runtime_parameters(
        &mut self,
        _parameters: parapper_stt_engine::SttRuntimeParameters,
    ) {
        self.calls.push(RuntimeCall::UpdateRuntimeParameters);
    }

    fn push_vad_frame(&mut self, samples: &[f32], vad_result: VadResult) {
        self.calls.push(RuntimeCall::VadFrame {
            sample: samples[0],
            is_speech: vad_result.is_speech,
        });
    }

    fn step(&mut self) {
        self.calls.push(RuntimeCall::Step);
    }

    fn flush_input(&mut self) {}

    fn has_pending_work(&self) -> bool {
        false
    }

    fn finalize_open_turn_after_drain(&mut self) {}

    fn shutdown(&mut self) -> RecognitionShutdownResult {
        self.shutdown_called = true;
        RecognitionShutdownResult::Completed
    }
}

pub(super) fn vad(is_speech: bool) -> VadResult {
    VadResult {
        probability: if is_speech { 0.9 } else { 0.1 },
        is_speech,
    }
}

pub(super) fn fixed_vad_frame(sample: f32, len: usize, is_speech: bool) -> (Vec<f32>, VadResult) {
    (vec![sample; len], vad(is_speech))
}

pub(super) struct RecognitionSessionTestBuilder {
    config: ParapperConfig,
    turn_session_id: u64,
    asr_runner: Box<dyn AsrRequestRunner>,
    turn_decision_runner: Box<dyn TurnDecisionRunner>,
    output_sink: Box<dyn TurnOutputSink>,
    language_id_runtime: Option<Box<dyn LanguageIdRuntime>>,
    pub(super) language_id: Option<Box<dyn LanguageDetector>>,
}

impl RecognitionSessionTestBuilder {
    pub(super) fn new() -> Self {
        Self {
            config: ParapperConfig::default(),
            turn_session_id: 1,
            asr_runner: Box::new(NoopAsrRequestRunner),
            turn_decision_runner: Box::new(NoopTurnDecisionRunner),
            output_sink: Box::new(NoopTurnOutputSink),
            language_id_runtime: None,
            language_id: None,
        }
    }

    // --- Main 4 flag axes (TurnDetector / interim / multilingual / rerec_full) ---

    pub(super) fn turn_detector(mut self, td: TurnDetector) -> Self {
        self.config.turn.detector = td;
        self
    }

    pub(super) fn interim_display(mut self, on: bool) -> Self {
        self.config.turn.interim_result_enabled = on;
        self
    }

    pub(super) fn multilingual(mut self, on: bool) -> Self {
        self.config.asr.multilingual_enabled = on;
        self
    }

    pub(super) fn rerecognize_full_on_complete(mut self, on: bool) -> Self {
        self.config.turn.rerecognize_full_on_complete = on;
        self
    }

    // --- Secondary config setters ---

    pub(super) fn asr_model(mut self, model: AsrModel) -> Self {
        self.config.asr.model = model;
        self.config.asr.language = model.language();
        self
    }

    fn interim_asr_model(mut self, model: AsrModel) -> Self {
        self.config.asr.interim_model = Some(
            parapper_models::asr::AsrModelConfig::with_default_params(model),
        );
        self
    }

    fn asr_language(mut self, lang: AsrLanguage) -> Self {
        self.config.asr.language = lang;
        self
    }

    pub(super) fn enabled_asr_models(mut self, models: Vec<AsrModel>) -> Self {
        self.config.asr.enabled_models = models;
        self
    }

    pub(super) fn vad_interval_ms(mut self, ms: u32) -> Self {
        self.config.segmentation.vad_interval_ms = ms;
        self
    }

    pub(super) fn segment_start_speech_ms(mut self, ms: u32) -> Self {
        self.config.segmentation.segment_start_speech_ms = ms;
        self
    }

    pub(super) fn interim_result_silence_ms(mut self, ms: u32) -> Self {
        self.config.turn.interim_result_silence_ms = ms;
        self
    }

    pub(super) fn turn_check_silence_ms(mut self, ms: u32) -> Self {
        self.config.turn.check_silence_ms = ms;
        self
    }

    fn namo_turn_confidence_threshold(mut self, t: f32) -> Self {
        self.config.turn.namo_confidence_threshold = t;
        self
    }

    fn turn_session_id(mut self, id: u64) -> Self {
        self.turn_session_id = id;
        self
    }

    pub(super) fn config_mut(&mut self) -> &mut ParapperConfig {
        &mut self.config
    }

    // --- IO injection (handle-returning setters use &mut self) ---

    pub(super) fn asr_runner(mut self, runner: Box<dyn AsrRequestRunner>) -> Self {
        self.asr_runner = runner;
        self
    }

    pub(super) fn scripted_asr_texts(mut self, texts: Vec<&str>) -> Self {
        self.asr_runner = Box::new(ScriptedAsrRunner::from_texts(texts));
        self
    }

    pub(super) fn scripted_asr_transcripts(mut self, transcripts: Vec<AsrTranscript>) -> Self {
        self.asr_runner = Box::new(ScriptedAsrRunner::from_transcripts(transcripts));
        self
    }

    pub(super) fn use_manual_asr(&mut self) -> ManualAsrHandle {
        let (runner, handle) = ManualAsrRunner::new();
        self.asr_runner = Box::new(runner);
        handle
    }

    pub(super) fn use_scripted_decisions(
        &mut self,
        decisions: Vec<TurnDecision>,
    ) -> Arc<Mutex<Vec<String>>> {
        let texts = Arc::new(Mutex::new(Vec::new()));
        self.turn_decision_runner =
            Box::new(ScriptedTurnDecisionRunner::new(decisions, texts.clone()));
        texts
    }

    pub(super) fn turn_decision_runner(mut self, runner: Box<dyn TurnDecisionRunner>) -> Self {
        self.turn_decision_runner = runner;
        self
    }

    fn output_sink(mut self, sink: Box<dyn TurnOutputSink>) -> Self {
        self.output_sink = sink;
        self
    }

    pub(super) fn use_recording_sink(&mut self) -> Arc<Mutex<Vec<OutputSnapshot>>> {
        let outputs = Arc::new(Mutex::new(Vec::new()));
        self.output_sink = Box::new(RecordingOutputSink {
            outputs: outputs.clone(),
        });
        outputs
    }

    pub(super) fn use_recording_phrase_sink(&mut self) -> Arc<Mutex<Vec<PhraseOutputSnapshot>>> {
        let outputs = Arc::new(Mutex::new(Vec::new()));
        self.output_sink = Box::new(RecordingPhraseOutputSink {
            outputs: outputs.clone(),
        });
        outputs
    }

    pub(super) fn language_id_runtime(mut self) -> Self {
        self.language_id_runtime = Some(Box::new(TestLanguageIdRuntime));
        self
    }

    fn use_scripted_language_detector(&mut self, languages: Vec<&str>) -> Arc<Mutex<Vec<usize>>> {
        if self.language_id_runtime.is_none() {
            self.language_id_runtime = Some(Box::new(TestLanguageIdRuntime));
        }
        let call_audio_lens = Arc::new(Mutex::new(Vec::new()));
        self.language_id = Some(Box::new(ScriptedLanguageDetector {
            detected_languages: languages.into_iter().map(String::from).collect(),
            call_audio_lens: call_audio_lens.clone(),
        }));
        call_audio_lens
    }

    pub(super) fn build(self) -> (RecognitionDriver, ParapperConfig) {
        let runtime = RecognitionSession::new_for_test_with_all_io(
            &self.config,
            self.turn_session_id,
            self.asr_runner,
            self.turn_decision_runner,
            self.output_sink,
            self.language_id_runtime,
            self.language_id,
        );
        (RecognitionDriver::new(runtime, &self.config), self.config)
    }
}

pub(crate) fn tauri_test_handle() -> tauri::AppHandle {
    let builder = tauri::Builder::default();
    #[cfg(any(windows, target_os = "linux"))]
    let builder = builder.any_thread();
    let app = builder
        .build(tauri::test::mock_context(tauri::test::noop_assets()))
        .expect("test app should build");
    app.handle().clone()
}

#[test]
fn replay_vad_frames_for_runtime_preserves_fifo_order_for_test_harness() {
    let mut runtime = RecordingRecognitionSession::default();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &ParapperConfig::default(),
        vec![(vec![1.0], vad(true)), (vec![2.0], vad(false))],
    );

    assert_eq!(
        runtime.calls,
        vec![
            RuntimeCall::UpdateRuntimeParameters,
            RuntimeCall::VadFrame {
                sample: 1.0,
                is_speech: true,
            },
            RuntimeCall::Step,
            RuntimeCall::VadFrame {
                sample: 2.0,
                is_speech: false,
            },
            RuntimeCall::Step,
        ]
    );
}
