use std::{
    collections::VecDeque,
    ops::Range,
    sync::{Arc, Mutex},
};

use anyhow::{Result, anyhow};
use parapper_models::asr::{
    AsrEngine, AsrLanguage, AsrModel, AsrModelConfig, AsrStreamConfig, AsrTranscript,
    StreamingSessionId,
};

use super::{AsrExecutionRuntime, AsrModelRegistry};
use crate::{
    SegmentCloseReason, SegmentId, SourceId, SourceSessionKey, SttAsrConfig, TurnId, VadResult,
    transcription::{
        route::RecognitionRoute,
        task::{
            AsrRequest, AsrRequestId, AsrTarget, AsrTaskKind, AudioRange, GlobalSampleIndex,
            TurnRevision, VadFrameIndex,
        },
    },
};

const NEMOTRON_CHUNK_SAMPLES: usize = 2_560;
const NEMOTRON_MODEL: AsrModel = AsrModel::Nemotron3_5AsrStreaming0_6BInt8;

#[derive(Default)]
struct Calls {
    starts: Vec<StreamingSessionId>,
    stream_configs: Vec<AsrStreamConfig>,
    streaming_audio: Vec<Vec<f32>>,
    offline_audio: Vec<Vec<f32>>,
    finishes: Vec<StreamingSessionId>,
    cancelled: Vec<StreamingSessionId>,
    streaming_failures: VecDeque<String>,
}

struct RecordingEngine {
    calls: Arc<Mutex<Calls>>,
    transcript: AsrTranscript,
}

impl AsrEngine for RecordingEngine {
    fn recognize(&mut self, samples: &[f32]) -> Result<AsrTranscript> {
        self.calls
            .lock()
            .unwrap()
            .offline_audio
            .push(samples.to_vec());
        Ok(self.transcript.clone())
    }

    fn start_stream(&mut self, session: StreamingSessionId, config: AsrStreamConfig) -> Result<()> {
        let mut calls = self.calls.lock().unwrap();
        calls.starts.push(session);
        calls.stream_configs.push(config);
        Ok(())
    }

    fn push_stream(
        &mut self,
        _session: StreamingSessionId,
        samples: &[f32],
    ) -> Result<AsrTranscript> {
        let mut calls = self.calls.lock().unwrap();
        calls.streaming_audio.push(samples.to_vec());
        if let Some(reason) = calls.streaming_failures.pop_front() {
            return Err(anyhow!(reason));
        }
        Ok(self.transcript.clone())
    }

    fn finish_stream(&mut self, session: StreamingSessionId) -> Result<AsrTranscript> {
        self.calls.lock().unwrap().finishes.push(session);
        Ok(self.transcript.clone())
    }

    fn cancel_stream(&mut self, session: StreamingSessionId) {
        self.calls.lock().unwrap().cancelled.push(session);
    }
}

#[test]
fn same_nemotron_model_with_two_latencies_uses_two_sessions_for_interim_requests() {
    let mut registry = AsrModelRegistry::default();
    let model_configs = [80, 560].map(|ms| AsrModelConfig::nemotron(NEMOTRON_MODEL, ms).unwrap());
    let calls = model_configs.map(|model_config| {
        let calls = Arc::new(Mutex::new(Calls::default()));
        registry
            .insert(
                model_config,
                Box::new(RecordingEngine {
                    calls: calls.clone(),
                    transcript: AsrTranscript::from_text(format!(
                        "{} ms",
                        model_config.latency_ms().unwrap()
                    )),
                }),
            )
            .unwrap();
        calls
    });
    assert!(registry.contains(model_configs[0]));
    assert!(registry.contains(model_configs[1]));
    assert!(!registry.contains(AsrModelConfig::with_default_params(NEMOTRON_MODEL)));
    let mut runtime = AsrExecutionRuntime::new(registry);
    let config = asr_config(AsrModel::ReazonSpeechK2V2, false);

    for (i, (model_config, expected)) in model_configs
        .into_iter()
        .zip(["80 ms", "560 ms"])
        .enumerate()
    {
        let mut request = nemotron_interim_request(
            u64::try_from(i).unwrap() + 1,
            0..NEMOTRON_CHUNK_SAMPLES as u64,
            1.0,
        );
        request.route = RecognitionRoute::from_model_config(model_config);
        let transcript = runtime.execute(&config, &request).unwrap();
        assert_eq!(transcript.text, expected);
    }
    drop(runtime);
    for calls in calls {
        let calls = calls.lock().unwrap();
        assert_eq!(calls.starts, [StreamingSessionId::new(1, Some(1))]);
        assert_eq!(calls.cancelled, calls.starts);
    }
}

#[test]
fn multilingual_nemotron_receives_japanese_hint_for_japanese_completion_without_language_id() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let config = asr_config(AsrModel::ReazonSpeechK2V2, false);
    let request = nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0);

    runtime.execute(&config, &request).unwrap();

    let actual = calls.lock().unwrap().stream_configs.clone();
    drop(runtime);
    assert_eq!(
        actual,
        vec![AsrStreamConfig {
            speech_range_samples: None,
            language_hint: Some(AsrLanguage::Japanese),
        }]
    );
}

#[test]
fn multilingual_nemotron_keeps_auto_prompt_when_language_id_is_enabled() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let mut config = asr_config(AsrModel::ReazonSpeechK2V2, false);
    config.multilingual_enabled = true;
    let request = nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0);

    runtime.execute(&config, &request).unwrap();

    let actual = calls.lock().unwrap().stream_configs.clone();
    drop(runtime);
    assert_eq!(
        actual,
        vec![AsrStreamConfig {
            speech_range_samples: None,
            language_hint: None,
        }]
    );
}

#[test]
fn failed_streaming_delta_cancels_the_model_session_without_replaying_source_audio() {
    let (mut runtime, calls) =
        streaming_runtime(VecDeque::from(["streaming result unavailable".to_string()]));
    let config = asr_config(NEMOTRON_MODEL, false);
    let first = nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0);
    let second = nemotron_interim_request(2, 0..(NEMOTRON_CHUNK_SAMPLES * 2) as u64, 2.0);

    assert!(runtime.execute(&config, &first).is_err());
    runtime.execute(&config, &second).unwrap();

    let calls = calls.lock().unwrap();
    assert_eq!(calls.cancelled, vec![StreamingSessionId::new(1, Some(1))]);
    assert_eq!(
        calls.starts,
        vec![
            StreamingSessionId::new(1, Some(1)),
            StreamingSessionId::new(1, Some(1))
        ]
    );
    assert_eq!(calls.streaming_audio.last().unwrap(), &vec![2.0; 1_280]);
}

#[test]
fn nemotron_completion_request_cancels_interim_but_is_not_promoted_to_offline_recognition() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let config = asr_config(NEMOTRON_MODEL, false);
    let interim = nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0);
    let completion = nemotron_completion_request(2, 0..(NEMOTRON_CHUNK_SAMPLES * 2) as u64);

    runtime.execute(&config, &interim).unwrap();
    let error = runtime.execute(&config, &completion).unwrap_err();

    let calls = calls.lock().unwrap();
    assert_eq!(calls.cancelled, vec![StreamingSessionId::new(1, Some(1))]);
    assert!(calls.offline_audio.is_empty());
    assert!(error.to_string().contains("interim-only"));
}

#[test]
fn source_reset_cancels_only_that_source_and_keeps_other_stream_active() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let config = asr_config(NEMOTRON_MODEL, false);
    let source_a = SourceSessionKey::new(7, SourceId::from("source-a"));
    let source_b = SourceSessionKey::new(7, SourceId::from("source-b"));
    let mut first_a = nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0);
    let mut first_b = first_a.clone();
    first_a.target.source_session = source_a.clone();
    first_b.target.source_session = source_b.clone();

    runtime.execute(&config, &first_a).unwrap();
    runtime.execute(&config, &first_b).unwrap();
    runtime.reset_streaming_sessions_for_source(&source_a);

    let cancelled_after_a_reset = calls.lock().unwrap().cancelled.clone();
    assert_eq!(cancelled_after_a_reset.len(), 1);
    let starts = calls.lock().unwrap().starts.clone();
    assert_ne!(starts[0], starts[1]);

    let mut second_b = nemotron_interim_request(2, 0..(NEMOTRON_CHUNK_SAMPLES * 2) as u64, 2.0);
    second_b.target.source_session = source_b;
    runtime.execute(&config, &second_b).unwrap();
    let calls = calls.lock().unwrap();
    assert_eq!(
        calls.starts.len(),
        2,
        "source B stream must not be restarted by source A reset"
    );
    assert_eq!(calls.streaming_audio.last().unwrap(), &vec![2.0; 1_280]);
}

#[test]
fn explicit_stream_lifecycle_reports_duplicate_start_push_before_start_and_push_after_finish() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let key =
        nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0).streaming_session_key();

    assert!(matches!(
        runtime.push_stream(&key, &[0.0]),
        Err(crate::AsrStreamingLifecycleError::NotStarted(_))
    ));
    runtime
        .start_stream(key.clone(), AsrStreamConfig::default())
        .unwrap();
    assert!(matches!(
        runtime.start_stream(key.clone(), AsrStreamConfig::default()),
        Err(crate::AsrStreamingLifecycleError::AlreadyStarted(_))
    ));
    runtime.push_stream(&key, &[0.0]).unwrap();
    runtime.finish_stream(&key).unwrap();
    assert!(matches!(
        runtime.push_stream(&key, &[0.0]),
        Err(crate::AsrStreamingLifecycleError::NotStarted(_))
    ));
    assert_eq!(
        calls.lock().unwrap().finishes,
        vec![StreamingSessionId::new(1, Some(1))]
    );
}

#[test]
fn cancel_stream_discards_tail_without_calling_backend_finish() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let key =
        nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0).streaming_session_key();

    runtime
        .start_stream(key.clone(), AsrStreamConfig::default())
        .unwrap();
    runtime.push_stream(&key, &[1.0]).unwrap();
    runtime.cancel_stream(&key).unwrap();

    let calls = calls.lock().unwrap();
    assert!(calls.finishes.is_empty());
    assert_eq!(calls.cancelled, vec![StreamingSessionId::new(1, Some(1))]);
}

#[test]
fn offline_request_shifts_model_timestamps_by_inserted_leading_padding() {
    let calls = Arc::new(Mutex::new(Calls::default()));
    let mut models = AsrModelRegistry::default();
    models
        .insert(
            AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
            Box::new(RecordingEngine {
                calls: calls.clone(),
                transcript: AsrTranscript::from_parts(
                    "後半",
                    vec!["後半".to_string()],
                    Some(&[1.0]),
                    Some(&[1.0]),
                ),
            }),
        )
        .unwrap();
    let mut runtime = AsrExecutionRuntime::new(models);
    let request = padded_interim_request();

    let transcript = runtime
        .execute(&asr_config(AsrModel::ReazonSpeechK2V2, false), &request)
        .unwrap();

    assert_eq!(calls.lock().unwrap().offline_audio[0].len(), 42_240);
    assert_eq!(transcript.text, "後半");
    let shifted_start = transcript.tokens[0].start_sec.unwrap();
    assert!((shifted_start - 0.68).abs() < 0.001);
}

#[test]
fn model_registry_rejects_replacing_an_already_registered_live_model() {
    let calls = Arc::new(Mutex::new(Calls::default()));
    let mut models = AsrModelRegistry::default();
    let first = RecordingEngine {
        calls: calls.clone(),
        transcript: AsrTranscript::from_text("first"),
    };
    let second = RecordingEngine {
        calls,
        transcript: AsrTranscript::from_text("second"),
    };

    models
        .insert(
            AsrModelConfig::with_default_params(NEMOTRON_MODEL),
            Box::new(first),
        )
        .unwrap();
    let error = models
        .insert(
            AsrModelConfig::with_default_params(NEMOTRON_MODEL),
            Box::new(second),
        )
        .expect_err("a live model must not be silently replaced");

    assert!(error.to_string().contains("already registered"));
}

#[test]
fn dropping_the_execution_runtime_cancels_each_active_model_stream() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let request = nemotron_interim_request(1, 0..NEMOTRON_CHUNK_SAMPLES as u64, 1.0);

    runtime
        .execute(&asr_config(NEMOTRON_MODEL, false), &request)
        .unwrap();
    drop(runtime);

    assert_eq!(
        calls.lock().unwrap().cancelled,
        vec![StreamingSessionId::new(1, Some(1))]
    );
}

fn streaming_runtime(failures: VecDeque<String>) -> (AsrExecutionRuntime, Arc<Mutex<Calls>>) {
    let calls = Arc::new(Mutex::new(Calls {
        streaming_failures: failures,
        ..Calls::default()
    }));
    let mut models = AsrModelRegistry::default();
    models
        .insert(
            AsrModelConfig::with_default_params(NEMOTRON_MODEL),
            Box::new(RecordingEngine {
                calls: calls.clone(),
                transcript: AsrTranscript::from_text("interim"),
            }),
        )
        .unwrap();
    (AsrExecutionRuntime::new(models), calls)
}

fn asr_config(model: AsrModel, normalize_input_audio: bool) -> SttAsrConfig {
    SttAsrConfig {
        language: model.language(),
        model,
        interim_model: None,
        normalize_input_audio,
        multilingual_enabled: false,
        enabled_models: vec![model],
    }
}

fn padded_interim_request() -> AsrRequest {
    AsrRequest {
        request_id: AsrRequestId(1),
        kind: AsrTaskKind::InterimDisplay,
        target: AsrTarget::new(
            TurnId(1),
            TurnRevision(0),
            AudioRange::new(GlobalSampleIndex(0), GlobalSampleIndex(32_000)),
            Some(SegmentId(1)),
            Some(SegmentId(1)),
        ),
        route: RecognitionRoute::from_model(AsrModel::ReazonSpeechK2V2),
        detected_language: None,
        audio: vec![0.0; 32_000],
        vad_results: vec![vad(true), vad(true), vad(false), vad(true)],
        source_audio: vec![0.0; 32_000],
        source_vad_results: vec![vad(true), vad(true), vad(false), vad(true)],
        close_reason: Some(SegmentCloseReason::InterimResultSilenceReached),
        queued_at: web_time::Instant::now(),
        created_at_frame: VadFrameIndex(1),
    }
}

fn nemotron_interim_request(request_id: u64, range: Range<u64>, sample: f32) -> AsrRequest {
    let len = usize::try_from(range.end - range.start).unwrap();
    let chunk_len = NEMOTRON_CHUNK_SAMPLES.min(len);
    AsrRequest {
        request_id: AsrRequestId(request_id),
        kind: AsrTaskKind::InterimDisplay,
        target: AsrTarget::new(
            TurnId(1),
            TurnRevision(0),
            AudioRange::new(GlobalSampleIndex(range.start), GlobalSampleIndex(range.end)),
            Some(SegmentId(1)),
            Some(SegmentId(1)),
        ),
        route: RecognitionRoute::from_model(NEMOTRON_MODEL),
        detected_language: None,
        audio: vec![sample; chunk_len],
        vad_results: vec![vad(true)],
        source_audio: vec![sample; len],
        source_vad_results: vec![vad(true)],
        close_reason: Some(SegmentCloseReason::InterimChunkReached),
        queued_at: web_time::Instant::now(),
        created_at_frame: VadFrameIndex(request_id),
    }
}

fn nemotron_completion_request(request_id: u64, range: Range<u64>) -> AsrRequest {
    let len = usize::try_from(range.end - range.start).unwrap();
    AsrRequest {
        request_id: AsrRequestId(request_id),
        kind: AsrTaskKind::CompletionCheck,
        target: AsrTarget::new(
            TurnId(1),
            TurnRevision(0),
            AudioRange::new(GlobalSampleIndex(range.start), GlobalSampleIndex(range.end)),
            Some(SegmentId(1)),
            Some(SegmentId(1)),
        ),
        route: RecognitionRoute::from_model(NEMOTRON_MODEL),
        detected_language: None,
        audio: vec![1.0; len],
        vad_results: vec![vad(true), vad(false)],
        source_audio: vec![1.0; len],
        source_vad_results: vec![vad(true), vad(false)],
        close_reason: Some(SegmentCloseReason::EndSilenceReached),
        queued_at: web_time::Instant::now(),
        created_at_frame: VadFrameIndex(request_id),
    }
}

fn vad(is_speech: bool) -> VadResult {
    VadResult {
        probability: if is_speech { 0.9 } else { 0.0 },
        is_speech,
    }
}

#[test]
fn nemotron_pushes_80ms_with_one_legacy_bootstrap_regardless_of_request_granularity() {
    for normalize in [false, true] {
        let mut source = vec![0.1_f32; 6_400];
        source[0] = 1.0; // The initial fade removes this peak before normalization.
        source[2_560..3_840].fill(0.5);
        let mut expected = vec![0.0; 1_280];
        let faded: Vec<_> = source[..1_280]
            .iter()
            .enumerate()
            .map(|(index, sample)| sample * (f32::from(u16::try_from(index).unwrap()) / 1280.0))
            .collect();
        expected.extend(faded);
        expected.extend_from_slice(&source[1_280..]);
        for request_samples in [512, 1_280, 6_400] {
            let (mut runtime, calls) = streaming_runtime(VecDeque::new());
            let config = asr_config(NEMOTRON_MODEL, normalize);
            let mut consumed = 0;
            for delta in source.chunks(request_samples) {
                consumed += delta.len();
                let mut request =
                    nemotron_interim_request(1, 0..u64::try_from(consumed).unwrap(), 0.0);
                request.audio = delta.to_vec();
                request.source_audio = source[..consumed].to_vec();
                request.source_vad_results = vec![VadResult {
                    is_speech: true,
                    probability: 1.0,
                }];
                runtime.execute(&config, &request).unwrap();
                if consumed < 1_280 {
                    assert!(
                        calls.lock().unwrap().streaming_audio.is_empty(),
                        "hold a short delta without padding"
                    );
                }
            }
            let actual_audio = calls.lock().unwrap().streaming_audio.clone();
            assert_eq!(
                actual_audio,
                expected
                    .chunks(1_280)
                    .map(<[f32]>::to_vec)
                    .collect::<Vec<_>>(),
                "normalize={normalize}, request_samples={request_samples}"
            );
            assert_eq!(
                calls.lock().unwrap().stream_configs[0].speech_range_samples,
                None,
                "already prepared PCM must not be bootstrapped twice"
            );
        }
    }
}

#[test]
fn nemotron_bootstrap_uses_existing_vad_preroll_once_without_clamping_speech_to_first_80ms() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let config = asr_config(NEMOTRON_MODEL, true);
    let source = [vec![0.0; 2_560], vec![0.25; 3_840]].concat();
    let mut start = 0;
    // SegmentStarted contains VAD pre-roll plus the speech-start threshold;
    // subsequent SegmentExtended events supply 32ms deltas.
    for end in (3_584..6_400).step_by(512).chain(std::iter::once(6_400)) {
        let mut request = nemotron_interim_request(1, 0..u64::try_from(end).unwrap(), 0.0);
        request.audio = source[start..end].to_vec();
        request.source_audio = source[..end].to_vec();
        request.source_vad_results = (0..end / 512).map(|index| vad(index >= 5)).collect();
        runtime.execute(&config, &request).unwrap();
        start = end;
    }
    let actual = calls.lock().unwrap().streaming_audio.clone();
    assert_eq!(
        actual,
        vec![
            vec![0.0; 1_280],
            vec![0.25; 1_280],
            vec![0.25; 1_280],
            vec![0.25; 1_280]
        ]
    );
}

#[test]
fn ordinary_asr_normalizes_each_vad_td_unit_as_a_whole_including_interim() {
    let calls = Arc::new(Mutex::new(Calls::default()));
    let mut models = AsrModelRegistry::default();
    models
        .insert(
            AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
            Box::new(RecordingEngine {
                calls: calls.clone(),
                transcript: AsrTranscript::from_text("recognized"),
            }),
        )
        .unwrap();
    let mut runtime = AsrExecutionRuntime::new(models);
    for (kind, amplitude) in [
        (AsrTaskKind::InterimDisplay, 0.5),
        (AsrTaskKind::CompletionCheck, 0.25),
    ] {
        let mut request = padded_interim_request();
        request.kind = kind;
        request.audio[4_000..8_000].fill(amplitude);
        request.audio[12_000..16_000].fill(amplitude / 5.0);
        runtime
            .execute(&asr_config(AsrModel::ReazonSpeechK2V2, true), &request)
            .unwrap();
    }
    let actual = calls.lock().unwrap().offline_audio.clone();
    assert_eq!(actual.len(), 2);
    for audio in actual {
        let peak = audio.iter().copied().fold(0.0_f32, f32::max);
        assert!((peak - 0.95).abs() < 0.000_001);
        // 320ms leading edge silence; the quieter region stays five times quieter.
        assert!((audio[5_120 + 14_000] - 0.19).abs() < 0.000_001);
    }
}

#[test]
fn explicit_stream_finish_flushes_real_sub_80ms_tail_and_keeps_bootstrap_timestamp_offset() {
    let calls = Arc::new(Mutex::new(Calls::default()));
    let mut models = AsrModelRegistry::default();
    models
        .insert(
            AsrModelConfig::with_default_params(NEMOTRON_MODEL),
            Box::new(RecordingEngine {
                calls: calls.clone(),
                transcript: AsrTranscript::from_parts(
                    "text",
                    vec!["text".into()],
                    Some(&[1.0]),
                    None,
                ),
            }),
        )
        .unwrap();
    let mut runtime = AsrExecutionRuntime::new(models);
    let config = asr_config(NEMOTRON_MODEL, true);
    let mut request = nemotron_interim_request(1, 0..1_280, 0.1);
    let first = runtime.execute(&config, &request).unwrap();
    request.audio = vec![0.2; 512];
    runtime.execute(&config, &request).unwrap();
    assert_eq!(
        calls.lock().unwrap().streaming_audio.len(),
        2,
        "short tail stays buffered"
    );
    let final_text = runtime
        .finish_stream(&request.streaming_session_key())
        .unwrap();
    let actual = calls.lock().unwrap().streaming_audio.clone();
    assert_eq!(actual.len(), 3);
    assert_eq!(
        actual[2],
        vec![0.2; 512],
        "explicit finish must not normalize or pad the real tail"
    );
    assert_eq!(
        final_text, first,
        "the synthetic prefix offset is removed exactly once in both outputs"
    );
    assert!((final_text.tokens[0].start_sec.unwrap() - 0.92).abs() < 0.000_001);
}

#[test]
fn streaming_execution_yields_after_each_80ms_and_resumes_without_replaying_audio() {
    let (mut runtime, calls) = streaming_runtime(VecDeque::new());
    let config = asr_config(AsrModel::ReazonSpeechK2V2, false);
    let request = nemotron_interim_request(1, 0..5120, 0.25);
    let mut steps = 0;
    loop {
        let before = calls.lock().unwrap().streaming_audio.len();
        let result = runtime.execute_step(&config, &request).unwrap();
        let after = calls.lock().unwrap().streaming_audio.len();
        assert_eq!(
            after - before,
            1,
            "return control after exactly one model push"
        );
        steps += 1;
        assert!(
            steps <= 8,
            "resumption must finish without replaying the request"
        );
        if result.is_some() {
            break;
        }
    }
    let actual = calls.lock().unwrap().streaming_audio.clone();
    let (mut uninterrupted, reference) = streaming_runtime(VecDeque::new());
    uninterrupted.execute(&config, &request).unwrap();
    assert_eq!(actual, reference.lock().unwrap().streaming_audio);
    assert!(actual.iter().all(|chunk| chunk.len() == 1280));
}
