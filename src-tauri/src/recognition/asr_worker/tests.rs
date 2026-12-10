use super::{
    AsrRequestRunner, AsrRuntimePoolHandle, AsrWorkerStartupSender, EngineAsrRequestRunner,
    queue::PendingAsrRequests,
    worker::{AsrWorkerCommand, run_engine_asr_request_worker, run_loaded_asr_worker},
};
use crate::{
    config::{AsrModel, ParapperConfig},
    recognition::events::MissingModelEvent,
};
use parapper_models::vad::VadResult;
use parapper_stt_engine::{
    AsrExecutionRuntime, SegmentCloseReason, SegmentId, SourceId, SourceSessionKey, TurnId,
    transcription::{
        route::RecognitionRoute,
        task::{
            AsrRequest, AsrRequestId, AsrResult, AsrResultStatus, AsrTarget, AsrTaskKind,
            AudioRange, GlobalSampleIndex, TurnRevision, VadFrameIndex,
        },
    },
};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::AppHandle;

#[cfg(not(target_os = "macos"))]
#[test]
fn stream_reset_resolves_accepted_interim_so_completion_can_follow() {
    for source_scoped in [false, true] {
        let handle = tauri_test_handle();
        let config = config_with_missing_model_dir("reset-accepted-request");
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let (commands, receiver) = mpsc::channel();
        let (results, default_output) = mpsc::channel();
        let (lane_results, lane_output) = mpsc::channel();
        let output = if source_scoped {
            &lane_output
        } else {
            &default_output
        };
        let send_request = |request: AsrRequest| {
            commands
                .send(if source_scoped {
                    AsrWorkerCommand::RequestFor(Box::new(request), lane_results.clone())
                } else {
                    AsrWorkerCommand::Request(Box::new(request))
                })
                .unwrap();
        };
        let mut request = test_asr_request(91);
        request.kind = AsrTaskKind::InterimDisplay;
        request.close_reason = Some(SegmentCloseReason::InterimChunkReached);
        request.route = RecognitionRoute::from_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8);
        if source_scoped {
            request.target.source_session = SourceSessionKey::new(7, SourceId::from("speaker-a"));
        }
        let expected = AsrResult {
            request_id: request.request_id,
            kind: request.kind,
            target: request.target.clone(),
            route: request.route,
            status: AsrResultStatus::Cancelled,
            completed_at_frame: request.created_at_frame,
            elapsed_millis: 0,
        };
        // Production worker boundary: an accepted interim and EndSilence reset
        // reach the busy worker together. The driver cannot submit completion
        // until the accepted interim produces its result (including cancellation).
        send_request(request.clone());
        commands
            .send(if source_scoped {
                AsrWorkerCommand::ResetStreamingSessionsForSource(
                    request.target.source_session.clone(),
                )
            } else {
                AsrWorkerCommand::ResetStreamingSessions
            })
            .unwrap();
        let worker = thread::spawn(move || {
            run_engine_asr_request_worker(
                &handle,
                &config,
                &receiver,
                &results,
                &worker_stop,
                None,
            );
        });
        let result = output.recv_timeout(Duration::from_secs(2));
        request.request_id = AsrRequestId(92);
        request.route = RecognitionRoute::from_model(AsrModel::ReazonSpeechK2V2);
        request.kind = AsrTaskKind::CompletionCheck;
        request.close_reason = Some(SegmentCloseReason::EndSilenceReached);
        send_request(request.clone());
        let completion = output.recv_timeout(Duration::from_secs(2));
        let extra = output.recv_timeout(Duration::from_millis(50));
        stop.store(true, Ordering::Release);
        worker.join().unwrap();
        assert_eq!(result, Ok(expected), "source_scoped={source_scoped}");
        let completion = completion.expect("completion must execute after reset");
        // No model is loaded: failure proves the completion reached execution,
        // while cancelled interim skipped model execution entirely.
        assert!(
            matches!(&completion.status, AsrResultStatus::Failed(reason) if reason.contains("was not preloaded")),
            "unexpected completion: {completion:?}"
        );
        assert_eq!(
            completion,
            AsrResult {
                request_id: request.request_id,
                kind: request.kind,
                target: request.target,
                route: request.route,
                status: completion.status.clone(),
                completed_at_frame: request.created_at_frame,
                elapsed_millis: completion.elapsed_millis,
            }
        );
        assert_eq!(extra, Err(RecvTimeoutError::Timeout));
        if source_scoped {
            assert!(default_output.try_iter().collect::<Vec<_>>().is_empty());
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn engine_asr_request_worker_reports_initial_preload_failure_without_waiting_for_request() {
    let handle = tauri_test_handle();
    let config = config_with_missing_model_dir("worker-startup-signal");
    let stop_requested = Arc::new(AtomicBool::new(false));
    let (_request_sender, request_receiver) = mpsc::channel();
    let (result_sender, result_receiver) = mpsc::channel();
    let (startup_report_sender, startup_receiver) = mpsc::channel();
    let startup_sender =
        AsrWorkerStartupSender::new(SourceId::legacy_single_source(), startup_report_sender);
    let worker_config = config.clone();
    let worker_stop = stop_requested.clone();
    let worker = thread::spawn(move || {
        run_engine_asr_request_worker(
            &handle,
            &worker_config,
            &request_receiver,
            &result_sender,
            &worker_stop,
            Some(startup_sender),
        );
    });

    let startup_report = startup_receiver
        .recv_timeout(Duration::from_secs(2))
        .expect("worker should report initial ASR preload before any request is submitted");
    assert_eq!(
        startup_report.source_id,
        SourceId::legacy_single_source(),
        "startup readiness must retain the source selected by the recognition worker"
    );

    stop_requested.store(true, Ordering::Release);
    worker.join().expect("worker should exit cleanly");
    assert!(
        matches!(startup_report.result, Err(ref errors) if errors.iter().any(|error| error.contains("Failed to preload"))),
        "missing ASR models must be reported through startup readiness, got {:?}",
        startup_report.result
    );
    assert!(
        result_receiver.try_recv().is_err(),
        "startup preload failure must not require or synthesize an ASR request result"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn engine_asr_request_worker_processes_request_and_returns_failed_result_when_engine_missing() {
    let handle = tauri_test_handle();
    let config = config_with_missing_model_dir("worker-processes-request");
    let stop_requested = Arc::new(AtomicBool::new(false));
    let (request_sender, request_receiver) = mpsc::channel();
    let (result_sender, result_receiver) = mpsc::channel();
    let worker_config = config.clone();
    let worker_stop = stop_requested.clone();
    let worker = thread::spawn(move || {
        run_engine_asr_request_worker(
            &handle,
            &worker_config,
            &request_receiver,
            &result_sender,
            &worker_stop,
            None,
        );
    });
    let request = test_asr_request(7);

    request_sender
        .send(AsrWorkerCommand::Request(Box::new(request.clone())))
        .expect("worker request channel should accept a request");
    let result = result_receiver
        .recv_timeout(Duration::from_secs(2))
        .expect("worker should send a result for the submitted request");
    stop_requested.store(true, Ordering::Release);
    drop(request_sender);
    worker.join().expect("worker should exit cleanly");

    assert_eq!(result.request_id, request.request_id);
    assert_eq!(result.kind, request.kind);
    assert_eq!(result.target, request.target);
    assert_eq!(result.route, request.route);
    assert!(
        matches!(result.status, AsrResultStatus::Failed(ref reason) if reason.contains("was not preloaded")),
        "a missing model must surface as a failed ASR result, got {:?}",
        result.status
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn engine_asr_request_worker_exits_after_request_channel_disconnects() {
    let handle = tauri_test_handle();
    let config = config_with_missing_model_dir("worker-disconnect");
    let stop_requested = Arc::new(AtomicBool::new(false));
    let (request_sender, request_receiver) = mpsc::channel();
    let (result_sender, result_receiver) = mpsc::channel();
    drop(request_sender);

    run_engine_asr_request_worker(
        &handle,
        &config,
        &request_receiver,
        &result_sender,
        &stop_requested,
        None,
    );

    assert!(
        result_receiver.try_recv().is_err(),
        "disconnecting the request channel without a request must not produce a result"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn engine_asr_request_worker_observes_stop_request_after_timeout_tick() {
    let handle = tauri_test_handle();
    let config = config_with_missing_model_dir("worker-stop");
    let stop_requested = Arc::new(AtomicBool::new(false));
    let (_request_sender, request_receiver) = mpsc::channel();
    let (result_sender, result_receiver) = mpsc::channel();
    let worker_config = config.clone();
    let worker_stop = stop_requested.clone();
    let worker = thread::spawn(move || {
        run_engine_asr_request_worker(
            &handle,
            &worker_config,
            &request_receiver,
            &result_sender,
            &worker_stop,
            None,
        );
    });

    thread::sleep(Duration::from_millis(150));
    stop_requested.store(true, Ordering::Release);
    worker
        .join()
        .expect("worker should stop after a timeout tick");

    assert!(
        result_receiver.try_recv().is_err(),
        "a stop request without submitted ASR work must not produce a result"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn engine_asr_request_runner_shutdown_sets_stop_and_takes_worker_handles() {
    let handle = tauri_test_handle();
    let config = config_with_missing_model_dir("runner-shutdown");
    let mut runner = EngineAsrRequestRunner::new(handle, &config, None);

    runner.shutdown();
    runner.shutdown();

    assert!(runner.stop_requested.load(Ordering::Acquire));
    assert!(runner.request_sender.is_none());
    assert!(runner.join_handle.is_none());
}

#[test]
fn engine_asr_request_runner_submit_sends_request_over_channel() {
    let (request_sender, request_receiver) = mpsc::channel();
    let (_result_sender, result_receiver) = mpsc::channel();
    let mut runner = EngineAsrRequestRunner {
        request_sender: Some(request_sender),
        result_receiver,
        stop_requested: Arc::new(AtomicBool::new(false)),
        join_handle: None,
        routed_result: false,
        result_sender: None,
        normalize_state: None,
    };
    let request = test_asr_request(9);

    runner.submit(request.clone());

    let submitted = request_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("submit should forward the ASR request to the worker channel");
    let AsrWorkerCommand::Request(submitted) = submitted else {
        panic!("submit must send an ASR request command");
    };
    assert_eq!(submitted.request_id, request.request_id);
    assert_eq!(submitted.target, request.target);
}

#[test]
fn normalization_update_is_ordered_before_the_following_asr_request() {
    let (request_sender, request_receiver) = mpsc::channel();
    let (_result_sender, result_receiver) = mpsc::channel();
    let mut runner = EngineAsrRequestRunner {
        request_sender: Some(request_sender),
        result_receiver,
        stop_requested: Arc::new(AtomicBool::new(false)),
        join_handle: None,
        routed_result: false,
        result_sender: None,
        normalize_state: None,
    };
    let request = test_asr_request(10);

    runner.set_normalize_input_audio(false);
    runner.submit(request.clone());

    assert!(matches!(
        request_receiver.recv_timeout(Duration::from_secs(1)),
        Ok(AsrWorkerCommand::SetNormalizeInputAudio(false))
    ));
    let submitted = request_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("the ASR request must follow its normalization update");
    let AsrWorkerCommand::Request(submitted) = submitted else {
        panic!("normalization must be followed by the ASR request command");
    };
    assert_eq!(submitted.request_id, request.request_id);
}

#[test]
fn engine_asr_request_runner_reset_streaming_sessions_sends_reset_command() {
    let (request_sender, request_receiver) = mpsc::channel();
    let (_result_sender, result_receiver) = mpsc::channel();
    let mut runner = EngineAsrRequestRunner {
        request_sender: Some(request_sender),
        result_receiver,
        stop_requested: Arc::new(AtomicBool::new(false)),
        join_handle: None,
        routed_result: false,
        result_sender: None,
        normalize_state: None,
    };

    runner.reset_streaming_sessions();

    let submitted = request_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("reset should forward the streaming reset command to the worker channel");
    assert!(matches!(
        submitted,
        AsrWorkerCommand::ResetStreamingSessions
    ));
}

#[test]
fn engine_asr_request_runner_source_reset_forwards_only_the_source_key() {
    let (request_sender, request_receiver) = mpsc::channel();
    let (_result_sender, result_receiver) = mpsc::channel();
    let mut runner = EngineAsrRequestRunner {
        request_sender: Some(request_sender),
        result_receiver,
        stop_requested: Arc::new(AtomicBool::new(false)),
        join_handle: None,
        routed_result: false,
        result_sender: None,
        normalize_state: None,
    };
    let source = SourceSessionKey::new(42, SourceId::from("source-a"));

    runner.reset_streaming_sessions_for_source(&source);

    let submitted = request_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("source reset should reach the worker command channel");
    assert!(matches!(
        submitted,
        AsrWorkerCommand::ResetStreamingSessionsForSource(ref actual) if actual == &source
    ));
    assert!(
        request_receiver
            .recv_timeout(Duration::from_millis(20))
            .is_err(),
        "source reset must not enqueue an additional pool-wide reset"
    );
}

fn test_asr_request(request_id: u64) -> AsrRequest {
    AsrRequest {
        request_id: AsrRequestId(request_id),
        kind: AsrTaskKind::CompletionCheck,
        target: AsrTarget::new(
            TurnId(1),
            TurnRevision(0),
            AudioRange::new(GlobalSampleIndex(0), GlobalSampleIndex(4)),
            Some(SegmentId(1)),
            Some(SegmentId(1)),
        ),
        route: RecognitionRoute::from_model(ParapperConfig::default().asr.model),
        detected_language: None,
        audio: vec![0.0, 0.25, -0.25, 0.5],
        vad_results: vec![VadResult {
            probability: 0.9,
            is_speech: true,
        }],
        source_audio: vec![0.0, 0.25, -0.25, 0.5],
        source_vad_results: vec![VadResult {
            probability: 0.9,
            is_speech: true,
        }],
        close_reason: Some(SegmentCloseReason::EndSilenceReached),
        queued_at: std::time::Instant::now(),
        created_at_frame: VadFrameIndex(1),
    }
}

fn config_with_missing_model_dir(test_name: &str) -> ParapperConfig {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after unix epoch")
        .as_nanos();
    let missing_dir = std::env::temp_dir().join(format!(
        "parapper-missing-asr-model-{test_name}-{}-{unique}",
        std::process::id()
    ));
    parapper_config! {
        model_dir: Some(missing_dir.to_string_lossy().into_owned()),
        ..ParapperConfig::default()
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn busy_worker_executes_oldest_source_completions_before_interim_and_routes_every_result() {
    let handle = tauri_test_handle();
    let config = config_with_missing_model_dir("completion-priority");
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = stop.clone();
    let (commands, receiver) = mpsc::channel();
    let (results, default_output) = mpsc::channel();
    let (lane_results, output) = mpsc::channel();
    let start = Instant::now();
    let mut expected = Vec::new();
    // Commands accumulated while the worker was unavailable. Exercise the
    // production command drain, scheduler, execution and routed reply path.
    for (id, source, kind, order) in [
        (1, "a", AsrTaskKind::InterimDisplay, 0),
        (2, "b", AsrTaskKind::CompletionCheck, 2),
        (3, "a", AsrTaskKind::Rerecognition, 1),
    ] {
        let mut request = test_asr_request(id);
        request.kind = kind;
        request.queued_at = start + Duration::from_millis(order);
        request
            .target
            .set_source_session(SourceSessionKey::new(9, SourceId::from(source)));
        expected.push((request.request_id, request.kind, request.target.clone()));
        commands
            .send(AsrWorkerCommand::RequestFor(
                Box::new(request),
                lane_results.clone(),
            ))
            .unwrap();
    }
    let worker = thread::spawn(move || {
        run_engine_asr_request_worker(&handle, &config, &receiver, &results, &worker_stop, None);
    });
    let replies = (0..expected.len())
        .map(|_| output.recv_timeout(Duration::from_secs(2)))
        .collect::<Vec<_>>();
    let extra = output.recv_timeout(Duration::from_millis(50));
    stop.store(true, Ordering::Release);
    worker.join().unwrap();
    let actual = replies.into_iter().map(|result| {
        let result = result.expect("every accepted request must receive a routed reply");
        assert!(matches!(&result.status, AsrResultStatus::Failed(reason) if reason.contains("was not preloaded")));
        (result.request_id, result.kind, result.target)
    }).collect::<Vec<_>>();
    assert_eq!(
        actual,
        vec![
            expected[2].clone(),
            expected[1].clone(),
            expected[0].clone()
        ]
    );
    assert_eq!(extra, Err(RecvTimeoutError::Timeout));
    assert!(default_output.try_iter().next().is_none());
}

struct InterruptibleModel {
    operations: Arc<Mutex<Vec<&'static str>>>,
    on_first_push: Option<(Sender<AsrWorkerCommand>, AsrWorkerCommand)>,
}

impl parapper_models::asr::AsrEngine for InterruptibleModel {
    fn recognize(&mut self, _: &[f32]) -> anyhow::Result<parapper_models::asr::AsrTranscript> {
        self.operations.lock().unwrap().push("final");
        thread::sleep(Duration::from_millis(200));
        Ok(parapper_models::asr::AsrTranscript::from_text("final"))
    }
    fn start_stream(
        &mut self,
        _: parapper_models::asr::StreamingSessionId,
        _: parapper_models::asr::AsrStreamConfig,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn push_stream(
        &mut self,
        _: parapper_models::asr::StreamingSessionId,
        samples: &[f32],
    ) -> anyhow::Result<parapper_models::asr::AsrTranscript> {
        assert_eq!(samples.len(), 1280);
        self.operations.lock().unwrap().push("80ms");
        if let Some((sender, command)) = self.on_first_push.take() {
            sender.send(command).unwrap();
        }
        Ok(parapper_models::asr::AsrTranscript::from_text("interim"))
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn completion_preempts_after_80ms_without_charging_other_source_work_to_streaming_time() {
    let handle = tauri_test_handle();
    let config = ParapperConfig::default();
    let (commands, receiver) = mpsc::channel();
    let (results, output) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = stop.clone();
    let operations = Arc::new(Mutex::new(Vec::new()));
    let mut final_request = test_asr_request(2);
    final_request
        .target
        .set_source_session(SourceSessionKey::new(1, SourceId::from("b")));
    final_request.kind = AsrTaskKind::CompletionCheck;
    final_request.route = RecognitionRoute::from_model(AsrModel::ReazonSpeechK2V2);
    let mut registry = parapper_stt_engine::AsrModelRegistry::default();
    registry
        .insert(
            parapper_stt_engine::AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
            Box::new(InterruptibleModel {
                operations: operations.clone(),
                on_first_push: None,
            }),
        )
        .unwrap();
    let model = AsrModel::Nemotron3_5AsrStreaming0_6BInt8;
    registry
        .insert(
            parapper_stt_engine::AsrModelConfig::with_default_params(model),
            Box::new(InterruptibleModel {
                operations: operations.clone(),
                on_first_push: Some((
                    commands.clone(),
                    AsrWorkerCommand::Request(Box::new(final_request)),
                )),
            }),
        )
        .unwrap();
    let mut interim = test_asr_request(1);
    interim.kind = AsrTaskKind::InterimDisplay;
    interim.close_reason = Some(SegmentCloseReason::InterimChunkReached);
    interim.route = RecognitionRoute::from_model(model);
    interim.audio = vec![0.25; 5120];
    interim.source_audio.clone_from(&interim.audio);
    interim.vad_results = vec![VadResult {
        probability: 1.0,
        is_speech: true,
    }];
    interim.source_vad_results.clone_from(&interim.vad_results);
    commands
        .send(AsrWorkerCommand::Request(Box::new(interim)))
        .unwrap();
    let worker = thread::spawn(move || {
        run_loaded_asr_worker(
            &handle,
            config,
            &receiver,
            &results,
            &worker_stop,
            AsrExecutionRuntime::new(registry),
        );
    });
    let first = output.recv_timeout(Duration::from_secs(2));
    let second = output.recv_timeout(Duration::from_secs(2));
    let extra = output.recv_timeout(Duration::from_millis(50));
    stop.store(true, Ordering::Release);
    worker.join().unwrap();
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(first.request_id, AsrRequestId(2));
    assert_eq!(second.request_id, AsrRequestId(1));
    assert!(first.elapsed_millis >= 200);
    assert!(
        second.elapsed_millis < 150,
        "streaming processing time must exclude the other source's 200ms inference: {}",
        second.elapsed_millis
    );
    let actual = operations.lock().unwrap();
    assert_eq!(&actual[..2], &["80ms", "final"]);
    assert!(actual[2..].iter().all(|operation| *operation == "80ms"));
    assert_eq!(extra, Err(RecvTimeoutError::Timeout));
}

#[test]
fn queued_completions_precede_interims_across_models_and_keep_occurrence_order() {
    let mut pending = PendingAsrRequests::default();
    let start = Instant::now();
    // The older completion reaches the shared worker later, after waiting
    // in its source driver. Neither completion may be merged or dropped.
    for (id, source, kind, age) in [
        (1, "a", AsrTaskKind::InterimDisplay, 0),
        (2, "b", AsrTaskKind::CompletionCheck, 20),
        (3, "a", AsrTaskKind::Rerecognition, 10),
        (4, "b", AsrTaskKind::InterimDisplay, 30),
        (5, "a", AsrTaskKind::CompletionCheck, 10),
    ] {
        let mut request = test_asr_request(id);
        request.kind = kind;
        request.queued_at = start + Duration::from_millis(age);
        request
            .target
            .set_source_session(SourceSessionKey::new(1, SourceId::from(source)));
        request.route = RecognitionRoute::from_model(if source == "a" {
            AsrModel::ReazonSpeechK2V2
        } else {
            AsrModel::NemoParakeetTdt0_6BV2Int8
        });
        pending.push(Box::new(request), None);
    }
    let mut ids = Vec::new();
    while let Some(request) = pending.pop() {
        ids.push(request.request.request_id.0);
    }
    assert_eq!(ids, vec![3, 5, 2, 1, 4]);
}

#[test]
fn pooled_dispatch_rotates_sources_while_preserving_each_source_fifo() {
    let source_a = SourceSessionKey::new(1, SourceId::from("source-a"));
    let source_b = SourceSessionKey::new(1, SourceId::from("source-b"));
    let model_one = AsrModel::ReazonSpeechK2V2;
    let mut pending = PendingAsrRequests::default();
    for (id, source) in [
        (1, source_a.clone()),
        (2, source_a.clone()),
        (3, source_b.clone()),
        (4, source_b.clone()),
    ] {
        let mut request = test_asr_request(id);
        request.kind = AsrTaskKind::InterimDisplay;
        request.route = RecognitionRoute::from_model(model_one);
        request.target.set_source_session(source);
        pending.push(Box::new(request), None);
    }

    let dispatched = (0..4)
        .map(|_| pending.pop().expect("queued request"))
        .map(|request| request.request.request_id.0)
        .collect::<Vec<_>>();
    assert_eq!(dispatched, vec![1, 3, 2, 4]);
}

#[test]
fn pooled_dispatch_rotates_ready_models_instead_of_draining_one_model_first() {
    let source_a = SourceSessionKey::new(1, SourceId::from("source-a"));
    let source_b = SourceSessionKey::new(1, SourceId::from("source-b"));
    let model_one = AsrModel::ReazonSpeechK2V2;
    let model_two = AsrModel::NemoParakeetTdt0_6BV2Int8;
    let mut pending = PendingAsrRequests::default();
    for (id, source, model) in [
        (1, source_a.clone(), model_one),
        (2, source_a.clone(), model_one),
        (3, source_b.clone(), model_two),
        (4, source_b.clone(), model_two),
    ] {
        let mut request = test_asr_request(id);
        request.kind = AsrTaskKind::InterimDisplay;
        request.route = RecognitionRoute::from_model(model);
        request.target.set_source_session(source);
        pending.push(Box::new(request), None);
    }

    let dispatched = (0..4)
        .map(|_| pending.pop().expect("queued request"))
        .map(|request| request.request.request_id.0)
        .collect::<Vec<_>>();
    assert_eq!(dispatched, vec![1, 3, 2, 4]);
}

#[test]
fn pooled_runner_routes_reverse_completion_to_the_originating_source_handle() {
    let (request_sender, request_receiver) = mpsc::channel();
    let pool = AsrRuntimePoolHandle {
        command_sender: request_sender,
        normalize_state: Arc::new(Mutex::new(None)),
    };
    let mut runner_a = EngineAsrRequestRunner::from_pool(&pool);
    let mut runner_b = EngineAsrRequestRunner::from_pool(&pool);
    let request_a = test_asr_request(41);
    let mut request_b = test_asr_request(42);
    request_b
        .target
        .set_source_session(SourceSessionKey::new(3, SourceId::from("source-b")));

    assert!(runner_a.submit(request_a.clone()));
    assert!(runner_b.submit(request_b.clone()));
    let AsrWorkerCommand::RequestFor(request_a, destination_a) =
        request_receiver.recv().expect("request A")
    else {
        panic!("pooled runner must use routed request commands");
    };
    let AsrWorkerCommand::RequestFor(request_b, destination_b) =
        request_receiver.recv().expect("request B")
    else {
        panic!("pooled runner must use routed request commands");
    };
    let result_b = AsrResult {
        request_id: request_b.request_id,
        kind: request_b.kind,
        target: request_b.target.clone(),
        route: request_b.route,
        status: AsrResultStatus::Failed("b".to_owned()),
        completed_at_frame: request_b.created_at_frame,
        elapsed_millis: 2,
    };
    let result_a = AsrResult {
        request_id: request_a.request_id,
        kind: request_a.kind,
        target: request_a.target.clone(),
        route: request_a.route,
        status: AsrResultStatus::Failed("a".to_owned()),
        completed_at_frame: request_a.created_at_frame,
        elapsed_millis: 1,
    };
    destination_b.send(result_b.clone()).expect("B receiver");
    destination_a.send(result_a.clone()).expect("A receiver");
    assert_eq!(runner_a.try_recv_result(), Some(result_a));
    assert_eq!(runner_b.try_recv_result(), Some(result_b));
}

#[test]
fn source_reset_cancels_only_interim_and_preserves_completion_and_other_sources() {
    let source_a = SourceSessionKey::new(8, SourceId::from("source-a"));
    let source_b = SourceSessionKey::new(8, SourceId::from("source-b"));
    let mut pending = PendingAsrRequests::default();
    for (id, source, kind) in [
        (51, source_a.clone(), AsrTaskKind::InterimDisplay),
        (52, source_a.clone(), AsrTaskKind::CompletionCheck),
        (53, source_a.clone(), AsrTaskKind::Rerecognition),
        (54, source_b, AsrTaskKind::InterimDisplay),
    ] {
        let mut request = test_asr_request(id);
        request.target.set_source_session(source);
        request.kind = kind;
        pending.push(Box::new(request), None);
    }
    pending.cancel_interim(Some(&source_a));
    let mut received = Vec::new();
    while let Some(pending) = pending.pop() {
        received.push((pending.request.request_id.0, pending.cancelled));
    }
    assert_eq!(
        received,
        vec![(51, true), (52, false), (53, false), (54, false)]
    );
}

#[cfg(not(target_os = "macos"))]
fn tauri_test_handle() -> tauri::AppHandle {
    let builder = tauri::Builder::default();
    #[cfg(any(windows, target_os = "linux"))]
    let builder = builder.any_thread();
    let app = builder
        .build(tauri::test::mock_context(tauri::test::noop_assets()))
        .expect("test app should build");
    app.handle().clone()
}
