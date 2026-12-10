use crate::core_regression_tests::*;

#[test]
fn turn_runtime_mismatched_asr_result_keeps_in_flight_request_for_later_match() {
    let mut builder = RecognitionSessionTestBuilder::new();
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    let request = interim_request_for_turn(1, 1);
    runtime_state(&mut runtime).in_flight(request.clone());
    asr_handle.push_completed_result(AsrResult {
        request_id: AsrRequestId(999),
        kind: request.kind,
        target: request.target.clone(),
        route: request.route,
        status: AsrResultStatus::Ok(AsrTranscript::from_text("古い結果")),
        completed_at_frame: VadFrameIndex(0),
        elapsed_millis: 0,
    });

    runtime.step();

    assert_eq!(
        runtime
            .requests
            .in_flight_request
            .as_ref()
            .map(|request| request.request_id),
        Some(request.request_id),
        "a mismatched result must not clear the current in-flight request"
    );
    assert!(
        outputs
            .lock()
            .expect("outputs should be readable")
            .is_empty(),
        "a mismatched result must not emit output"
    );

    asr_handle.complete_request_with_text(&request, "正しい結果");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("正しい結果...", false, 1, 1)]
    );
    assert!(runtime.requests.in_flight_request.is_none());
}

#[test]
fn turn_runtime_failed_completion_check_finalizes_empty_existing_draft() {
    let mut builder = RecognitionSessionTestBuilder::new().turn_detector(TurnDetector::Simple);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    let mut turn = Turn::new("turn-1-1-0".to_string(), 0);
    {
        let draft = turn.draft_mut();
        draft.append_recognized_segment(
            1,
            None,
            &[1.0],
            &[vad(true)],
            RecognitionRoute::from_language(AsrLanguage::Japanese),
            "途中表示".to_string(),
            0,
        );
    }
    runtime_state(&mut runtime).turn(1, turn);
    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::EndSilenceReached,
        0..1,
    );
    runtime.step();
    let request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion request should be in flight");
    assert_eq!(request.kind, AsrTaskKind::CompletionCheck);
    asr_handle.fail_request(&request);

    runtime.step();

    assert!(runtime.requests.in_flight_request.is_none());
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("", true, 1, 1)]
    );
}

#[test]
fn turn_runtime_failed_namo_completion_without_existing_draft_does_not_open_ghost_turn() {
    let mut builder = RecognitionSessionTestBuilder::new().turn_detector(TurnDetector::Namo);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::EndSilenceReached,
        0..100,
    );
    runtime.step();
    let request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion request should be in flight");
    assert_eq!(request.kind, AsrTaskKind::CompletionCheck);
    asr_handle.fail_request(&request);

    runtime.step();

    assert!(runtime.requests.in_flight_request.is_none());
    assert!(
        runtime.turn_store.open_turn_id.is_none(),
        "a failed first completion with no draft text must not create a ghost open turn"
    );
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        Vec::<OutputSnapshot>::new()
    );
}

#[test]
fn turn_runtime_failed_interim_display_does_not_block_later_completion_final() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .interim_display(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::InterimResultSilenceReached,
        0..100,
    );
    runtime.step();
    let interim_request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("interim request should be in flight");
    assert_eq!(interim_request.kind, AsrTaskKind::InterimDisplay);
    asr_handle.fail_request(&interim_request);
    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::EndSilenceReached,
        0..100,
    );

    runtime.step();
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        Vec::<OutputSnapshot>::new(),
        "failed interim must not emit a placeholder or create a broken open turn"
    );
    runtime.step();
    let completion_request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion should still dispatch after interim failure");
    assert_eq!(completion_request.kind, AsrTaskKind::CompletionCheck);
    asr_handle.complete_request_with_text(&completion_request, "確定表示");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("確定表示。", true, 1, 1)]
    );
}

#[test]
fn turn_runtime_empty_interim_transcript_clears_in_flight_without_opening_turn() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .interim_display(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::InterimResultSilenceReached,
        0..100,
    );
    runtime.step();
    let request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("interim ASR should be in flight");
    asr_handle.push_completed_result(AsrResult {
        request_id: request.request_id,
        kind: request.kind,
        target: request.target,
        route: request.route,
        status: AsrResultStatus::Ok(AsrTranscript::from_text("   ")),
        completed_at_frame: VadFrameIndex(0),
        elapsed_millis: 0,
    });

    runtime.step();

    assert!(
        runtime.requests.in_flight_request.is_none(),
        "empty ASR transcript must clear the in-flight request"
    );
    assert!(
        runtime.turn_store.open_turn_id.is_none(),
        "empty interim text must not create a ghost open turn"
    );
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        Vec::<OutputSnapshot>::new()
    );
}

#[test]
fn turn_runtime_completion_after_end_silence_emits_final_output() {
    let mut builder = RecognitionSessionTestBuilder::new().turn_detector(TurnDetector::Simple);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _config) = builder.build();
    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::EndSilenceReached,
        0..100,
    );
    runtime.step();
    let request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion request should be in flight");
    asr_handle.complete_request_with_text(&request, "確定");

    runtime.step();

    let outputs = outputs.lock().expect("outputs should be readable");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].text, "確定。");
}

#[test]
fn turn_runtime_failed_timeout_rerecognition_clears_purpose_and_finalizes_empty_without_retry() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    let turn = recognized_turn_with_vad(1, "未確定", &[1.0, 2.0], &[vad(true), vad(false)]);
    let timeout_ticks = runtime.timeout_ticks();
    runtime_state(&mut runtime)
        .turn(1, turn)
        .open_turn_since(1, 0)
        .next_runtime_tick(timeout_ticks);

    runtime.step();
    let request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("timeout rerecognition request should be in flight");
    assert_eq!(request.kind, AsrTaskKind::Rerecognition);
    asr_handle.fail_request(&request);

    runtime.step();

    assert!(runtime.requests.in_flight_request.is_none());
    assert!(
        runtime.requests.pending_rerecognition_purpose.is_none(),
        "failed rerecognition must not leave a purpose for a later unrelated result"
    );
    assert_eq!(
        asr_handle.submitted_requests().len(),
        1,
        "a failed ASR result must not trigger another timeout rerecognition in the same step"
    );
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("", true, 1, 1)],
        "timeout rerecognition failure must finalize empty instead of confirming interim text"
    );
    assert!(runtime.turn_store.open_turn_id.is_none());
}

#[test]
fn turn_runtime_failed_simple_turn_check_rerecognition_finalizes_empty_existing_draft() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .rerecognize_full_on_complete(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    let mut turn = Turn::new("turn-1-1-0".to_string(), 0);
    {
        let draft = turn.draft_mut();
        draft.append_recognized_segment(
            1,
            None,
            &[1.0],
            &[vad(true)],
            RecognitionRoute::from_language(AsrLanguage::Japanese),
            "簡易確定".to_string(),
            0,
        );
    }
    runtime_state(&mut runtime)
        .turn(1, turn)
        .open_turn(1)
        .pending_turn_check(1);
    runtime.step();
    let request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("simple turn-check rerecognition should be in flight");
    asr_handle.fail_request(&request);

    runtime.step();

    assert!(runtime.requests.pending_rerecognition_purpose.is_none());
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("", true, 1, 1)]
    );
}

#[test]
fn turn_runtime_failed_grammar_rerecognition_finalizes_empty_without_turn_decision() {
    let mut builder = RecognitionSessionTestBuilder::new().turn_detector(TurnDetector::Namo);
    let asr_handle = builder.use_manual_asr();
    let decision_texts = builder.use_scripted_decisions(vec![TurnDecision {
        is_end_of_turn: true,
        confidence: 0.99,
    }]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::EndSilenceReached,
        0..1,
    );
    runtime.step();
    let completion = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion request should be in flight");
    assert_eq!(completion.kind, AsrTaskKind::CompletionCheck);
    asr_handle.complete_request_with_text(&completion, "文法判定");
    runtime.step();
    let request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("grammar rerecognition should be in flight");
    asr_handle.fail_request(&request);

    runtime.step();

    assert!(runtime.requests.pending_rerecognition_purpose.is_none());
    assert_eq!(
        *decision_texts
            .lock()
            .expect("turn decision texts should be readable"),
        Vec::<String>::new()
    );
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("", true, 1, 1)]
    );
}
