use crate::core_regression_tests::*;

#[test]
fn turn_runtime_following_interim_keeps_previous_audio_visible_in_replaced_output() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .interim_display(true)
        .scripted_asr_texts(vec!["前半", "後半"]);
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _config) = builder.build();

    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::InterimResultSilenceReached,
        0..100,
    );
    runtime.step();
    runtime.step();

    runtime_state(&mut runtime).pending_segment(
        2,
        Some(1),
        SegmentCloseReason::InterimResultSilenceReached,
        100..180,
    );
    runtime.step();
    runtime.step();

    let outputs = outputs.lock().expect("outputs should be readable");
    assert_eq!(
        outputs
            .iter()
            .map(|output| (
                output.text.as_str(),
                output.is_final,
                output.turn_id,
                output.segment_id
            ))
            .collect::<Vec<_>>(),
        vec![("前半...", false, 1, 1), ("前半後半...", false, 1, 2)]
    );
    assert_eq!(
        outputs
            .iter()
            .map(|output| output.phrase.len())
            .collect::<Vec<_>>(),
        vec![100, 180],
        "a replaced interim output must still carry all previous turn audio"
    );
}

#[test]
fn turn_runtime_applies_asr_result_to_request_target_not_current_open_turn() {
    let mut builder = RecognitionSessionTestBuilder::new();
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    let request = interim_request_for_turn(1, 2);
    runtime_state(&mut runtime)
        .open_turn(1)
        .in_flight(request.clone());
    asr_handle.complete_request_with_text(&request, "target turn");

    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![OutputSnapshot {
            text: "target turn...".to_string(),
            is_final: false,
            turn_id: 2,
            segment_id: 2,
        }]
    );
    assert_eq!(
        runtime.turn_store.open_turn_id,
        Some(2),
        "open turn must follow the ASR request target after applying the result"
    );
}

#[test]
fn new_turn_target_allocates_id_only_on_first_usable_result_after_failed_result() {
    let mut builder = RecognitionSessionTestBuilder::new().turn_detector(TurnDetector::Simple);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _config) = builder.build();
    let mut failed_request = interim_request_for_turn(1, 1);
    failed_request.target.turn_target = crate::transcription::task::AsrTurnTarget::New;
    runtime_state(&mut runtime).in_flight(failed_request.clone());
    asr_handle.fail_request(&failed_request);
    runtime.step();

    assert!(runtime.turn_store.turns.is_empty());
    assert_eq!(runtime.counters.next_turn_id, 1);

    let mut usable_request = failed_request;
    usable_request.request_id = AsrRequestId(2);
    runtime_state(&mut runtime).in_flight(usable_request.clone());
    asr_handle.complete_request_with_text(&usable_request, "最初の有効結果");
    runtime.step();

    assert_eq!(runtime.counters.next_turn_id, 2);
    assert_eq!(runtime.turn_store.turns.len(), 1);
    assert_eq!(
        outputs.lock().expect("outputs should be readable")[0].turn_id,
        1
    );

    let mut repeated_request = usable_request;
    repeated_request.request_id = AsrRequestId(3);
    repeated_request.kind = AsrTaskKind::CompletionCheck;
    repeated_request.target.last_segment_id = Some(SegmentId(1));
    repeated_request.close_reason = Some(SegmentCloseReason::EndSilenceReached);
    runtime_state(&mut runtime).in_flight(repeated_request.clone());
    asr_handle.fail_request(&repeated_request);
    runtime.step();
    assert_eq!(runtime.counters.next_turn_id, 2);
    assert!(runtime.turn_store.closed_turns.contains(&1));
    let emitted = outputs.lock().expect("outputs should be readable");
    let final_output = emitted.last().unwrap();
    assert_eq!(
        (
            final_output.turn_id,
            final_output.text.as_str(),
            final_output.is_final
        ),
        (1, "", true),
        "failed completion on a resolved New correlation must finalize the existing draft with empty text"
    );
}

#[test]
fn turn_runtime_completed_asr_result_without_in_flight_request_is_consumed_without_dispatching() {
    let mut builder = RecognitionSessionTestBuilder::new();
    let asr_handle = builder.use_manual_asr();
    let (mut runtime, _config) = builder.build();
    let request = interim_request_for_turn(1, 1);
    asr_handle.complete_request_with_text(&request, "late result");

    runtime.step();

    assert!(runtime.requests.in_flight_request.is_none());
    assert!(
        runtime.requests.last_dispatched.is_none(),
        "a late ASR result without an in-flight request must not synthesize a new dispatch"
    );
}

#[test]
fn turn_runtime_interim_output_uses_asr_result_elapsed_millis() {
    let mut builder = RecognitionSessionTestBuilder::new();
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _config) = builder.build();
    let request = interim_request_for_turn(1, 1);
    runtime_state(&mut runtime).in_flight(request.clone());
    asr_handle.complete_request_with_text_elapsed(&request, "処理時間あり", 37);

    runtime.step();

    let outputs = outputs.lock().expect("outputs should be readable");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].text, "処理時間あり...");
    assert!(!outputs[0].is_final);
    assert_eq!(outputs[0].turn_id, 1);
    assert_eq!(outputs[0].segment_id, 1);
    assert_eq!(outputs[0].elapsed_millis, 37);
}

#[test]
fn turn_runtime_stale_asr_result_with_revision_mismatch_does_not_recreate_turn() {
    let mut builder = RecognitionSessionTestBuilder::new();
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _config) = builder.build();
    let request = interim_request_for_turn(1, 1);
    runtime_state(&mut runtime)
        .turn_revision(1, 1)
        .in_flight(request.clone());
    asr_handle.complete_request_with_text(&request, "古い途中表示");

    runtime.step();

    assert!(
        outputs
            .lock()
            .expect("outputs should be readable")
            .is_empty(),
        "stale ASR result from a finalized turn must not overwrite the final output"
    );
    assert!(
        !runtime.turn_store.turns.contains_key(&1),
        "stale ASR result must not recreate a finalized turn draft"
    );
}

#[test]
fn turn_runtime_interim_after_finalized_turn_does_not_recreate_or_overwrite_final_output() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .interim_display(true)
        .scripted_asr_texts(vec!["遅い途中表示"]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();
    runtime_state(&mut runtime)
        .turn(1, recognized_turn_with_audio(1, "確定済み", &[1.0]))
        .turn_audio_range(1, 0..1);

    runtime.complete_turn_without_grammar(1);
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("確定済み。", true, 1, 1)]
    );

    runtime_state(&mut runtime).pending_segment(
        1,
        None,
        SegmentCloseReason::InterimResultSilenceReached,
        1..2,
    );
    runtime.step();
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("確定済み。", true, 1, 1)],
        "a finalized turn output must be immutable even if a late interim segment appears"
    );
    assert!(
        !runtime.turn_store.turns.contains_key(&1),
        "late interim for a finalized turn must not recreate a mutable draft"
    );
}
