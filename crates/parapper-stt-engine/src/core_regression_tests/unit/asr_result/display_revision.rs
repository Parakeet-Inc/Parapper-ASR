use crate::core_regression_tests::*;

#[test]
fn turn_runtime_interim_with_unchanged_text_is_not_re_emitted_until_it_changes() {
    let mut builder = RecognitionSessionTestBuilder::new().interim_display(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();

    // Successive 160ms streaming chunks for the same segment update the latest segment in place,
    // so identical ASR text leaves the turn's combined text unchanged.
    let streaming_chunk = |request_id: u64, end_sample: u64| {
        let mut request = interim_request_for_turn(request_id, 1);
        request.close_reason = Some(SegmentCloseReason::InterimChunkReached);
        request.target = AsrTarget::new(
            TurnId(1),
            TurnRevision(0),
            AudioRange::new(GlobalSampleIndex(0), GlobalSampleIndex(end_sample)),
            Some(SegmentId(1)),
            Some(SegmentId(1)),
        );
        request.source_audio = vec![1.0; usize::try_from(end_sample).unwrap()];
        request.source_vad_results = vec![vad(true)];
        request
    };

    let first = streaming_chunk(1, 160);
    runtime_state(&mut runtime).in_flight(first.clone());
    asr_handle.complete_request_with_text(&first, "こん");
    runtime.step();

    let second = streaming_chunk(2, 320);
    runtime_state(&mut runtime).in_flight(second.clone());
    asr_handle.complete_request_with_text(&second, "こん");
    runtime.step();

    let third = streaming_chunk(3, 480);
    runtime_state(&mut runtime).in_flight(third.clone());
    asr_handle.complete_request_with_text(&third, "こんにちは");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![
            output_snapshot("こん...", false, 1, 1),
            output_snapshot("こんにちは...", false, 1, 1),
        ],
        "an interim must emit only when the turn text changed since the last emitted interim"
    );
}

#[test]
fn turn_runtime_final_is_emitted_even_when_text_equals_last_emitted_interim() {
    let mut builder = RecognitionSessionTestBuilder::new().interim_display(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, _config) = builder.build();

    let interim = interim_request_for_turn(1, 1);
    runtime_state(&mut runtime).in_flight(interim.clone());
    asr_handle.complete_request_with_text(&interim, "確定テキスト");
    runtime.step();

    runtime.complete_turn_without_grammar(1);

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![
            output_snapshot("確定テキスト...", false, 1, 1),
            output_snapshot("確定テキスト。", true, 1, 1),
        ],
        "a final must always emit even when its combined text equals the last emitted interim"
    );
}
