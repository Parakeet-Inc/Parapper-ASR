use super::driver_steps::{
    finish_submitted_interim_before_completion, replay_vad_frames_for_runtime,
};
use crate::core_regression_tests::*;

#[test]
fn turn_runtime_completion_request_preserves_production_sized_vad_frame_range() {
    const SILERO_CHUNK_SAMPLES: usize = 512;
    let (mut runtime, config) = RecognitionSessionTestBuilder::new()
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            fixed_vad_frame(1.0, SILERO_CHUNK_SAMPLES, true),
            fixed_vad_frame(0.0, SILERO_CHUNK_SAMPLES, false),
        ],
    );

    let dispatched = runtime
        .take_last_dispatched()
        .expect("a production-sized speech/silence pair should dispatch completion ASR");
    assert_eq!(dispatched.kind, AsrTaskKind::CompletionCheck);
    assert_eq!(dispatched.target.range.start_sample, GlobalSampleIndex(0));
    assert_eq!(
        dispatched.target.range.end_sample,
        GlobalSampleIndex((SILERO_CHUNK_SAMPLES * 2) as u64)
    );
    let request = runtime
        .requests
        .in_flight_request
        .as_ref()
        .expect("completion request should remain in flight");
    assert_eq!(request.audio.len(), SILERO_CHUNK_SAMPLES * 2);
    assert_eq!(request.vad_results.len(), 2);
}

#[test]
fn turn_runtime_enqueues_completion_asr_from_closed_segment() {
    let (mut runtime, config) = RecognitionSessionTestBuilder::new()
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![2.0], vad(true)),
        ],
    );

    let dispatched = runtime
        .take_last_dispatched()
        .expect("closed segment must enqueue and dispatch one ASR request");
    assert_eq!(dispatched.request_id, AsrRequestId(1));
    assert_eq!(dispatched.kind, AsrTaskKind::CompletionCheck);
    assert_eq!(dispatched.target.allocated_turn_id(), None);
    assert_eq!(dispatched.target.turn_revision, TurnRevision(0));
    assert_eq!(dispatched.target.range.start_sample, GlobalSampleIndex(0));
    assert_eq!(dispatched.target.range.end_sample, GlobalSampleIndex(2));
    assert_eq!(dispatched.target.first_segment_id, Some(SegmentId(1)));
    assert_eq!(dispatched.target.last_segment_id, Some(SegmentId(1)));
}

#[test]
fn turn_runtime_enqueues_interim_asr_without_finishing_turn() {
    let (mut runtime, config) = RecognitionSessionTestBuilder::new()
        .vad_interval_ms(32)
        .turn_check_silence_ms(320)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![2.0], vad(true)),
        ],
    );

    let dispatched = runtime
        .take_last_dispatched()
        .expect("interim silence must enqueue and dispatch one interim ASR request");
    assert_eq!(dispatched.request_id, AsrRequestId(1));
    assert_eq!(dispatched.kind, AsrTaskKind::InterimDisplay);
    assert_eq!(dispatched.target.allocated_turn_id(), None);
    assert_eq!(dispatched.target.first_segment_id, Some(SegmentId(1)));
    assert_eq!(dispatched.target.last_segment_id, Some(SegmentId(1)));
}

#[test]
fn completion_wait_preserves_occurrence_order_through_final_rerecognition() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
        .vad_interval_ms(32)
        .turn_check_silence_ms(64)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .rerecognize_full_on_complete(true);
    let asr = builder.use_manual_asr();
    let (mut runtime, config) = builder.build();
    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::repeat_n((vec![1.0; 512], vad(true)), 5)
            .chain(std::iter::repeat_n((vec![0.0; 512], vad(false)), 2)),
    );
    let occurred_at = runtime
        .pending
        .asr_segments
        .iter()
        .find(|segment| segment.kind() == AsrTaskKind::CompletionCheck)
        .expect("completion waits behind accepted interim")
        .queued_at;
    finish_submitted_interim_before_completion(&mut runtime, &asr);
    let completion = runtime.requests.in_flight_request.as_ref().unwrap();
    assert_eq!(completion.kind, AsrTaskKind::CompletionCheck);
    assert_eq!(completion.queued_at, occurred_at);
    asr.complete_next_with_text("completed speech");
    runtime.step();
    let final_request = runtime.requests.in_flight_request.as_ref().unwrap();
    assert_eq!(final_request.kind, AsrTaskKind::Rerecognition);
    assert_eq!(final_request.queued_at, occurred_at);
}

#[test]
fn busy_asr_batches_source_local_streaming_deltas_without_losing_audio() {
    for marker in [1.0, 2.0] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .asr_model(AsrModel::ReazonSpeechK2V2)
            .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
            .vad_interval_ms(32)
            .segment_start_speech_ms(1)
            .interim_display(true);
        let asr = builder.use_manual_asr();
        let (mut runtime, config) = builder.build();
        replay_vad_frames_for_runtime(
            &mut runtime,
            &config,
            std::iter::repeat_n((vec![marker; 512], vad(true)), 15),
        );
        let first = asr.submitted_requests()[0].clone();
        assert_eq!(first.audio, vec![marker; 1280]);
        asr.complete_request_with_text(&first, "interim");
        runtime.step();
        runtime.step();
        let remaining = asr.submitted_requests();
        assert_eq!(remaining.len(), 2);
        assert_eq!(remaining[1].audio, vec![marker; 6400]);
        assert_eq!(remaining[1].source_audio, vec![marker; 7680]);
        assert!(runtime.pending.asr_segments.is_empty());
    }
}

#[test]
fn turn_runtime_nemotron_dispatches_at_80ms_and_preserves_unsubmitted_tail_in_completion() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
        .vad_interval_ms(32)
        .turn_check_silence_ms(320)
        .segment_start_speech_ms(1)
        .interim_display(true);
    let asr = builder.use_manual_asr();
    let (mut runtime, config) = builder.build();
    let mut expected = Vec::new();
    for frame in 1..=7_u16 {
        let audio = vec![f32::from(frame); 512];
        expected.extend_from_slice(&audio);
        replay_vad_frames_for_runtime(&mut runtime, &config, [(audio, vad(true))]);
        assert_eq!(asr.submitted_requests().len(), usize::from(frame >= 3));
    }
    let request = asr.submitted_requests()[0].clone();
    assert_eq!(request.kind, AsrTaskKind::InterimDisplay);
    assert_eq!(request.audio, expected[..1280]);
    assert_eq!(request.source_audio, expected[..1280]);
    asr.complete_request_with_text(&request, "途中");
    runtime.step();
    runtime.flush_input();
    for _ in 0..4 {
        runtime.step();
    }
    let requests = asr.submitted_requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].kind, AsrTaskKind::CompletionCheck);
    assert_eq!(&requests[1].source_audio[..expected.len()], expected);
}

#[test]
fn turn_runtime_streaming_interim_ignores_silence_snapshot_request() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
        .vad_interval_ms(16)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(16)
        .turn_check_silence_ms(320);
    let asr_handle = builder.use_manual_asr();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::once((vec![1.0; 256], vad(true)))
            .chain(std::iter::once((vec![0.0; 256], vad(false))))
            .chain(std::iter::repeat_n((vec![2.0; 256], vad(true)), 8)),
    );

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(
        submitted[0].close_reason,
        Some(SegmentCloseReason::InterimChunkReached)
    );
    assert_eq!(
        submitted[0].audio,
        [vec![1.0; 256], vec![0.0; 256], vec![2.0; 768]].concat()
    );
}

#[test]
fn turn_runtime_streaming_interim_silence_threshold_does_not_split_completion_request() {
    const FRAME_SAMPLES: usize = 256;
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
        .vad_interval_ms(16)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(16)
        .turn_check_silence_ms(64);
    let asr_handle = builder.use_manual_asr();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::repeat_n((vec![1.0; FRAME_SAMPLES], vad(true)), 10),
    );
    let streaming_request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("first streaming interim request should be in flight");
    assert_eq!(streaming_request.kind, AsrTaskKind::InterimDisplay);
    assert_eq!(
        streaming_request.close_reason,
        Some(SegmentCloseReason::InterimChunkReached)
    );
    asr_handle.complete_request_with_text(&streaming_request, "途中");
    runtime.step();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::once((vec![0.0; FRAME_SAMPLES], vad(false)))
            .chain(std::iter::once((vec![2.0; FRAME_SAMPLES], vad(true))))
            .chain((0..4).map(|_| (vec![0.0; FRAME_SAMPLES], vad(false)))),
    );

    while runtime
        .requests
        .in_flight_request
        .as_ref()
        .is_some_and(|request| request.kind == AsrTaskKind::InterimDisplay)
    {
        let request = runtime.requests.in_flight_request.clone().unwrap();
        asr_handle.complete_request_with_text(&request, "途中");
        runtime.step();
    }
    runtime.step();

    let completion = runtime
        .requests
        .in_flight_request
        .as_ref()
        .expect("turn-check silence should dispatch completion ASR");
    assert_eq!(completion.kind, AsrTaskKind::CompletionCheck);
    assert_eq!(
        completion.target.first_segment_id,
        Some(SegmentId(1)),
        "streaming interim must not let interim_result_silence_ms split the logical completion segment"
    );
    assert_eq!(
        completion.target.last_segment_id,
        Some(SegmentId(1)),
        "completion should still target the original segment instead of a silence-threshold child segment"
    );
    assert_eq!(
        completion.source_audio.len(),
        FRAME_SAMPLES * 16,
        "completion source audio should cover the whole utterance regardless of interim_result_silence_ms"
    );
}

#[test]
fn turn_runtime_streaming_interim_continues_across_interim_silence_without_duplicate_prespeech() {
    const FRAME_SAMPLES: usize = 256;
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
        .vad_interval_ms(16)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(16)
        .turn_check_silence_ms(320);
    let asr_handle = builder.use_manual_asr();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::repeat_n((vec![1.0; FRAME_SAMPLES], vad(true)), 5),
    );
    let first_request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("first raw streaming interim delta should be in flight");
    asr_handle.complete_request_with_text(&first_request, "最初");
    runtime.step();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::once((vec![0.0; FRAME_SAMPLES], vad(false))).chain(std::iter::repeat_n(
            (vec![2.0; FRAME_SAMPLES], vad(true)),
            9,
        )),
    );

    let combined_delta_request = runtime.requests.in_flight_request.clone().expect(
        "the continued speech delta should be dispatched after the first interim completes",
    );
    asr_handle.complete_request_with_text(&combined_delta_request, "最初");
    runtime.step();

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 2);
    let second_request = &submitted[1];
    assert_eq!(second_request.kind, AsrTaskKind::InterimDisplay);
    assert_eq!(
        second_request.close_reason,
        Some(SegmentCloseReason::InterimChunkReached)
    );
    assert_eq!(
        second_request.target.first_segment_id,
        Some(SegmentId(1)),
        "streaming interim should keep updating the logical utterance segment across interim-threshold silence"
    );
    assert_eq!(
        second_request.target.last_segment_id,
        Some(SegmentId(1)),
        "streaming interim output should replace the same draft segment instead of appending duplicate cumulative audio"
    );
    assert_eq!(
        second_request.audio,
        [vec![0.0; FRAME_SAMPLES], vec![2.0; FRAME_SAMPLES * 4]].concat(),
        "the source-side delta preserves real silence but does not synthesize pre-roll"
    );
    assert_eq!(
        second_request.source_audio,
        [
            vec![1.0; FRAME_SAMPLES * 5],
            vec![0.0; FRAME_SAMPLES],
            vec![2.0; FRAME_SAMPLES * 4]
        ]
        .concat()
    );
    assert!(
        second_request.source_audio[..FRAME_SAMPLES]
            .iter()
            .all(|sample| sample.to_bits() == 1.0_f32.to_bits())
    );
    assert!(
        second_request.source_audio[FRAME_SAMPLES * 5..FRAME_SAMPLES * 6]
            .iter()
            .all(|sample| sample.to_bits() == 0.0_f32.to_bits())
    );
}

#[test]
fn turn_runtime_end_silence_discards_queued_nemotron_streaming_interim_chunks() {
    const FRAME_SAMPLES: usize = 256;
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
        .vad_interval_ms(16)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .turn_check_silence_ms(32);
    let asr_handle = builder.use_manual_asr();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        (0..20).map(|_| (vec![1.0; FRAME_SAMPLES], vad(true))),
    );

    assert!(
        runtime.requests.in_flight_request.is_some(),
        "the first Nemotron interim chunk should already be in flight"
    );
    assert!(
        runtime
            .pending
            .asr_segments
            .iter()
            .any(|segment| { segment.reason == SegmentCloseReason::InterimChunkReached }),
        "the second Nemotron interim chunk should be queued before the utterance closes"
    );

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        (0..2).map(|_| (vec![0.0; FRAME_SAMPLES], vad(false))),
    );

    assert!(
        runtime
            .pending
            .asr_segments
            .iter()
            .all(|segment| { segment.reason != SegmentCloseReason::InterimChunkReached }),
        "queued Nemotron interim audio that was not submitted yet must be discarded when the utterance closes"
    );
    assert!(
        runtime
            .pending
            .asr_segments
            .iter()
            .any(|segment| { segment.reason == SegmentCloseReason::EndSilenceReached }),
        "the final completion candidate must remain queued after discarding interim-only audio"
    );
    assert_eq!(
        asr_handle.streaming_reset_count(),
        1,
        "closing the utterance must reset the Nemotron streaming cache before the next interim session"
    );
}

#[test]
fn turn_runtime_non_streaming_interim_keeps_silence_snapshot_request() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
        .vad_interval_ms(16)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(16)
        .turn_check_silence_ms(320);
    let asr_handle = builder.use_manual_asr();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0; 256], vad(true)),
            (vec![0.0; 256], vad(false)),
            (vec![2.0; 256], vad(true)),
        ],
    );

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::InterimDisplay);
    assert_eq!(
        submitted[0].close_reason,
        Some(SegmentCloseReason::InterimResultSilenceReached)
    );
    assert_eq!(
        submitted[0].route,
        RecognitionRoute::from_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
    );
}

#[test]
fn turn_runtime_nemotron_interim_updates_same_segment_without_duplicating_turn_audio() {
    const FRAME_SAMPLES: usize = 256;
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
        .vad_interval_ms(16)
        .turn_check_silence_ms(320)
        .segment_start_speech_ms(1)
        .interim_display(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::repeat_n((vec![1.0; FRAME_SAMPLES], vad(true)), 5),
    );
    let first_request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("the first raw Nemotron interim delta should be in flight");
    asr_handle.complete_request_with_text(&first_request, "あ");
    runtime.step();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        std::iter::repeat_n((vec![2.0; FRAME_SAMPLES], vad(true)), 5),
    );
    runtime.step();
    let second_request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("the next raw delta should dispatch another interim request");
    assert_eq!(second_request.target.first_segment_id, Some(SegmentId(1)));
    assert_eq!(second_request.target.last_segment_id, Some(SegmentId(1)));
    assert_eq!(
        second_request.audio.len(),
        FRAME_SAMPLES * 5,
        "Nemotron streaming input must send only the next source delta to the ASR worker"
    );
    assert_eq!(
        second_request.source_audio.len(),
        FRAME_SAMPLES * 10,
        "Turn replacement must still keep the cumulative source audio for UI output"
    );
    asr_handle.complete_request_with_text(&second_request, "あいう");
    runtime.step();

    let outputs = outputs.lock().expect("phrase outputs should be readable");
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].text, "あ...");
    assert_eq!(outputs[0].phrase.len(), FRAME_SAMPLES * 5);
    assert_eq!(outputs[1].text, "あいう...");
    assert_eq!(
        outputs[1].phrase.len(),
        FRAME_SAMPLES * 10,
        "same-segment interim updates must replace the previous source audio instead of appending duplicate audio"
    );
}
