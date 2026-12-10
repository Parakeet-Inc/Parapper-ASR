use super::driver_steps::{push_silence_chunks, replay_vad_frames_for_runtime};
use crate::core_regression_tests::*;

#[test]
fn english_punctuation_after_rerecognition_finalizes_as_strong_end_without_namo() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(true);
    let asr_handle = builder.use_manual_asr();
    let decision_texts = builder.use_scripted_decisions(vec![TurnDecision {
        is_end_of_turn: false,
        confidence: 0.99,
    }]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );
    let completion = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("closed English segment should dispatch completion ASR");
    assert_eq!(completion.kind, AsrTaskKind::CompletionCheck);

    asr_handle.complete_request_with_text(&completion, "we should keep going");
    runtime.step();

    let rerecognition = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("Namo completion should dispatch full-turn rerecognition");
    assert_eq!(rerecognition.kind, AsrTaskKind::Rerecognition);
    asr_handle.push_completed_result(AsrResult {
        request_id: rerecognition.request_id,
        kind: rerecognition.kind,
        target: rerecognition.target.clone(),
        route: rerecognition.route,
        status: AsrResultStatus::Ok(english_sentence_end_transcript("We should keep going.")),
        completed_at_frame: VadFrameIndex(0),
        elapsed_millis: 0,
    });
    runtime.step();

    assert_eq!(
        *decision_texts
            .lock()
            .expect("turn decision texts should be readable"),
        Vec::<String>::new(),
        "English sentence punctuation should finalize as StrongEnd without asking Namo"
    );
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![OutputSnapshot {
            text: "We should keep going.".to_string(),
            is_final: true,
            turn_id: 1,
            segment_id: 1,
        }],
        "Namo must finalize English sentence punctuation as grammar StrongEnd"
    );
    assert!(runtime.turn_store.open_turn_id.is_none());
}

fn english_sentence_end_transcript(text: &str) -> AsrTranscript {
    let tokens = text.chars().map(|ch| ch.to_string()).collect::<Vec<_>>();
    let timestamps = (0..tokens.len())
        .map(|index| {
            f32::from(u16::try_from(index).expect("test transcript should have few tokens")) / 100.0
        })
        .collect::<Vec<_>>();
    let durations = vec![0.01; tokens.len()];
    AsrTranscript::from_parts(
        text.to_string(),
        tokens,
        Some(&timestamps),
        Some(&durations),
    )
}

#[test]
fn turn_runtime_internal_strong_boundary_keeps_turn_open_until_terminal_candidate() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .scripted_asr_transcripts(vec![
            AsrTranscript::from_text("はい次です"),
            japanese_punctuation_transcript(),
        ]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );
    runtime.step();
    let rerecognition = runtime
        .take_last_dispatched()
        .expect("completion result should dispatch full-turn rerecognition");
    assert_eq!(rerecognition.kind, AsrTaskKind::Rerecognition);

    runtime.step();

    assert_eq!(*outputs.lock().expect("outputs should be readable"), vec![]);
    assert_eq!(
        runtime.turn_store.open_turn_id,
        Some(1),
        "internal grammar boundary must keep the full turn open"
    );
    assert!(
        runtime.turn_store.turns.contains_key(&1),
        "turn should remain open"
    );
}

#[test]
fn turn_runtime_namo_complete_without_boundary_emits_final() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .scripted_asr_texts(vec!["東京駅", "東京駅", "続き", "続き再認識", "さらに続き"]);
    let decision_texts = builder.use_scripted_decisions(vec![TurnDecision {
        is_end_of_turn: true,
        confidence: 0.99,
    }]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );
    runtime.step();
    runtime.step();

    assert_eq!(
        *decision_texts
            .lock()
            .expect("turn decision texts should be readable"),
        vec!["東京駅".to_string()]
    );
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![OutputSnapshot {
            text: "東京駅。".to_string(),
            is_final: true,
            turn_id: 1,
            segment_id: 1,
        }]
    );
}

#[test]
fn namo_decision_confidence_threshold_controls_finalization() {
    struct Case {
        name: &'static str,
        decision: TurnDecision,
        expected_output: Option<(&'static str, bool)>,
        expected_open_turn_id: Option<u64>,
    }

    let cases = vec![
        Case {
            name: "end decision at threshold finalizes",
            decision: TurnDecision {
                is_end_of_turn: true,
                confidence: 0.8,
            },
            expected_output: Some(("東京駅。", true)),
            expected_open_turn_id: None,
        },
        Case {
            name: "continue decision above threshold stays open",
            decision: TurnDecision {
                is_end_of_turn: false,
                confidence: 0.99,
            },
            expected_output: None,
            expected_open_turn_id: Some(1),
        },
        Case {
            name: "end decision below threshold stays open",
            decision: TurnDecision {
                is_end_of_turn: true,
                confidence: 0.79,
            },
            expected_output: None,
            expected_open_turn_id: Some(1),
        },
    ];

    for Case {
        name,
        decision,
        expected_output,
        expected_open_turn_id,
    } in cases
    {
        let mut builder = RecognitionSessionTestBuilder::new()
            .turn_detector(TurnDetector::Namo)
            .vad_interval_ms(32)
            .turn_check_silence_ms(32)
            .segment_start_speech_ms(1)
            .interim_display(false)
            .namo_turn_confidence_threshold(0.8)
            .scripted_asr_texts(vec!["東京駅", "東京駅"]);
        let _ = builder.use_scripted_decisions(vec![decision]);
        let outputs = builder.use_recording_phrase_sink();
        let (mut runtime, config) = builder.build();

        replay_vad_frames_for_runtime(
            &mut runtime,
            &config,
            vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
        );
        runtime.step();
        runtime.step();

        let outputs = outputs.lock().expect("outputs should be readable");
        match expected_output {
            Some((expected_text, expected_is_final)) => {
                assert_eq!(outputs.len(), 1, "{name}");
                assert_eq!(outputs[0].text, expected_text, "{name}");
                assert_eq!(outputs[0].is_final, expected_is_final, "{name}");
            }
            None => assert!(outputs.is_empty(), "{name}: got outputs {outputs:?}"),
        }
        assert_eq!(
            runtime.turn_store.open_turn_id, expected_open_turn_id,
            "{name}"
        );
    }
}

#[test]
fn namo_continue_interim_display_flag_controls_partial_output_while_turn_stays_open() {
    struct Case {
        name: &'static str,
        interim_display: bool,
        expected_output: Option<(&'static str, bool)>,
    }

    let cases = vec![
        Case {
            name: "interim display disabled",
            interim_display: false,
            expected_output: None,
        },
        Case {
            name: "interim display enabled",
            interim_display: true,
            expected_output: Some(("東京駅...", false)),
        },
    ];

    for Case {
        name,
        interim_display,
        expected_output,
    } in cases
    {
        let mut builder = RecognitionSessionTestBuilder::new()
            .turn_detector(TurnDetector::Namo)
            .vad_interval_ms(32)
            .turn_check_silence_ms(32)
            .segment_start_speech_ms(1)
            .interim_display(interim_display)
            .interim_result_silence_ms(32)
            .scripted_asr_texts(vec!["東京駅", "東京駅"]);
        let _ = builder.use_scripted_decisions(vec![TurnDecision {
            is_end_of_turn: false,
            confidence: 0.01,
        }]);
        let outputs = builder.use_recording_phrase_sink();
        let (mut runtime, config) = builder.build();

        replay_vad_frames_for_runtime(
            &mut runtime,
            &config,
            vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
        );
        runtime.step();
        runtime.step();

        let outputs = outputs.lock().expect("outputs should be readable");
        match expected_output {
            Some((expected_text, expected_is_final)) => {
                assert_eq!(outputs.len(), 1, "{name}");
                assert_eq!(outputs[0].text, expected_text, "{name}");
                assert_eq!(outputs[0].is_final, expected_is_final, "{name}");
            }
            None => assert!(outputs.is_empty(), "{name}: got outputs {outputs:?}"),
        }
        assert_eq!(runtime.turn_store.open_turn_id, Some(1), "{name}");
    }
}

#[test]
fn namo_turn_decision_error_keeps_turn_open_without_final_output() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .scripted_asr_texts(vec!["東京駅", "東京駅"]);
    let decision_texts = builder.use_scripted_decisions(Vec::new());
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );
    runtime.step();
    runtime.step();

    assert_eq!(
        *decision_texts
            .lock()
            .expect("turn decision texts should be readable"),
        vec!["東京駅".to_string()],
        "the decision runner should receive the draft text before its error is handled"
    );
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        Vec::<OutputSnapshot>::new(),
        "a Namo decision error must continue the turn instead of finalizing with stale confidence"
    );
    assert_eq!(runtime.turn_store.open_turn_id, Some(1));
}

#[test]
fn turn_runtime_timeout_after_namo_continue_rerecognizes_then_finalizes() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .scripted_asr_texts(vec!["東京駅", "東京駅", "東京駅再認識"]);
    let _ = builder.use_scripted_decisions(vec![TurnDecision {
        is_end_of_turn: false,
        confidence: 0.01,
    }]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );
    runtime.step();
    runtime.step();
    let timeout_chunks =
        usize::try_from(runtime.timeout_ticks()).expect("timeout ticks should fit usize");
    push_silence_chunks(&mut runtime, &config, 16_000, timeout_chunks);
    let timeout_rerecognition = runtime
        .take_last_dispatched()
        .expect("timeout should dispatch rerecognition before final");
    assert_eq!(timeout_rerecognition.kind, AsrTaskKind::Rerecognition);
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![OutputSnapshot {
            text: "東京駅再認識。".to_string(),
            is_final: true,
            turn_id: 1,
            segment_id: 1,
        }]
    );
    assert!(runtime.turn_store.open_turn_id.is_none());
}

#[test]
fn turn_runtime_activity_after_namo_continue_delays_timeout() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false);
    let asr_handle = builder.use_manual_asr();
    let _ = builder.use_scripted_decisions(vec![TurnDecision {
        is_end_of_turn: false,
        confidence: 0.01,
    }]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );
    let completion = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("first segment should dispatch completion ASR");
    assert_eq!(completion.kind, AsrTaskKind::CompletionCheck);
    asr_handle.complete_request_with_text(&completion, "東京駅");
    runtime.step();
    let rerecognition = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion result should dispatch rerecognition");
    assert_eq!(rerecognition.kind, AsrTaskKind::Rerecognition);
    asr_handle.complete_request_with_text(&rerecognition, "東京駅");
    runtime.step();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![2.0], vad(true)),
            (vec![2.0], vad(true)),
            (vec![0.0], vad(false)),
        ],
    );

    let next_completion = runtime
        .take_last_dispatched()
        .expect("following active speech should close as the next segment before timeout");
    assert_eq!(next_completion.kind, AsrTaskKind::CompletionCheck);
    assert_eq!(
        next_completion.target.allocated_turn_id(),
        Some(TurnId(1)),
        "the segment after Namo Continue must stay attached to the open turn"
    );
    assert_eq!(runtime.turn_store.open_turn_id, Some(1));
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        Vec::<OutputSnapshot>::new()
    );
}

#[test]
fn simple_turn_check_rerecognition_flag_controls_existing_interim_finalization() {
    for (case_name, rerecognize_full_on_complete) in [
        ("rerecognition disabled", false),
        ("rerecognition enabled", true),
    ] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .turn_detector(TurnDetector::Simple)
            .vad_interval_ms(32)
            .turn_check_silence_ms(64)
            .segment_start_speech_ms(1)
            .interim_display(true)
            .interim_result_silence_ms(32)
            .rerecognize_full_on_complete(rerecognize_full_on_complete)
            .scripted_asr_texts(vec!["途中", "確定"]);
        let outputs = builder.use_recording_sink();
        let (mut runtime, config) = builder.build();

        replay_vad_frames_for_runtime(
            &mut runtime,
            &config,
            vec![
                (vec![1.0], vad(true)),
                (vec![0.0], vad(false)),
                (vec![0.0], vad(false)),
            ],
        );

        assert_eq!(
            *outputs.lock().expect("outputs should be readable"),
            Vec::<OutputSnapshot>::new(),
            "{case_name}: turn check should not emit before the queued work is stepped"
        );

        runtime.step();

        let expected_after_first_step = if rerecognize_full_on_complete {
            Vec::<OutputSnapshot>::new()
        } else {
            vec![output_snapshot("途中。", true, 1, 1)]
        };
        assert_eq!(
            *outputs.lock().expect("outputs should be readable"),
            expected_after_first_step,
            "{case_name}"
        );

        runtime.step();

        let expected_after_second_step = if rerecognize_full_on_complete {
            vec![output_snapshot("確定。", true, 1, 1)]
        } else {
            vec![output_snapshot("途中。", true, 1, 1)]
        };
        assert_eq!(
            *outputs.lock().expect("outputs should be readable"),
            expected_after_second_step,
            "{case_name}"
        );
    }
}
