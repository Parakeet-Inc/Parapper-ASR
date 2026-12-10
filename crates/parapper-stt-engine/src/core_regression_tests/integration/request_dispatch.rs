use super::driver_steps::replay_vad_frames_for_runtime;
use crate::core_regression_tests::*;

#[test]
fn turn_runtime_keeps_only_one_asr_request_in_flight() {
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
            (vec![0.0], vad(false)),
        ],
    );

    let dispatched = runtime
        .take_last_dispatched()
        .expect("first closed segment must dispatch");
    assert_eq!(dispatched.request_id, AsrRequestId(1));
    assert_eq!(dispatched.target.last_segment_id, Some(SegmentId(1)));
    runtime.step();
    assert!(
        runtime.take_last_dispatched().is_none(),
        "second closed segment must stay queued while the first ASR request is in flight"
    );
}

#[test]
fn turn_runtime_applies_interim_asr_result_to_output_sink() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .vad_interval_ms(32)
        .turn_check_silence_ms(320)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .scripted_asr_texts(vec!["途中"]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![2.0], vad(true)),
        ],
    );
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![OutputSnapshot {
            text: "途中...".to_string(),
            is_final: false,
            turn_id: 1,
            segment_id: 1,
        }]
    );
}

#[test]
fn turn_runtime_interim_punctuation_does_not_run_grammar_finalization() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(320)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .scripted_asr_texts(vec!["はい。次です"]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![2.0], vad(true)),
        ],
    );
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("はい。次です...", false, 1, 1)],
        "interim display must not run Mecab/grammar finalization even if punctuation is present"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn turn_runtime_multilingual_turn_check_after_interim_uses_sli_route_for_rerecognition() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::ReazonSpeechK2V2)
        .multilingual(true)
        .enabled_asr_models(vec![
            AsrModel::ReazonSpeechK2V2,
            AsrModel::NemoParakeetTdt0_6BV2Int8,
        ])
        .turn_detector(TurnDetector::Simple)
        .vad_interval_ms(32)
        .segment_start_speech_ms(64)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .turn_check_silence_ms(64)
        .rerecognize_full_on_complete(true);
    let asr_handle = builder.use_manual_asr();
    let sli_call_audio_lens = builder.use_scripted_language_detector(vec!["en"]);
    let _outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0; 16_000], vad(true)),
            (vec![1.0; 512], vad(true)),
            (vec![0.0; 512], vad(false)),
            (vec![1.0; 512], vad(true)),
        ],
    );
    let interim_request = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("interim ASR should dispatch before turn-check silence");
    assert_eq!(interim_request.kind, AsrTaskKind::InterimDisplay);
    assert_eq!(
        interim_request.route,
        RecognitionRoute::from_model(AsrModel::ReazonSpeechK2V2),
        "interim display should keep the default route until turn-check SLI"
    );
    asr_handle.complete_request_with_text(&interim_request, "hello");
    runtime.step();

    replay_vad_frames_for_runtime(&mut runtime, &config, vec![(vec![0.0; 512], vad(false))]);

    let rerecognition = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("turn-check silence should dispatch full-turn rerecognition");
    assert_eq!(rerecognition.kind, AsrTaskKind::Rerecognition);
    assert_eq!(
        *sli_call_audio_lens
            .lock()
            .expect("SLI call lengths should be readable"),
        vec![17_024],
        "turn-check after interim must run SLI over the accumulated turn audio before rerecognition"
    );
    assert_eq!(
        rerecognition.route,
        RecognitionRoute::from_model(AsrModel::NemoParakeetTdt0_6BV2Int8),
        "full-turn rerecognition must switch to the SLI-selected English route"
    );
}

#[test]
fn turn_runtime_namo_completion_and_rerecognition_elapsed_millis_are_accumulated() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8)
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .scripted_asr_texts(vec!["東京駅", "東京駅"]);
    let asr_handle = builder.use_manual_asr();
    let _ = builder.use_scripted_decisions(vec![TurnDecision {
        is_end_of_turn: true,
        confidence: 0.99,
    }]);
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![2.0], vad(true)),
        ],
    );
    let completion = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion request should be in flight");
    assert_eq!(completion.kind, AsrTaskKind::CompletionCheck);
    asr_handle.complete_request_with_text_elapsed(&completion, "句読点つき。", 41);

    runtime.step();

    let rerecognition =
        runtime.requests.in_flight_request.clone().expect(
            "Namo completion must dispatch full-turn rerecognition even if punctuation exists",
        );
    assert_eq!(rerecognition.kind, AsrTaskKind::Rerecognition);
    assert_eq!(
        rerecognition.route.model(),
        AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8
    );
    asr_handle.complete_request_with_text_elapsed(&rerecognition, "再認識後。", 59);

    runtime.step();

    let outputs = outputs.lock().expect("outputs should be readable");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].text, "再認識後。");
    assert!(outputs[0].is_final);
    assert_eq!(
        outputs[0].elapsed_millis, 100,
        "final output should report completion ASR plus rerecognition ASR elapsed time"
    );
}

#[test]
fn turn_runtime_suppresses_late_interim_when_turn_check_already_reached() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .vad_interval_ms(32)
        .turn_check_silence_ms(96)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .rerecognize_full_on_complete(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![0.0], vad(false)),
            (vec![0.0], vad(false)),
        ],
    );

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::CompletionCheck);
    assert!(
        outputs
            .lock()
            .expect("outputs should be readable")
            .is_empty(),
        "silence that reaches turn-check must dispatch completion without first showing interim"
    );

    asr_handle.complete_next_with_text("hello");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        Vec::<OutputSnapshot>::new(),
        "completion ASR must wait for full-turn rerecognition before final output"
    );
    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::Rerecognition);

    asr_handle.complete_next_with_text("hello");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("hello。", true, 1, 1)]
    );
}

#[test]
fn turn_runtime_interim_silence_does_not_emit_final_before_final_asr_result() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .vad_interval_ms(32)
        .turn_check_silence_ms(64)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .rerecognize_full_on_complete(true);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![1.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![2.0], vad(true)),
        ],
    );

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::InterimDisplay);

    asr_handle.complete_next_with_text("五月五日はこどもの日です");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("五月五日はこどもの日です...", false, 1, 1)]
    );

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![0.0], vad(false)),
            (vec![0.0], vad(false)),
            (vec![0.0], vad(false)),
        ],
    );

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::CompletionCheck);
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("五月五日はこどもの日です...", false, 1, 1)],
        "turn-check silence must not finalize text from the interim ASR result"
    );

    asr_handle.complete_next_with_text("五月五日はこどもの日です");
    runtime.step();

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::Rerecognition);
    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("五月五日はこどもの日です...", false, 1, 1)],
        "completion-check ASR must still wait for rerecognition before final output"
    );

    asr_handle.complete_next_with_text("五月五日はこどもの日です");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![
            output_snapshot("五月五日はこどもの日です...", false, 1, 1),
            output_snapshot("五月五日はこどもの日です。", true, 1, 2),
        ]
    );
}
#[test]
fn turn_runtime_applies_completion_asr_result_to_output_sink() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .vad_interval_ms(32)
        .turn_check_silence_ms(32)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .scripted_asr_texts(vec!["完了"]);
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![OutputSnapshot {
            text: "完了。".to_string(),
            is_final: true,
            turn_id: 1,
            segment_id: 1,
        }]
    );
}

#[test]
fn simple_completion_check_rerecognition_flag_controls_final_output_source() {
    for (case_name, rerecognize_full_on_complete) in [
        ("rerecognition disabled", false),
        ("rerecognition enabled", true),
    ] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .turn_detector(TurnDetector::Simple)
            .vad_interval_ms(32)
            .turn_check_silence_ms(32)
            .segment_start_speech_ms(1)
            .interim_display(false)
            .rerecognize_full_on_complete(rerecognize_full_on_complete);
        let asr_handle = builder.use_manual_asr();
        let outputs = builder.use_recording_sink();
        let (mut runtime, config) = builder.build();

        replay_vad_frames_for_runtime(
            &mut runtime,
            &config,
            vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
        );
        let completion_request = runtime
            .requests
            .in_flight_request
            .clone()
            .unwrap_or_else(|| {
                panic!("{case_name}: closed segment should dispatch completion ASR")
            });
        assert_eq!(
            completion_request.kind,
            AsrTaskKind::CompletionCheck,
            "{case_name}"
        );

        asr_handle.complete_request_with_text(&completion_request, "初回結果");
        runtime.step();

        if rerecognize_full_on_complete {
            assert_eq!(
                *outputs.lock().expect("outputs should be readable"),
                Vec::<OutputSnapshot>::new(),
                "{case_name}: completion output must wait for full-turn rerecognition"
            );
            let rerecognition_request =
                runtime
                    .requests
                    .in_flight_request
                    .clone()
                    .unwrap_or_else(|| {
                        panic!(
                            "{case_name}: completion result should dispatch full-turn rerecognition"
                        )
                    });
            assert_eq!(
                rerecognition_request.kind,
                AsrTaskKind::Rerecognition,
                "{case_name}"
            );
            assert_eq!(
                rerecognition_request.target.allocated_turn_id(),
                Some(TurnId(1)),
                "{case_name}"
            );
            assert_eq!(
                &rerecognition_request.audio[..completion_request.source_audio.len()],
                completion_request.source_audio.as_slice(),
                "{case_name}: rerecognition should start from the continuous source audio"
            );
            assert!(
                rerecognition_request.audio[completion_request.source_audio.len()..]
                    .iter()
                    .all(|sample| *sample == 0.0),
                "{case_name}: missing ASR-only trailing silence should be synthesized"
            );

            asr_handle.complete_request_with_text(&rerecognition_request, "再認識結果");
            runtime.step();

            assert_eq!(
                *outputs.lock().expect("outputs should be readable"),
                vec![output_snapshot("再認識結果。", true, 1, 1)],
                "{case_name}"
            );
        } else {
            assert_eq!(
                *outputs.lock().expect("outputs should be readable"),
                vec![output_snapshot("初回結果。", true, 1, 1)],
                "{case_name}"
            );
            assert!(
                runtime.requests.in_flight_request.is_none(),
                "{case_name}: disabled rerecognition must not dispatch a second ASR request"
            );
            assert_eq!(asr_handle.submitted_requests().len(), 1, "{case_name}");
        }
    }
}

#[test]
fn turn_runtime_parakeet_models_dispatch_rerecognition_after_namo_completion_check() {
    for model in [
        AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8,
        AsrModel::NemoParakeetTdt0_6BV2Int8,
        AsrModel::NemoParakeetTdt0_6BV3Int8,
    ] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .asr_model(model)
            .turn_detector(TurnDetector::Namo)
            .vad_interval_ms(32)
            .turn_check_silence_ms(32)
            .segment_start_speech_ms(1)
            .interim_display(false);
        let asr_handle = builder.use_manual_asr();
        let outputs = builder.use_recording_sink();
        let (mut runtime, config) = builder.build();

        replay_vad_frames_for_runtime(
            &mut runtime,
            &config,
            vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
        );
        let completion_request = runtime
            .requests
            .in_flight_request
            .clone()
            .expect("closed segment should dispatch completion ASR");
        assert_eq!(completion_request.kind, AsrTaskKind::CompletionCheck);
        assert_eq!(completion_request.route.model(), model, "model={model:?}");

        asr_handle.complete_request_with_text(&completion_request, "first pass");
        runtime.step();

        assert_eq!(
            *outputs.lock().expect("outputs should be readable"),
            Vec::<OutputSnapshot>::new(),
            "model={model:?} must wait for rerecognition before final output"
        );
        let rerecognition_request = runtime
            .requests
            .in_flight_request
            .clone()
            .expect("Namo completion result should dispatch full-turn rerecognition");
        assert_eq!(
            rerecognition_request.kind,
            AsrTaskKind::Rerecognition,
            "model={model:?}"
        );
        assert_eq!(
            rerecognition_request.route.model(),
            model,
            "model={model:?}"
        );
        assert_eq!(
            &rerecognition_request.audio[..completion_request.source_audio.len()],
            completion_request.source_audio.as_slice(),
            "single-segment model={model:?} should rerecognize the same full-turn source audio before ASR-only padding"
        );
        assert!(
            rerecognition_request.audio[completion_request.source_audio.len()..]
                .iter()
                .all(|sample| *sample == 0.0),
            "single-segment model={model:?} should synthesize only missing trailing silence"
        );
    }
}
