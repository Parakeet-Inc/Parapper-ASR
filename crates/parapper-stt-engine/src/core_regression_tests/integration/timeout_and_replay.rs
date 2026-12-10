use super::driver_steps::{
    finish_submitted_interim_before_completion, replay_vad_frames_for_runtime,
};
use crate::core_regression_tests::*;

#[test]
fn final_asr_empty_or_error_emits_empty_final_without_retry_or_late_revival_and_next_turn_can_confirm()
 {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
        .interim_asr_model(AsrModel::NemotronSpeechStreamingEn0_6BInt8)
        .turn_detector(TurnDetector::Morph)
        .rerecognize_full_on_complete(true)
        .interim_display(true)
        .vad_interval_ms(32)
        .segment_start_speech_ms(64)
        .turn_check_silence_ms(256);
    let asr = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _) = builder.build();
    let mut final_requests = Vec::new();
    for utterance in 0..3 {
        // Real segmenter events and timeout ticks; only model responses are mocked.
        for frame in 0..160 {
            runtime.push_vad_frame(&[if frame < 40 { 1.0 } else { 0.0 }; 512], vad(frame < 40));
            if let Some(request) = asr.submitted_requests().first().cloned() {
                if request.kind == AsrTaskKind::Rerecognition {
                    final_requests.push(request.clone());
                    if utterance == 1 {
                        asr.submitted.lock().unwrap().pop_front();
                        asr.fail_request(&request);
                    } else {
                        asr.complete_next_with_text(if utterance == 0 {
                            ""
                        } else {
                            "Confirmed English."
                        });
                    }
                } else {
                    asr.complete_next_with_text("Draft English");
                }
            }
            runtime.step();
        }
        if utterance < 2 {
            let late = final_requests.last().unwrap();
            asr.complete_request_with_text(late, "Late result must not revive finalized text");
            runtime.step();
        }
    }
    let outputs = outputs.lock().unwrap();
    assert_eq!(
        outputs
            .iter()
            .filter(|output| output.is_final)
            .map(|output| (
                output.turn_id,
                output.text.as_str(),
                output.is_final,
                output.update_mode
            ))
            .collect::<Vec<_>>(),
        vec![
            (1, "", true, crate::RecognizedTextUpdateMode::Replace),
            (2, "", true, crate::RecognizedTextUpdateMode::Replace),
            (
                3,
                "Confirmed English.",
                true,
                crate::RecognizedTextUpdateMode::Replace,
            ),
        ]
    );
    assert_eq!(
        final_requests
            .iter()
            .filter(|request| request
                .target
                .allocated_turn_id()
                .is_some_and(|id| id.0 <= 2))
            .count(),
        2,
        "empty final turns receive exactly one final ASR attempt each"
    );
    assert!(!runtime.has_pending_work());
}

#[test]
fn speech_after_timeout_keeps_the_frozen_final_and_preserves_next_turn_audio() {
    for final_text in ["", "First phrase."] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
            .interim_asr_model(AsrModel::NemotronSpeechStreamingEn0_6BInt8)
            .turn_detector(TurnDetector::Morph)
            .rerecognize_full_on_complete(true)
            .interim_display(true)
            .vad_interval_ms(32)
            .segment_start_speech_ms(64)
            .turn_check_silence_ms(256);
        let asr = builder.use_manual_asr();
        let outputs = builder.use_recording_phrase_sink();
        let (mut runtime, _) = builder.build();
        // Keep the first incomplete phrase open, then let silence request timeout ASR.
        for frame in 0..100 {
            runtime.push_vad_frame(&[if frame < 40 { 1.0 } else { 0.0 }; 512], vad(frame < 40));
            if let Some(request) = asr.submitted_requests().first() {
                if request.kind == AsrTaskKind::Rerecognition
                    && runtime.requests.pending_rerecognition_purpose
                        == Some(crate::turn::RerecognitionPurpose::TimeoutFinal)
                {
                    break;
                }
                asr.complete_next_with_text("First phrase");
            }
            runtime.step();
        }
        assert_eq!(asr.submitted_requests()[0].kind, AsrTaskKind::Rerecognition);
        assert_eq!(
            runtime.requests.pending_rerecognition_purpose,
            Some(crate::turn::RerecognitionPurpose::TimeoutFinal)
        );
        // A new SegmentStarted/Extended belongs to the next Turn after timeout.
        let frozen_request = asr.submitted_requests()[0].clone();
        for _ in 0..10 {
            runtime.push_vad_frame(&[2.0; 512], vad(true));
            runtime.step();
        }
        asr.complete_next_with_text(final_text);
        runtime.step();
        assert_eq!(
            outputs
                .lock()
                .unwrap()
                .iter()
                .filter(|output| output.is_final)
                .map(|output| (output.turn_id, output.text.clone()))
                .collect::<Vec<_>>(),
            vec![(1, final_text.to_string())]
        );
        assert!(runtime.turn_store.closed_turns.contains(&1));
        assert!(runtime.counters.global_sample_cursor > frozen_request.target.range.end_sample.0);
        for frame in 0..160 {
            runtime.push_vad_frame(&[if frame < 30 { 2.0 } else { 0.0 }; 512], vad(frame < 30));
            if !asr.submitted_requests().is_empty() {
                asr.complete_next_with_text("Continued speech.");
            }
            runtime.step();
        }
        assert_eq!(
            outputs
                .lock()
                .unwrap()
                .iter()
                .filter(|output| output.is_final)
                .map(|output| (output.turn_id, output.text.clone()))
                .collect::<Vec<_>>(),
            vec![
                (1, final_text.to_string()),
                (2, "Continued speech.".to_string())
            ]
        );
        assert!(!runtime.has_pending_work());
        let outputs = outputs.lock().unwrap();
        let finals = outputs
            .iter()
            .filter(|output| output.is_final)
            .collect::<Vec<_>>();
        assert_eq!(
            finals[0]
                .phrase
                .iter()
                .filter(|sample| sample.to_bits() == 1.0_f32.to_bits())
                .count(),
            40 * 512
        );
        assert!(!finals[0].phrase.contains(&2.0));
        assert_eq!(
            finals[1]
                .phrase
                .iter()
                .filter(|sample| sample.to_bits() == 2.0_f32.to_bits())
                .count(),
            40 * 512
        );
        assert!(!finals[1].phrase.contains(&1.0));
    }
}

#[test]
fn timeout_while_interim_is_in_flight_keeps_queued_audio_and_separates_resumed_speech() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
        .interim_asr_model(AsrModel::NemotronSpeechStreamingEn0_6BInt8)
        .turn_detector(TurnDetector::Morph)
        .rerecognize_full_on_complete(true)
        .interim_display(true)
        .vad_interval_ms(32)
        .segment_start_speech_ms(64)
        .turn_check_silence_ms(256);
    let asr = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _) = builder.build();
    let mut first_response = false;
    // Actual Started/Extended/Closed events. Leave subsequent ASR in flight,
    // so the timeout must preserve already captured but undecoded audio.
    for frame in 0..120 {
        runtime.push_vad_frame(&[if frame < 40 { 1.0 } else { 0.0 }; 512], vad(frame < 40));
        if !first_response && !asr.submitted_requests().is_empty() {
            asr.complete_next_with_text("First phrase");
            first_response = true;
        }
        runtime.step();
        if runtime.turn_store.frozen_timeout_ranges.contains_key(&1) {
            break;
        }
    }
    let boundary = *runtime
        .turn_store
        .frozen_timeout_ranges
        .get(&1)
        .expect("timeout must seal the busy Turn");
    assert_eq!(
        asr.submitted_requests()[0].kind,
        AsrTaskKind::InterimDisplay
    );
    for _ in 0..10 {
        runtime.push_vad_frame(&[2.0; 512], vad(true));
        runtime.step();
    }
    let mut first_final_request = None;
    for frame in 0..180 {
        runtime.push_vad_frame(&[if frame < 30 { 2.0 } else { 0.0 }; 512], vad(frame < 30));
        if let Some(request) = asr.submitted_requests().first().cloned() {
            let old_turn = request.target.range.end_sample <= boundary.end_sample;
            if old_turn && request.kind == AsrTaskKind::Rerecognition {
                assert_eq!(request.target.range, boundary);
                first_final_request = Some(request.clone());
            }
            asr.complete_next_with_text(if old_turn {
                "First phrase."
            } else {
                "Next phrase."
            });
        }
        runtime.step();
    }
    let request = first_final_request.expect("the frozen audio must reach final ASR");
    assert_eq!(
        request
            .audio
            .iter()
            .filter(|sample| sample.to_bits() == 1.0_f32.to_bits())
            .count(),
        40 * 512
    );
    assert!(!request.audio.contains(&2.0));
    let outputs = outputs.lock().unwrap();
    let finals = outputs
        .iter()
        .filter(|output| output.is_final)
        .collect::<Vec<_>>();
    assert_eq!(
        finals
            .iter()
            .map(|output| (output.turn_id, output.text.as_str()))
            .collect::<Vec<_>>(),
        vec![(1, "First phrase."), (2, "Next phrase.")]
    );
    assert_eq!(
        finals[1]
            .phrase
            .iter()
            .filter(|sample| sample.to_bits() == 2.0_f32.to_bits())
            .count(),
        40 * 512
    );
    assert!(!finals[1].phrase.contains(&1.0));
    assert!(!runtime.has_pending_work());
}
#[test]
fn delayed_streaming_results_never_replace_completion_model_in_repeated_utterances() {
    for delay in [1, 2, 4, 8, 16] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
            .interim_asr_model(AsrModel::NemotronSpeechStreamingEn0_6BInt8)
            .turn_detector(TurnDetector::Morph)
            .rerecognize_full_on_complete(true)
            .vad_interval_ms(32)
            .segment_start_speech_ms(64)
            .interim_display(true)
            .turn_check_silence_ms(256);
        let asr = builder.use_manual_asr();
        let outputs = builder.use_recording_phrase_sink();
        let (mut runtime, _) = builder.build();
        let mut tick = 0;
        for speech_frames in [40, 70, 110, 146] {
            for frame in 0..speech_frames + 90 {
                let speech = frame < speech_frames;
                runtime.push_vad_frame(&[if speech { 1.0 } else { 0.0 }; 512], vad(speech));
                if tick % delay == 0
                    && let Some(request) = asr.submitted_requests().first()
                {
                    asr.complete_next_with_text(if request.kind == AsrTaskKind::InterimDisplay {
                        "Partial English"
                    } else {
                        "Final English."
                    });
                }
                runtime.step();
                tick += 1;
            }
        }
        let outputs = outputs.lock().unwrap();
        let finals: Vec<_> = outputs
            .iter()
            .filter(|output| output.is_final)
            .map(|output| (output.source_asr_model, output.text.as_str()))
            .collect();
        assert_eq!(
            finals,
            vec![(AsrModel::NemoParakeetTdt0_6BV2Int8, "Final English."); 4],
            "delay={delay}"
        );
    }
}

#[test]
fn empty_segment_then_slow_completion_does_not_timeout_finalize_nemotron_before_parakeet() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
        .interim_asr_model(AsrModel::NemotronSpeechStreamingEn0_6BInt8)
        .turn_detector(TurnDetector::Morph)
        .rerecognize_full_on_complete(true)
        .vad_interval_ms(32)
        .segment_start_speech_ms(64)
        .interim_display(true)
        .turn_check_silence_ms(256);
    let asr = builder.use_manual_asr();
    let outputs = builder.use_recording_phrase_sink();
    let (mut runtime, _) = builder.build();
    let mut waiting = None;
    let mut tick = 0;
    let mut segment_and_allocated_turns = Vec::new();
    // An empty initial segment consumes a Segment ID, but allocates no Turn.
    // Drive real Started/Extended/Closed events, including all timeout ticks.
    for utterance in 0..3 {
        for frame in 0..200 {
            let speech = frame < 40;
            runtime.push_vad_frame(&[if speech { 1.0 } else { 0.0 }; 512], vad(speech));
            if let Some(request) = asr.submitted_requests().first() {
                let (_, since) = *waiting.get_or_insert((request.request_id, tick));
                if utterance == 0
                    || request.kind == AsrTaskKind::InterimDisplay
                    || tick - since >= 24
                {
                    asr.complete_next_with_text(if utterance == 0 {
                        ""
                    } else if request.kind == AsrTaskKind::InterimDisplay {
                        "Streaming English"
                    } else {
                        "Final English."
                    });
                    waiting = None;
                } else if tick == since && request.kind == AsrTaskKind::CompletionCheck {
                    segment_and_allocated_turns.push((
                        request.target.first_segment_id.unwrap().0,
                        runtime.turn_store.open_turn_id,
                    ));
                }
            }
            runtime.step();
            tick += 1;
        }
    }
    assert_eq!(
        segment_and_allocated_turns,
        vec![(2, Some(1)), (3, Some(2))],
        "the producer must reproduce the segment/turn identity divergence seen in the log"
    );
    assert_eq!(
        outputs
            .lock()
            .unwrap()
            .iter()
            .filter(|output| output.is_final)
            .map(|output| (output.turn_id, output.source_asr_model, output.text.clone()))
            .collect::<Vec<_>>(),
        vec![
            (
                1,
                AsrModel::NemoParakeetTdt0_6BV2Int8,
                "Final English.".into()
            ),
            (
                2,
                AsrModel::NemoParakeetTdt0_6BV2Int8,
                "Final English.".into()
            )
        ]
    );
    assert!(!runtime.has_pending_work());
}

fn complete_timed_boundary_asr(asr: &ManualAsrHandle, text: &str) {
    let audio_len = u16::try_from(asr.submitted_requests()[0].audio.len()).unwrap();
    asr.complete_next_with_text(text);
    asr.completed.lock().unwrap().back_mut().unwrap().status =
        AsrResultStatus::Ok(AsrTranscript::from_parts(
            text,
            vec![text.to_string()],
            Some(&[0.0]),
            Some(&[f32::from(audio_len) / 16000.0]),
        ));
}
#[test]
fn next_utterance_during_final_asr_and_after_confirmation_keeps_its_audio_in_a_separate_turn() {
    for (after_confirmation, cancelled_interim) in [(false, false), (true, false), (false, true)] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .turn_detector(TurnDetector::Morph)
            .asr_model(AsrModel::ReazonSpeechK2V2)
            .interim_asr_model(AsrModel::Nemotron3_5AsrStreaming0_6BInt8)
            .vad_interval_ms(32)
            .turn_check_silence_ms(64)
            .segment_start_speech_ms(1)
            .interim_display(true)
            .rerecognize_full_on_complete(true);
        let asr = builder.use_manual_asr();
        let outputs = builder.use_recording_phrase_sink();
        let (mut runtime, config) = builder.build();
        // Real segmenter/driver frame input produces Started/Extended/Closed and ticks.
        replay_vad_frames_for_runtime(&mut runtime, &config, vec![(vec![1.0; 512], vad(true)); 5]);
        asr.complete_next_with_text("one interim");
        if cancelled_interim {
            asr.completed.lock().unwrap().back_mut().unwrap().status = AsrResultStatus::Cancelled;
        }
        runtime.step();
        replay_vad_frames_for_runtime(&mut runtime, &config, vec![(vec![0.0; 512], vad(false)); 2]);
        finish_submitted_interim_before_completion(&mut runtime, &asr);
        assert_eq!(
            runtime.requests.in_flight_request.as_ref().unwrap().kind,
            AsrTaskKind::CompletionCheck
        );
        asr.complete_next_with_text("one");
        runtime.step();
        assert_eq!(
            runtime.requests.in_flight_request.as_ref().unwrap().kind,
            AsrTaskKind::Rerecognition
        );
        let next_audio = vec![(vec![2.0; 512], vad(true)); 5];
        if !after_confirmation {
            replay_vad_frames_for_runtime(&mut runtime, &config, next_audio.clone());
        }
        complete_timed_boundary_asr(&asr, "一つ目です。");
        runtime.step();
        if after_confirmation {
            replay_vad_frames_for_runtime(&mut runtime, &config, next_audio);
        }
        runtime.step();
        assert_eq!(
            runtime.requests.in_flight_request.as_ref().unwrap().kind,
            AsrTaskKind::InterimDisplay
        );
        assert_eq!(
            outputs
                .lock()
                .unwrap()
                .iter()
                .filter(|event| event.is_final)
                .map(|event| (event.turn_id, event.text.clone()))
                .collect::<Vec<_>>(),
            vec![(1, "一つ目です。".to_string())],
            "the previous Turn must confirm before the next interim ASR returns"
        );
        asr.complete_next_with_text("two interim");
        runtime.step();
        replay_vad_frames_for_runtime(&mut runtime, &config, vec![(vec![0.0; 512], vad(false)); 2]);
        finish_submitted_interim_before_completion(&mut runtime, &asr);
        assert_eq!(
            runtime.requests.in_flight_request.as_ref().unwrap().kind,
            AsrTaskKind::CompletionCheck
        );
        asr.complete_next_with_text("two");
        runtime.step();
        let final_request = runtime.requests.in_flight_request.as_ref().unwrap();
        assert_eq!(final_request.kind, AsrTaskKind::Rerecognition);
        assert_eq!(
            final_request
                .audio
                .iter()
                .filter(|sample| sample.to_bits() == 2.0_f32.to_bits())
                .count(),
            2560,
            "all second-utterance samples must reach final ASR"
        );
        assert!(
            !final_request.audio.contains(&1.0),
            "the next Turn must not replay the previous utterance"
        );
        complete_timed_boundary_asr(&asr, "次の発話です。");
        runtime.step();
        runtime.step();
        let events = outputs.lock().unwrap();
        let finals = events
            .iter()
            .filter(|event| event.is_final)
            .map(|event| (event.turn_id, event.text.clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            finals,
            vec![
                (1, "一つ目です。".to_string()),
                (2, "次の発話です。".to_string())
            ],
            "after_confirmation={after_confirmation}, cancelled_interim={cancelled_interim}"
        );
    }
}

#[test]
fn namo_complete_after_continue_confirms_before_unassigned_next_utterance_chunks() {
    for continue_first in [false, true] {
        let mut builder = RecognitionSessionTestBuilder::new()
            .turn_detector(TurnDetector::Namo)
            .asr_model(AsrModel::NemoParakeetTdt0_6BV2Int8)
            .vad_interval_ms(32)
            .turn_check_silence_ms(128)
            .interim_result_silence_ms(32)
            .segment_start_speech_ms(1)
            .interim_display(true);
        let asr = builder.use_manual_asr();
        let outputs = builder.use_recording_phrase_sink();
        let mut decisions = vec![TurnDecision {
            is_end_of_turn: true,
            confidence: 1.0,
        }];
        if continue_first {
            decisions.insert(
                0,
                TurnDecision {
                    is_end_of_turn: false,
                    confidence: 1.0,
                },
            );
        }
        builder.use_scripted_decisions(decisions);
        let (mut runtime, _) = builder.build();
        for phrase in 0..=usize::from(continue_first) {
            // Actual VAD frames produce Started/Extended, short-silence splits,
            // EndSilence and timeout ticks. Only ASR/TD model responses are scripted.
            for frame in 0..8 {
                runtime.push_vad_frame(&[if frame < 4 { 1.0 } else { 0.0 }; 512], vad(frame < 4));
                if let Some(request) = asr.submitted_requests().first() {
                    assert_ne!(request.kind, AsrTaskKind::Rerecognition);
                    asr.complete_next_with_text("earlier speech");
                }
                runtime.step();
            }
            for _ in 0..20 {
                if let Some(request) = asr.submitted_requests().first() {
                    if request.kind == AsrTaskKind::Rerecognition {
                        break;
                    }
                    asr.complete_next_with_text("earlier speech");
                }
                runtime.step();
            }
            assert_eq!(
                runtime.requests.in_flight_request.as_ref().unwrap().kind,
                AsrTaskKind::Rerecognition
            );
            if continue_first && phrase == 0 {
                asr.complete_next_with_text("unfinished speech");
                runtime.step();
                assert_eq!(runtime.turn_store.open_turn_id, Some(1));
                assert!(runtime.turn_store.open_turn_accepts_root_segment);
            }
        }
        // A next utterance starts and splits while the previous final ASR is busy.
        for frame in 0..13 {
            runtime.push_vad_frame(
                &[if frame == 4 || frame == 9 { 0.0 } else { 2.0 }; 512],
                vad(frame != 4 && frame != 9),
            );
            runtime.step();
        }
        assert!(
            runtime
                .pending
                .asr_segments
                .iter()
                .any(|segment| segment.previous_segment_id.is_some()),
            "test must cover a next-utterance continuation"
        );
        asr.complete_next_with_text("finished earlier speech");
        runtime.step();
        assert_eq!(
            outputs
                .lock()
                .unwrap()
                .iter()
                .filter(|event| event.is_final)
                .map(|event| (event.turn_id, event.text.clone()))
                .collect::<Vec<_>>(),
            vec![(1, "finished earlier speech".to_string())],
            "continue_first={continue_first}: independent next-utterance chunks must not delay the completed Turn"
        );
        runtime.step();
        let next = runtime
            .requests
            .in_flight_request
            .as_ref()
            .expect("next audio must remain queued");
        assert_eq!(
            next.target.allocated_turn_id(),
            None,
            "a completed Continue turn must no longer accept new roots"
        );
        assert!(next.source_audio.contains(&2.0));
        assert!(!next.source_audio.contains(&1.0));
    }
}
