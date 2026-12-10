use super::driver_steps::replay_vad_frames_for_runtime;
use crate::core_regression_tests::*;

#[test]
fn turn_runtime_interim_display_asr_pads_edges_without_persisting_padding() {
    const CHUNK: usize = 512;
    const EDGE_CHUNKS: usize = 10;
    const FADE_SAMPLES: usize = 160;
    let builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .vad_interval_ms(32)
        .turn_check_silence_ms(64)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .rerecognize_full_on_complete(true);
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            fixed_vad_frame(1.0, CHUNK, true),
            fixed_vad_frame(0.0, CHUNK, false),
            fixed_vad_frame(2.0, CHUNK, true),
        ],
    );
    let interim = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("speech after interim silence should dispatch interim ASR");
    assert_eq!(interim.kind, AsrTaskKind::InterimDisplay);
    assert_eq!(
        interim.source_audio,
        [vec![1.0; CHUNK], vec![0.0; CHUNK]].concat(),
        "interim display must preserve only the observed source audio for the turn"
    );
    assert_eq!(
        interim.audio.len(),
        CHUNK * (EDGE_CHUNKS + 2 + EDGE_CHUNKS - 1),
        "interim ASR should add missing 320ms leading and trailing silence to the request audio"
    );
    assert!(
        interim.audio[..CHUNK * EDGE_CHUNKS]
            .iter()
            .all(|sample| sample_is_zero(*sample)),
        "interim request should have synthetic leading silence"
    );
    assert!(
        interim.audio[CHUNK * (EDGE_CHUNKS + 2)..]
            .iter()
            .all(|sample| sample_is_zero(*sample)),
        "interim request should have synthetic trailing silence after the natural silent chunk"
    );
    assert_sample_close(
        interim.audio[CHUNK * EDGE_CHUNKS],
        0.0,
        "speech edge should be faded in from the synthetic leading silence",
    );
    assert_sample_close(
        interim.audio[CHUNK * EDGE_CHUNKS + FADE_SAMPLES],
        1.0,
        "fade-in should not rewrite the steady speech body",
    );
    assert_eq!(
        interim.source_vad_results.len(),
        2,
        "synthetic ASR padding must not be persisted as turn-source VAD"
    );
    assert_eq!(
        interim.vad_results.len(),
        EDGE_CHUNKS + 2 + EDGE_CHUNKS - 1,
        "ASR VAD should cover the synthetic request padding"
    );
}

#[test]
fn turn_runtime_interim_display_rerecognition_uses_source_audio_before_padding() {
    const CHUNK: usize = 512;
    const EDGE_CHUNKS: usize = 10;
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .vad_interval_ms(32)
        .turn_check_silence_ms(64)
        .segment_start_speech_ms(1)
        .interim_display(true)
        .interim_result_silence_ms(32)
        .rerecognize_full_on_complete(true);
    let asr_handle = builder.use_manual_asr();
    let _outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            fixed_vad_frame(1.0, CHUNK, true),
            fixed_vad_frame(0.0, CHUNK, false),
            fixed_vad_frame(2.0, CHUNK, true),
        ],
    );
    let interim = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("speech after interim silence should dispatch interim ASR");

    asr_handle.complete_request_with_text(&interim, "途中表示");
    runtime.step();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            fixed_vad_frame(0.0, CHUNK, false),
            fixed_vad_frame(0.0, CHUNK, false),
        ],
    );
    let completion = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("turn-check silence should dispatch completion ASR");
    assert_eq!(completion.kind, AsrTaskKind::CompletionCheck);
    assert_eq!(
        completion.audio,
        [
            vec![0.0; CHUNK],
            vec![2.0; CHUNK],
            vec![0.0; CHUNK],
            vec![0.0; CHUNK],
        ]
        .concat(),
        "completion ASR may keep the copied trailing silence as local padding"
    );

    asr_handle.complete_request_with_text(&completion, "初回認識");
    runtime.step();

    let rerecognition = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("completion result should dispatch full-turn rerecognition");
    assert_eq!(rerecognition.kind, AsrTaskKind::Rerecognition);
    assert_eq!(
        &rerecognition.audio[..CHUNK * 5],
        [
            vec![1.0; CHUNK],
            vec![0.0; CHUNK],
            vec![2.0; CHUNK],
            vec![0.0; CHUNK],
            vec![0.0; CHUNK],
        ]
        .concat()
        .as_slice(),
        "full-turn rerecognition must use the continuous turn audio, not stitched interim/completion ASR buffers"
    );
    assert_eq!(
        rerecognition.audio.len(),
        CHUNK * (5 + EDGE_CHUNKS - 2),
        "full-turn rerecognition should add only the missing trailing silence to the ASR request"
    );
    assert!(
        rerecognition.audio[CHUNK * 5..]
            .iter()
            .all(|sample| sample_is_zero(*sample)),
        "rerecognition padding should stay outside the persisted turn audio"
    );
}

fn sample_is_zero(sample: f32) -> bool {
    sample.abs() <= f32::EPSILON
}

fn assert_sample_close(actual: f32, expected: f32, context: &str) {
    assert!(
        (actual - expected).abs() <= f32::EPSILON,
        "{context}: actual={actual}, expected={expected}"
    );
}

#[test]
fn turn_runtime_interim_open_turn_rerecognition_adds_missing_fixed_edge_silence() {
    const CHUNK: usize = 512;
    const EDGE_CHUNKS: usize = 10;
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Namo)
        .vad_interval_ms(32)
        .turn_check_silence_ms(96)
        .segment_start_speech_ms(64)
        .interim_display(true)
        .interim_result_silence_ms(32);
    let asr_handle = builder.use_manual_asr();
    let _ = builder.use_scripted_decisions(vec![TurnDecision {
        is_end_of_turn: true,
        confidence: 0.99,
    }]);
    let _outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            fixed_vad_frame(1.0, CHUNK, true),
            fixed_vad_frame(2.0, CHUNK, true),
            fixed_vad_frame(0.0, CHUNK, false),
            fixed_vad_frame(3.0, CHUNK, true),
        ],
    );
    let interim = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("speech after interim silence should dispatch interim ASR");
    assert_eq!(interim.kind, AsrTaskKind::InterimDisplay);
    assert_eq!(interim.source_audio.len(), CHUNK * 3);

    asr_handle.complete_request_with_text(&interim, "interim");
    runtime.step();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            fixed_vad_frame(0.0, CHUNK, false),
            fixed_vad_frame(0.0, CHUNK, false),
        ],
    );
    let rerecognition = runtime
        .requests
        .in_flight_request
        .clone()
        .expect("turn-check silence after interim should dispatch full-turn rerecognition");

    assert_eq!(rerecognition.kind, AsrTaskKind::Rerecognition);
    assert_eq!(
        rerecognition.audio.len(),
        CHUNK * (3 + EDGE_CHUNKS - 1),
        "rerecognition should append the missing fixed 320ms edge silence instead of waiting for a completion segment"
    );
    assert_eq!(
        &rerecognition.audio[CHUNK * 3..],
        vec![0.0; CHUNK * (EDGE_CHUNKS - 1)].as_slice()
    );
    assert_eq!(
        rerecognition.target.range.end_sample,
        GlobalSampleIndex((CHUNK * 4) as u64),
        "synthetic ASR-only silence must not expand the source audio range"
    );
}

#[test]
fn turn_runtime_interim_disabled_waits_for_turn_check_before_completion_asr() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
        .vad_interval_ms(32)
        .turn_check_silence_ms(64)
        .segment_start_speech_ms(1)
        .interim_display(false)
        .interim_result_silence_ms(32);
    let asr_handle = builder.use_manual_asr();
    let outputs = builder.use_recording_sink();
    let (mut runtime, config) = builder.build();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![(vec![1.0], vad(true)), (vec![0.0], vad(false))],
    );

    assert!(
        asr_handle.submitted_requests().is_empty(),
        "interim_result_enabled=false must not dispatch ASR at interim_result_silence_ms"
    );
    assert!(
        outputs
            .lock()
            .expect("outputs should be readable")
            .is_empty()
    );

    replay_vad_frames_for_runtime(&mut runtime, &config, vec![(vec![0.0], vad(false))]);

    let submitted = asr_handle.submitted_requests();
    assert_eq!(submitted.len(), 1);
    assert_eq!(submitted[0].kind, AsrTaskKind::CompletionCheck);

    asr_handle.complete_next_with_text("五月五日はこどもの日です");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("五月五日はこどもの日です。", true, 1, 1)]
    );
}

#[test]
fn turn_runtime_following_simple_interim_after_completed_turn_is_emitted_as_next_turn() {
    let mut builder = RecognitionSessionTestBuilder::new()
        .turn_detector(TurnDetector::Simple)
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

    asr_handle.complete_next_with_text("五月五日はこどもの日です");
    runtime.step();
    asr_handle.complete_next_with_text("五月五日はこどもの日です");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![output_snapshot("五月五日はこどもの日です。", true, 1, 1)],
        "silence that reaches turn-check must finalize the first turn before the following root interim"
    );

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![2.0], vad(true)),
            (vec![0.0], vad(false)),
            (vec![3.0], vad(true)),
        ],
    );
    asr_handle.complete_next_with_text("すごいね");
    runtime.step();

    replay_vad_frames_for_runtime(
        &mut runtime,
        &config,
        vec![
            (vec![0.0], vad(false)),
            (vec![0.0], vad(false)),
            (vec![0.0], vad(false)),
        ],
    );
    asr_handle.complete_next_with_text("すごいね");
    runtime.step();
    asr_handle.complete_next_with_text("すごいね");
    runtime.step();

    assert_eq!(
        *outputs.lock().expect("outputs should be readable"),
        vec![
            output_snapshot("五月五日はこどもの日です。", true, 1, 1),
            output_snapshot("すごいね...", false, 2, 2),
            output_snapshot("すごいね。", true, 2, 3),
        ]
    );
}
