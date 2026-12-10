use super::super::lifecycle::RecognitionLoopStep;
use super::super::source_loop::{
    PendingInputChunks, PendingVadFrames, RecognitionVadStage, recognition_input_wait_timeout,
};
use super::fixtures::RecordingVad;
use crate::audio::{InputChunk, ProcessedAudioChunk};
use crate::config::ParapperConfig;
use parapper_models::vad::{VadEngine, VadResult};
use parapper_stt_engine::SourceId;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

fn chunk(value: f32) -> InputChunk {
    InputChunk::new(vec![value])
}

#[test]
fn outer_loop_input_collects_all_available_chunks_without_skipping() {
    let (sender, receiver) = mpsc::channel();
    for value in [0.0_f32, 1.0, 2.0, 3.0] {
        sender.send(chunk(value)).unwrap();
    }
    drop(sender);
    let mut pending = PendingInputChunks::default();

    let status = pending.collect_from(&receiver, Duration::from_millis(1));

    assert_eq!(status, RecognitionLoopStep::Progressed);
    assert_eq!(pending.len(), 4);
    let samples = std::iter::from_fn(|| pending.pop_front())
        .map(|chunk| chunk.samples[0].to_bits())
        .collect::<Vec<_>>();
    assert_eq!(
        samples,
        vec![
            0.0_f32.to_bits(),
            1.0_f32.to_bits(),
            2.0_f32.to_bits(),
            3.0_f32.to_bits(),
        ]
    );
}

#[test]
fn outer_loop_input_idles_when_no_source_chunk_is_available() {
    let (_sender, receiver) = mpsc::channel();
    let mut pending = PendingInputChunks::default();
    let started_at = Instant::now();

    let status = pending.collect_from(&receiver, Duration::from_millis(16));

    assert_eq!(status, RecognitionLoopStep::Idle);
    assert!(pending.is_empty());
    assert!(
        started_at.elapsed() < Duration::from_millis(100),
        "idle wait should stay bounded to the configured short sleep"
    );
}

#[test]
fn recognition_input_wait_timeout_uses_half_vad_interval() {
    let config = parapper_config! {
        vad_interval_ms: 32,
        ..ParapperConfig::default()
    };

    assert_eq!(
        recognition_input_wait_timeout(&config),
        Duration::from_millis(16)
    );
}

#[test]
fn outer_loop_input_reports_disconnect_after_buffered_chunks_are_consumed() {
    let (sender, receiver) = mpsc::channel();
    sender.send(chunk(1.0)).unwrap();
    drop(sender);
    let mut pending = PendingInputChunks::default();

    assert_eq!(
        pending.collect_from(&receiver, Duration::from_millis(1)),
        RecognitionLoopStep::Progressed
    );
    assert!(pending.pop_front().is_some());
    assert_eq!(
        pending.collect_from(&receiver, Duration::from_millis(1)),
        RecognitionLoopStep::InputDisconnected
    );
}

#[test]
fn outer_loop_vad_queue_preserves_processed_audio_fifo_order() {
    let mut pending = PendingVadFrames::default();

    pending.push(ProcessedAudioChunk::shared(vec![1.0]));
    pending.push(ProcessedAudioChunk::shared(vec![2.0]));
    pending.push(ProcessedAudioChunk::shared(vec![3.0]));

    assert_eq!(pending.len(), 3);
    let samples = std::iter::from_fn(|| pending.pop_front())
        .map(|samples| samples.into_asr_samples()[0].to_bits())
        .collect::<Vec<_>>();
    assert_eq!(
        samples,
        vec![1.0_f32.to_bits(), 2.0_f32.to_bits(), 3.0_f32.to_bits()]
    );
}

#[test]
fn vad_frames_keep_profile_identity_and_release_speech_when_a_profile_is_removed() {
    use serde_json::json;
    use tauri::Listener;

    // Replace only model inference; process() still emits the production UI event.
    struct MarkerVad;
    impl VadEngine for MarkerVad {
        fn process(&mut self, samples: &[f32]) -> anyhow::Result<VadResult> {
            Ok(VadResult {
                probability: samples[0],
                is_speech: samples[0] > 0.5,
            })
        }
    }
    let handle = crate::recognition::tests::tauri_test_handle();
    let events = Arc::new(Mutex::new(Vec::new()));
    let received = Arc::clone(&events);
    let listener = handle.listen("parapper://vad-state", move |event| {
        received
            .lock()
            .unwrap()
            .push(serde_json::from_str::<serde_json::Value>(event.payload()).unwrap());
    });
    let stage = |id: &str| RecognitionVadStage {
        handle: handle.clone(),
        source_id: Some(SourceId::from(id)),
        vad: Box::new(MarkerVad),
        activity_sender: None,
        was_speech: false,
    };
    let mut first = stage("profile-a");
    let mut second = stage("profile-b");
    first
        .process(ProcessedAudioChunk::shared(vec![0.75]))
        .unwrap();
    second
        .process(ProcessedAudioChunk::shared(vec![0.25]))
        .unwrap();
    second
        .process(ProcessedAudioChunk::shared(vec![0.75]))
        .unwrap();
    // Runtime profile removal drops its stage; other profiles keep running.
    drop(first);
    second
        .process(ProcessedAudioChunk::shared(vec![0.25]))
        .unwrap();
    drop(second);
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            json!({"source_id": "profile-a", "state": "speech", "probability": 0.75}),
            json!({"source_id": "profile-b", "state": "silence", "probability": 0.25}),
            json!({"source_id": "profile-b", "state": "speech", "probability": 0.75}),
            json!({"source_id": "profile-a", "state": "silence", "probability": 0.0}),
            json!({"source_id": "profile-b", "state": "silence", "probability": 0.25}),
            json!({"source_id": "profile-b", "state": "silence", "probability": 0.0}),
        ]
    );
    handle.unlisten(listener);
}

#[test]
fn vad_stage_decides_on_enhanced_audio_but_forwards_the_aligned_raw_frame_to_asr() {
    let observed = Arc::new(Mutex::new(Vec::new()));
    let mut stage = RecognitionVadStage {
        handle: crate::recognition::tests::tauri_test_handle(),
        source_id: None,
        vad: Box::new(RecordingVad {
            observed: observed.clone(),
        }),
        activity_sender: None,
        was_speech: false,
    };

    let frame = stage
        .process(ProcessedAudioChunk::split(
            vec![101.0, 102.0],
            vec![1.0, 2.0],
        ))
        .unwrap();

    assert_eq!(*observed.lock().unwrap(), vec![vec![101.0, 102.0]]);
    assert_eq!(frame.asr_samples, vec![1.0, 2.0]);
    assert_eq!(
        frame.result,
        VadResult {
            probability: 0.9,
            is_speech: true,
        }
    );
}
