use super::super::{ASR_SAMPLE_RATE, InputLevelEvent};
use super::AudioInputProcessor;
use super::capture_processor::{
    InputLevelEmitter, NoiseCancellationStage, apply_input_gain, configured_input_gain,
    input_volume_db_to_gain,
};
use crate::{
    audio::stream::peak_level,
    config::{NoiseCancellationModel, NoiseCancellationTarget, ParapperConfig},
};
use parapper_models::nc::NoiseCancellationEngine;
use std::{
    sync::mpsc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Listener};

struct DelayedMarkerNoiseCancellation;

impl NoiseCancellationEngine for DelayedMarkerNoiseCancellation {
    fn process(&mut self, samples: &[f32]) -> anyhow::Result<Vec<f32>> {
        Ok(samples.iter().map(|sample| sample + 100.0).collect())
    }

    fn output_delay_samples(&self) -> usize {
        2
    }
}

#[test]
fn input_volume_db_to_gain_uses_decibel_scale() {
    assert!((input_volume_db_to_gain(0.0) - 1.0).abs() < f32::EPSILON);
    assert!((input_volume_db_to_gain(20.0) - 10.0).abs() < 0.0001);
    assert!((input_volume_db_to_gain(-20.0) - 0.1).abs() < 0.0001);
}

#[test]
fn input_mute_forces_silent_vad_input_without_changing_the_saved_gain() {
    let mut config = ParapperConfig::default();
    config.input.volume_db = 6.0;
    config.input.muted = true;

    assert!(
        configured_input_gain(&config).abs() < f32::EPSILON,
        "mute must gate this source's VAD/ASR samples even when its configured gain remains nonzero"
    );
    assert!(
        input_volume_db_to_gain(config.input.volume_db) > 1.0,
        "the persisted volume must remain available after unmute"
    );
}

#[test]
fn apply_input_gain_does_not_clip_audio_sample_range() {
    let mut samples = vec![-0.25, 0.25, 0.75];

    apply_input_gain(&mut samples, 2.0);

    assert_f32_slice_close(&samples, &[-0.5, 0.5, 1.5]);
}

#[test]
fn input_level_peak_preserves_values_above_display_range() {
    let mut samples = vec![-0.5, 0.25, 0.75];

    apply_input_gain(&mut samples, 4.0);

    assert_f32_slice_close(&samples, &[-2.0, 1.0, 3.0]);
    assert!((peak_level(&samples) - 3.0).abs() < f32::EPSILON);
}

#[test]
fn vad_only_noise_cancellation_sends_enhanced_audio_to_vad_and_aligned_raw_audio_to_asr() {
    let mut stage = NoiseCancellationStage::new(
        Box::new(DelayedMarkerNoiseCancellation),
        NoiseCancellationTarget::VadOnly,
    );

    let first = stage.process(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let second = stage.process(&[5.0, 6.0, 7.0, 8.0]).unwrap();

    assert_eq!(first.vad_samples(), [101.0, 102.0, 103.0, 104.0]);
    assert_eq!(first.into_asr_samples(), vec![0.0, 0.0, 1.0, 2.0]);
    assert_eq!(second.vad_samples(), [105.0, 106.0, 107.0, 108.0]);
    assert_eq!(second.into_asr_samples(), vec![3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn vad_and_asr_noise_cancellation_keeps_the_legacy_shared_enhanced_stream() {
    let mut stage = NoiseCancellationStage::new(
        Box::new(DelayedMarkerNoiseCancellation),
        NoiseCancellationTarget::VadAndAsr,
    );

    let processed = stage.process(&[1.0, 2.0, 3.0, 4.0]).unwrap();

    assert_eq!(processed.vad_samples(), [101.0, 102.0, 103.0, 104.0]);
    assert_eq!(
        processed.into_asr_samples(),
        vec![101.0, 102.0, 103.0, 104.0]
    );
}

#[test]
fn audio_input_processor_fails_when_noise_cancellation_model_is_missing() {
    let handle = tauri_test_handle();
    let config = parapper_config! {
        noise_cancellation_enabled: true,
        noise_cancellation_model: NoiseCancellationModel::UlUnas,
        model_dir: Some(missing_model_dir("noise-cancellation-init-failure")),
        ..ParapperConfig::default()
    };

    let err = AudioInputProcessor::initialize(handle, &config, ASR_SAMPLE_RATE)
        .err()
        .expect("missing noise cancellation model should fail audio input startup");

    assert!(
        err.to_string()
            .contains("Noise cancellation model not found"),
        "unexpected noise cancellation init error: {err}"
    );
}

#[test]
fn input_level_emitter_emits_every_three_chunks_and_resets_peaks() {
    let handle = tauri_test_handle();
    let (sender, receiver) = mpsc::channel::<InputLevelEvent>();
    let _event_id = handle.listen("parapper://input-level", move |event| {
        let payload = serde_json::from_str::<InputLevelEvent>(event.payload())
            .expect("input level payload should decode");
        sender
            .send(payload)
            .expect("input level event should be recorded");
    });
    let mut emitter = InputLevelEmitter::default();

    emitter.push_for_source(&handle, 0.1, 0.2, Some("profile-a"));
    emitter.push_for_source(&handle, f32::NAN, f32::INFINITY, Some("profile-a"));
    assert!(
        receiver.recv_timeout(Duration::from_millis(50)).is_err(),
        "input level should not emit before three chunks"
    );
    emitter.push_for_source(&handle, 0.5, 0.6, Some("profile-a"));
    let first = receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("third chunk should emit input level");
    assert_f32_close(first.pre_gain_level, 0.5);
    assert_f32_close(first.post_gain_level, 0.6);
    assert_eq!(first.source_id.as_deref(), Some("profile-a"));

    emitter.push(&handle, 0.1, 0.1);
    emitter.push(&handle, 0.2, 0.2);
    emitter.push(&handle, 0.3, 0.3);
    let second = receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("sixth chunk should emit input level after reset");
    assert_f32_close(second.pre_gain_level, 0.3);
    assert_f32_close(second.post_gain_level, 0.3);
    assert_eq!(second.source_id, None);
}

fn assert_f32_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < f32::EPSILON,
        "actual={actual}, expected={expected}"
    );
}

fn assert_f32_slice_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (*actual - *expected).abs() < f32::EPSILON,
            "index={index}, actual={actual}, expected={expected}"
        );
    }
}

fn missing_model_dir(test_name: &str) -> String {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after unix epoch")
        .as_nanos();
    std::env::temp_dir()
        .join(format!(
            "parapper-missing-audio-input-model-{test_name}-{}-{unique}",
            std::process::id()
        ))
        .to_string_lossy()
        .into_owned()
}

fn tauri_test_handle() -> tauri::AppHandle {
    let builder = tauri::Builder::default();
    #[cfg(any(windows, target_os = "linux"))]
    let builder = builder.any_thread();
    let app = builder
        .build(tauri::test::mock_context(tauri::test::noop_assets()))
        .expect("test app should build");
    app.handle().clone()
}
