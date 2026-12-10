use super::super::RuntimeConfigState;
use super::super::runtime_config::RuntimeConfigCursor;
use super::super::source_loop::{
    PendingInputChunks, PendingVadFrames, RecognitionOuterLoop, RecognitionVadStage,
};
use crate::audio::{AudioInputProcessor, InputChunk};
use crate::config::{
    AsrConfig, NoiseCancellationConfig, ParapperConfig, SegmentationConfig, SttProfileConfig,
    SttProfileDisplayColor, SttProfileInputConfig, TurnConfig,
};
use parapper_models::vad::{VadEngine, VadResult};
use parapper_stt_engine::SourceId;
use std::sync::{Arc, Mutex, mpsc};

pub(super) struct RecordingVad {
    pub(super) observed: Arc<Mutex<Vec<Vec<f32>>>>,
}

pub(super) fn stt_profile(
    id: &str,
    name: &str,
    device_host: Option<&str>,
    device_id: Option<&str>,
    channel_index: u16,
) -> SttProfileConfig {
    SttProfileConfig {
        id: id.to_owned(),
        name: name.to_owned(),
        enabled: true,
        neo_http_enabled: true,
        developer_http_enabled: true,
        display_color: SttProfileDisplayColor::Green,
        input: SttProfileInputConfig {
            kind: crate::config::SttProfileInputKind::DesktopAudio,
            device_host: device_host.map(str::to_owned),
            device_id: device_id.map(str::to_owned),
            device_name: None,
            channel_index,
            volume_db: 0.0,
            muted: false,
        },
        noise_cancellation: NoiseCancellationConfig::default(),
        segmentation: SegmentationConfig::default(),
        turn: TurnConfig::default(),
        asr: AsrConfig::default(),
        delivery_profile_id: None,
    }
}

impl VadEngine for RecordingVad {
    fn process(&mut self, samples: &[f32]) -> anyhow::Result<VadResult> {
        self.observed.lock().unwrap().push(samples.to_vec());
        Ok(VadResult {
            probability: 0.9,
            is_speech: true,
        })
    }
}

pub(super) fn profile_outer_loop_with_48khz_input<'a>(
    handle: &'a tauri::AppHandle,
    source_id: &str,
    receiver: mpsc::Receiver<InputChunk>,
    runtime_config: Arc<RuntimeConfigState>,
    observed_vad_frames: Arc<Mutex<Vec<Vec<f32>>>>,
) -> RecognitionOuterLoop<'a> {
    let config = ParapperConfig::default();
    let source_id = SourceId::from(source_id);
    RecognitionOuterLoop {
        handle,
        source_id: source_id.clone(),
        queue_overrun: None,
        observed_overrun_epoch: 0,
        runtime_config,
        runtime_config_cursor: RuntimeConfigCursor::default(),
        applied_config: Arc::new(config.clone()),
        profile_mode: true,
        profile_disabled: false,
        receiver,
        pending_input: PendingInputChunks::default(),
        pending_vad_frames: PendingVadFrames::default(),
        audio_processor: AudioInputProcessor::initialize_for_source(
            handle.clone(),
            &config,
            48_000,
            Some(source_id.clone()),
        )
        .expect("48 kHz test processor should initialize"),
        vad_stage: Some(RecognitionVadStage {
            handle: handle.clone(),
            source_id: Some(source_id),
            vad: Box::new(RecordingVad {
                observed: observed_vad_frames,
            }),
            activity_sender: None,
            was_speech: false,
        }),
        driver: None,
    }
}

pub(super) fn assert_f32_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < f32::EPSILON,
        "actual={actual}, expected={expected}"
    );
}
