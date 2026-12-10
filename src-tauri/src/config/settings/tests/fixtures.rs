use super::{
    AsrConfig, CaptureEndpointConfig, NoiseCancellationConfig, ParapperConfig,
    RecognitionSourceConfig, SegmentationConfig, SttProfileConfig, SttProfileDisplayColor,
    SttProfileInputConfig, TurnConfig,
};
use std::{
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

pub(super) fn explicit_capture_config() -> ParapperConfig {
    let mut config = ParapperConfig::default();
    config.input.capture_endpoint = Some(CaptureEndpointConfig {
        id: "interface-1".to_string(),
        device_host: "wasapi".to_string(),
        device_id: "mic-1".to_string(),
        device_name: None,
    });
    config.input.recognition_sources = vec![RecognitionSourceConfig {
        source_id: "channel-1".to_string(),
        speaker_label: "A".to_string(),
        capture_endpoint_id: "interface-1".to_string(),
        channel_index: 0,
        asr_route_policy: None,
        delivery_profile_id: None,
    }];
    config
}

pub(super) fn temporary_config_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("parapper-{name}-{nanos}.json"))
}

pub(super) fn config_with(update: impl FnOnce(&mut ParapperConfig)) -> ParapperConfig {
    let mut config = ParapperConfig::default();
    update(&mut config);
    config.normalized()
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
