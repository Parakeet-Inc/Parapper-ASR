use super::super::lifecycle::{
    RecognitionInputMode, WorkerStartupCollectionError, collect_worker_startup_results,
    recognition_input_mode,
};
use super::super::startup::{
    ProfileCaptureGroup, build_recognition_startup, profile_capture_endpoint_id,
    profile_capture_groups,
};
use super::fixtures::stt_profile;
use crate::audio::ASR_SAMPLE_RATE;
use crate::config::{CaptureEndpointConfig, ParapperConfig, RecognitionSourceConfig};
use crate::recognition::AsrWorkerStartupReport;
use parapper_stt_engine::SourceId;
use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn worker_startup_result_collector_identifies_the_failing_source() {
    let (sender, receiver) = mpsc::channel();
    sender
        .send(AsrWorkerStartupReport {
            source_id: SourceId::from("speaker-b"),
            result: Err(vec!["model unavailable".to_owned()]),
        })
        .unwrap();

    assert_eq!(
        collect_worker_startup_results(
            &[SourceId::from("speaker-a"), SourceId::from("speaker-b"),],
            &receiver,
        ),
        Err(WorkerStartupCollectionError::Asr {
            source_id: SourceId::from("speaker-b"),
            errors: vec!["model unavailable".to_owned()],
        })
    );
}

#[test]
fn recognition_input_mode_selects_explicit_only_for_a_configured_capture_endpoint() {
    let legacy = ParapperConfig::default();
    let mut explicit = ParapperConfig::default();
    explicit.input.capture_endpoint = Some(CaptureEndpointConfig {
        id: "interface-1".to_owned(),
        device_host: "WASAPI".to_owned(),
        device_id: "device-1".to_owned(),
        device_name: Some("Interface 1".to_owned()),
    });
    explicit.input.recognition_sources = vec![RecognitionSourceConfig {
        source_id: "speaker-a".to_owned(),
        speaker_label: "Speaker A".to_owned(),
        capture_endpoint_id: "interface-1".to_owned(),
        channel_index: 0,
        asr_route_policy: None,
        delivery_profile_id: None,
    }];

    assert_eq!(
        recognition_input_mode(&legacy),
        RecognitionInputMode::Legacy
    );
    assert_eq!(
        recognition_input_mode(&explicit),
        RecognitionInputMode::Explicit
    );
}

#[test]
fn stt_profile_capture_endpoint_identity_is_stable_when_profiles_are_reordered() {
    let first = stt_profile(
        "speaker-a",
        "Speaker A",
        Some("wasapi"),
        Some("usb-interface"),
        0,
    );
    let second = stt_profile(
        "speaker-b",
        "Speaker B",
        Some("wasapi"),
        Some("usb-interface"),
        1,
    );
    let third = stt_profile("speaker-c", "Speaker C", Some("wasapi"), Some("webcam"), 0);
    let original = ParapperConfig {
        stt_profiles: vec![first.clone(), second.clone(), third.clone()],
        ..ParapperConfig::default()
    };
    let mut reordered = original.clone();
    reordered.stt_profiles = vec![third, second, first];

    let endpoint_for = |config: &ParapperConfig, profile_id: &str| {
        profile_capture_groups(config)
            .into_iter()
            .find_map(|group| {
                group
                    .profile_ids
                    .iter()
                    .any(|id| id == profile_id)
                    .then_some(group.endpoint_id)
            })
            .expect("configured profile must belong to exactly one capture endpoint")
    };

    for profile_id in ["speaker-a", "speaker-b", "speaker-c"] {
        assert_eq!(
            endpoint_for(&original, profile_id),
            endpoint_for(&reordered, profile_id),
            "profile reorder must not change its capture endpoint identity"
        );
    }
    assert_eq!(
        endpoint_for(&original, "speaker-a"),
        endpoint_for(&original, "speaker-b"),
        "channels on the same device must share one capture endpoint"
    );
}

#[test]
fn disabled_stt_profiles_do_not_create_capture_sources() {
    let enabled = stt_profile("enabled", "Enabled", Some("wasapi"), Some("interface"), 0);
    let mut disabled = stt_profile("disabled", "Disabled", Some("wasapi"), Some("interface"), 1);
    disabled.enabled = false;
    let config = ParapperConfig {
        stt_profiles: vec![enabled, disabled],
        ..ParapperConfig::default()
    };

    assert_eq!(
        profile_capture_groups(&config),
        vec![ProfileCaptureGroup {
            endpoint_id: profile_capture_endpoint_id(Some("wasapi"), Some("interface")),
            device_host: Some("wasapi".to_owned()),
            device_id: Some("interface".to_owned()),
            profile_ids: vec!["enabled".to_owned()],
        }]
    );
}

#[test]
fn recognition_startup_fails_when_vad_model_is_missing() {
    let handle = crate::recognition::tests::tauri_test_handle();
    let config = parapper_config! {
        model_dir: Some(missing_model_dir("vad-init-failure")),
        ..ParapperConfig::default()
    };

    let err = build_recognition_startup(&handle, &config, ASR_SAMPLE_RATE, None, None)
        .err()
        .expect("missing VAD model should fail recognition startup");

    assert!(
        err.to_string().contains("VAD model not found"),
        "unexpected VAD init error: {err}"
    );
}

fn missing_model_dir(test_name: &str) -> String {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after unix epoch")
        .as_nanos();
    std::env::temp_dir()
        .join(format!(
            "parapper-missing-recognition-input-model-{test_name}-{}-{unique}",
            std::process::id()
        ))
        .to_string_lossy()
        .into_owned()
}
