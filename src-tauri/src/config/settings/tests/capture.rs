use super::*;

#[test]
fn explicit_capture_endpoint_and_sources_round_trip_without_legacy_fields() {
    let mut config = ParapperConfig::default();
    config.input.capture_endpoint = Some(CaptureEndpointConfig {
        id: "  interface-1  ".to_string(),
        device_host: "  wasapi  ".to_string(),
        device_id: "  mic-1  ".to_string(),
        device_name: Some("  Ｍｉｃ　Ａ  ".to_string()),
    });
    config.input.recognition_sources = vec![RecognitionSourceConfig {
        source_id: "  channel-1  ".to_string(),
        speaker_label: "  Ａさん  ".to_string(),
        capture_endpoint_id: "  interface-1  ".to_string(),
        channel_index: 0,
        asr_route_policy: None,
        delivery_profile_id: None,
    }];

    let normalized = config.normalized();
    normalized
        .validate()
        .expect("explicit capture config should validate");
    assert_eq!(
        normalized.input.capture_endpoint.as_ref().unwrap().id,
        "interface-1"
    );
    assert_eq!(
        normalized
            .input
            .capture_endpoint
            .as_ref()
            .unwrap()
            .device_name,
        Some("Mic A".to_string())
    );
    assert_eq!(
        normalized.input.recognition_sources[0].speaker_label,
        "Aさん"
    );

    let value = serde_json::to_value(&normalized).expect("explicit config should serialize");
    assert!(value.get("capture_endpoint").is_some());
    assert!(value.get("recognition_sources").is_some());
    assert_eq!(value["input_device_id"], serde_json::Value::Null);
    let restored = serde_json::from_value::<ParapperConfig>(value)
        .expect("explicit config should deserialize")
        .normalized();
    assert_eq!(restored, normalized);
}

#[test]
fn explicit_capture_validation_rejects_invalid_shapes_without_repairing_to_legacy() {
    for name in [
        "endpoint id is empty",
        "device host is empty",
        "device id is empty",
        "device name is empty",
        "source id is empty",
        "speaker label is empty",
        "source endpoint id is empty",
        "endpoint reference differs",
        "source ids are duplicated",
        "channel indexes are duplicated",
        "explicit websocket is unsupported",
    ] {
        let mut config = explicit_capture_config();
        let expected_error = match name {
            "endpoint id is empty" => {
                config.input.capture_endpoint.as_mut().unwrap().id = "  ".to_string();
                "capture endpoint id must not be empty"
            }
            "device host is empty" => {
                config.input.capture_endpoint.as_mut().unwrap().device_host = "  ".to_string();
                "capture endpoint device host must not be empty"
            }
            "device id is empty" => {
                config.input.capture_endpoint.as_mut().unwrap().device_id = "  ".to_string();
                "capture endpoint device id must not be empty"
            }
            "device name is empty" => {
                config.input.capture_endpoint.as_mut().unwrap().device_name =
                    Some("  ".to_string());
                "capture endpoint device name must not be empty"
            }
            "source id is empty" => {
                config.input.recognition_sources[0].source_id = "  ".to_string();
                "recognition source id must not be empty"
            }
            "speaker label is empty" => {
                config.input.recognition_sources[0].speaker_label = "  ".to_string();
                "recognition source speaker label must not be empty"
            }
            "source endpoint id is empty" => {
                config.input.recognition_sources[0].capture_endpoint_id = "  ".to_string();
                "recognition source capture endpoint id must not be empty"
            }
            "endpoint reference differs" => {
                config.input.recognition_sources[0].capture_endpoint_id = "other".to_string();
                "recognition source capture endpoint id does not match capture endpoint"
            }
            "source ids are duplicated" => {
                config
                    .input
                    .recognition_sources
                    .push(RecognitionSourceConfig {
                        source_id: "channel-1".to_string(),
                        speaker_label: "B".to_string(),
                        capture_endpoint_id: "interface-1".to_string(),
                        channel_index: 1,
                        asr_route_policy: None,
                        delivery_profile_id: None,
                    });
                "recognition source ids must be unique"
            }
            "channel indexes are duplicated" => {
                config
                    .input
                    .recognition_sources
                    .push(RecognitionSourceConfig {
                        source_id: "channel-2".to_string(),
                        speaker_label: "B".to_string(),
                        capture_endpoint_id: "interface-1".to_string(),
                        channel_index: 0,
                        asr_route_policy: None,
                        delivery_profile_id: None,
                    });
                "recognition source channel indexes must be unique"
            }
            "explicit websocket is unsupported" => {
                config.input.source_kind = InputSourceKind::WebSocket;
                "explicit capture endpoints do not support WebSocket input yet"
            }
            _ => unreachable!(),
        };
        let normalized = config.normalized();
        assert_eq!(
            normalized.validate().unwrap_err().to_string(),
            expected_error,
            "case={name}"
        );
        assert!(
            normalized.input.capture_endpoint.is_some(),
            "invalid explicit config must not silently become legacy: case={name}"
        );
    }
}

#[test]
fn explicit_and_legacy_input_fields_cannot_be_mixed() {
    let mut config = explicit_capture_config();
    config.input.device_id = Some("legacy-device".to_string());
    assert_eq!(
        config.validate().unwrap_err().to_string(),
        "explicit capture_endpoint cannot be mixed with legacy input device fields"
    );
}

#[test]
fn endpoint_only_and_sources_only_are_rejected_with_stable_errors() {
    let mut endpoint_only = explicit_capture_config();
    endpoint_only.input.recognition_sources.clear();
    assert_eq!(
        endpoint_only.validate().unwrap_err().to_string(),
        "explicit capture_endpoint requires recognition_sources"
    );

    let mut sources_only = explicit_capture_config();
    sources_only.input.capture_endpoint = None;
    assert_eq!(
        sources_only.validate().unwrap_err().to_string(),
        "recognition_sources require an explicit capture_endpoint"
    );
}

#[test]
fn legacy_flat_config_without_new_fields_remains_legacy_and_flat() {
    let config = serde_json::from_str::<ParapperConfig>(
        r#"{"input_device_host":"wasapi","input_device_id":"mic-1"}"#,
    )
    .expect("legacy config should deserialize")
    .normalized();

    config.validate().expect("legacy config should validate");
    assert!(config.input.capture_endpoint.is_none());
    assert!(config.input.recognition_sources.is_empty());
    let value = serde_json::to_value(config).expect("legacy config should serialize");
    assert!(value.get("capture_endpoint").is_none());
    assert!(value.get("recognition_sources").is_none());
    assert_eq!(value["input_device_host"], "wasapi");
}
