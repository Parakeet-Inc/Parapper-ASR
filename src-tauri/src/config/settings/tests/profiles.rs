use super::*;

#[test]
fn lan_inputs_round_trip_alongside_a_default_microphone_without_claiming_audio_assets() {
    let audio = stt_profile("microphone", "Microphone", None, None, 0);
    let mut child = stt_profile("child", "Child", None, None, 0);
    child.input.kind = super::SttProfileInputKind::LanCaption;
    let config = ParapperConfig {
        stt_profiles: vec![audio.clone(), child.clone()],
        ..ParapperConfig::default()
    };
    config
        .validate()
        .expect("one default microphone can coexist with LAN inputs");
    let value = serde_json::to_value(&config).unwrap();
    assert!(value["stt_profiles"][0]["input"].get("kind").is_none());
    assert_eq!(value["stt_profiles"][1]["input"]["kind"], "lan_caption");
    let decoded: ParapperConfig = serde_json::from_value(value).unwrap();
    let audio_profiles = decoded.enabled_audio_stt_profiles().collect::<Vec<_>>();
    assert_eq!(audio_profiles, [&audio]);

    let receiver_only = ParapperConfig {
        stt_profiles: vec![child],
        ..config
    };
    receiver_only
        .validate()
        .expect("receiving captions needs no microphone");
    assert!(receiver_only.required_asr_models().is_empty());
    assert!(!receiver_only.has_local_audio_recognition());
}

#[test]
fn stt_profiles_round_trip_as_nested_top_level_json_without_flat_legacy_fields() {
    let config = ParapperConfig {
        stt_profiles: vec![stt_profile(
            "profile-1",
            "Profile 1",
            Some("host"),
            Some("device"),
            0,
        )],
        ..ParapperConfig::default()
    };

    let value = serde_json::to_value(&config).expect("profile config should serialize");
    assert!(value.get("stt_profiles").is_some());
    assert!(value.get("stt_profiles").unwrap()[0].get("input").is_some());
    assert_eq!(value["stt_profiles"][0]["enabled"], true);
    assert_eq!(value["stt_profiles"][0]["neo_http_enabled"], true);
    assert_eq!(value["stt_profiles"][0]["developer_http_enabled"], true);
    assert!(
        value.get("stt_profiles").unwrap()[0]
            .get("noise_cancellation")
            .unwrap()
            .get("enabled")
            .is_some()
    );
    assert!(
        value.get("stt_profiles").unwrap()[0]
            .get("asr")
            .unwrap()
            .get("language")
            .is_some()
    );
    let decoded: ParapperConfig =
        serde_json::from_value(value).expect("profile config should deserialize");
    assert_eq!(decoded.stt_profiles, config.stt_profiles);
}

#[test]
fn stt_profile_display_color_round_trips_new_palette_and_rejects_legacy_values() {
    let config = ParapperConfig {
        stt_profiles: vec![stt_profile(
            "profile-1",
            "Profile 1",
            Some("host"),
            Some("device"),
            0,
        )],
        ..ParapperConfig::default()
    };
    let mut value = serde_json::to_value(&config).expect("profile config should serialize");
    assert_eq!(value["stt_profiles"][0]["display_color"], "green");

    value["stt_profiles"][0]
        .as_object_mut()
        .expect("profile should be an object")
        .remove("display_color");
    let migrated: ParapperConfig =
        serde_json::from_value(value.clone()).expect("missing color migrates to green");
    assert_eq!(
        migrated.stt_profiles[0].display_color,
        SttProfileDisplayColor::Green
    );

    for color in [
        "green", "blue", "violet", "red", "orange", "yellow", "white",
    ] {
        value["stt_profiles"][0]["display_color"] = serde_json::json!(color);
        let parsed: ParapperConfig = serde_json::from_value(value.clone())
            .expect("every current profile color should deserialize");
        let serialized = serde_json::to_value(parsed).expect("profile config should serialize");
        assert_eq!(serialized["stt_profiles"][0]["display_color"], color);
    }

    for invalid_color in ["cyan", "pink", "not-a-profile-color"] {
        value["stt_profiles"][0]["display_color"] = serde_json::json!(invalid_color);
        assert!(serde_json::from_value::<ParapperConfig>(value.clone()).is_err());
    }
}

#[test]
fn missing_stt_profile_enabled_migrates_to_enabled() {
    let config = ParapperConfig {
        stt_profiles: vec![stt_profile("profile-1", "Profile 1", None, None, 0)],
        ..ParapperConfig::default()
    };
    let mut value = serde_json::to_value(config).expect("profile config should serialize");
    value["stt_profiles"][0]
        .as_object_mut()
        .expect("profile should be an object")
        .remove("enabled");

    let migrated: ParapperConfig =
        serde_json::from_value(value).expect("missing enabled migrates to enabled");
    assert!(migrated.stt_profiles[0].enabled);
}

#[test]
fn missing_stt_profile_developer_http_setting_migrates_to_send_enabled() {
    let config = ParapperConfig {
        stt_profiles: vec![stt_profile("profile-1", "Profile 1", None, None, 0)],
        ..ParapperConfig::default()
    };
    let mut value = serde_json::to_value(config).expect("profile config should serialize");
    value["stt_profiles"][0]
        .as_object_mut()
        .expect("profile should be an object")
        .remove("developer_http_enabled");

    let migrated: ParapperConfig = serde_json::from_value(value)
        .expect("missing Developer HTTP setting migrates to send enabled");
    assert!(migrated.stt_profiles[0].developer_http_enabled);
}

#[test]
fn missing_stt_profile_neo_http_setting_migrates_to_send_enabled() {
    let config = ParapperConfig {
        stt_profiles: vec![stt_profile("profile-1", "Profile 1", None, None, 0)],
        ..ParapperConfig::default()
    };
    let mut value = serde_json::to_value(config).expect("profile config should serialize");
    value["stt_profiles"][0]
        .as_object_mut()
        .expect("profile should be an object")
        .remove("neo_http_enabled");

    let migrated: ParapperConfig =
        serde_json::from_value(value).expect("missing NEO setting migrates to send enabled");
    assert!(migrated.stt_profiles[0].neo_http_enabled);
}

#[test]
fn stt_profile_mode_requires_at_least_one_enabled_profile() {
    let mut profile = stt_profile("profile-1", "Profile 1", None, None, 0);
    profile.enabled = false;
    let config = ParapperConfig {
        stt_profiles: vec![profile],
        ..ParapperConfig::default()
    };

    assert!(
        config
            .validate()
            .expect_err("profile mode must not allow every profile to be disabled")
            .to_string()
            .contains("at least one enabled STT profile")
    );
}

#[test]
fn legacy_flat_config_keeps_empty_stt_profiles_and_does_not_emit_profile_schema() {
    let config = ParapperConfig::default().normalized();
    assert!(config.stt_profiles.is_empty());
    config.validate().expect("legacy config remains valid");
    let value = serde_json::to_value(config).expect("legacy config should serialize");
    assert!(value.get("stt_profiles").is_none());
}

#[test]
fn stt_profile_mode_rejects_mixing_with_legacy_explicit_capture() {
    let mut config = ParapperConfig::default();
    config.input.capture_endpoint = Some(CaptureEndpointConfig {
        id: "endpoint".to_owned(),
        device_host: "host".to_owned(),
        device_id: "device".to_owned(),
        device_name: None,
    });
    config.stt_profiles = vec![stt_profile(
        "profile-1",
        "Profile 1",
        Some("host"),
        Some("device"),
        0,
    )];

    let error = config
        .validate()
        .expect_err("new profile mode must not mix with explicit capture");
    assert!(
        error
            .to_string()
            .contains("stt_profiles cannot be mixed with explicit capture")
    );
}

#[test]
fn stt_profile_mode_rejects_websocket_input_until_profile_sessions_are_supported() {
    let mut config = ParapperConfig {
        stt_profiles: vec![stt_profile("profile-1", "Profile 1", None, None, 0)],
        ..ParapperConfig::default()
    };
    config.input.source_kind = InputSourceKind::WebSocket;

    let error = config
        .validate()
        .expect_err("profile mode must not be shadowed by WebSocket input startup");
    assert!(
        error
            .to_string()
            .contains("stt_profiles require desktop audio input")
    );
}

#[test]
fn multiple_stt_profiles_route_developer_http_and_neo_by_source_profile() {
    let mut config = ParapperConfig {
        stt_profiles: vec![
            stt_profile(
                "profile-1",
                "Profile 1",
                Some("host-a"),
                Some("device-a"),
                0,
            ),
            stt_profile(
                "profile-2",
                "Profile 2",
                Some("host-b"),
                Some("device-b"),
                0,
            ),
        ],
        ..ParapperConfig::default()
    };
    config.streaming_recognition.enabled = true;
    config.streaming_recognition.mode = DeveloperConnectionMode::Http;
    config.stt_profiles[1].developer_http_enabled = false;
    config.stt_profiles[0].neo_http_enabled = false;

    config
        .validate()
        .expect("global destinations must accept multiple STT profiles");
    assert!(config.developer_http_enabled_for_source("profile-1"));
    assert!(!config.developer_http_enabled_for_source("profile-2"));
    assert!(config.developer_http_enabled_for_source("unknown-source"));
    assert!(!config.neo_http_enabled_for_source("profile-1"));
    assert!(config.neo_http_enabled_for_source("profile-2"));
    assert!(config.neo_http_enabled_for_source("unknown-source"));
}

#[test]
fn multiple_stt_profiles_accept_source_aware_http_delivery_after_legacy_migration() {
    let mut first = stt_profile("profile-1", "Profile 1", Some("host"), Some("device"), 0);
    first.delivery_profile_id = Some("legacy-default".to_owned());
    let mut second = stt_profile("profile-2", "Profile 2", Some("host"), Some("device"), 1);
    second.delivery_profile_id = Some("legacy-default".to_owned());
    let config = ParapperConfig {
        stt_profiles: vec![first, second],
        delivery_profiles: vec![DeliveryProfileConfig {
            id: "legacy-default".to_owned(),
            gui_enabled: true,
            translation_mapping_ids: Vec::new(),
            speech_mapping_ids: Vec::new(),
            http_profile_ids: vec!["legacy-developer-http".to_owned()],
            neo_text_enabled: true,
        }],
        http_delivery_profiles: vec![HttpDeliveryProfileConfig {
            id: "legacy-developer-http".to_owned(),
            url: "http://127.0.0.1:15522/api/events".to_owned(),
            payload_format: HttpPayloadFormat::TextEventV1,
            artifact_kinds: vec![HttpArtifactKind::Recognition],
            send_timing: NeoSendTiming::Interim,
        }],
        ..ParapperConfig::default()
    };

    config
        .validate()
        .expect("source-aware HTTP delivery must support multiple STT profiles");
    for profile_id in ["profile-1", "profile-2"] {
        let route = config
            .resolved_delivery_route_for_stt_profile(profile_id)
            .expect("each STT profile must resolve the migrated HTTP route");
        assert_eq!(route.profile_id, "legacy-default");
        assert_eq!(route.http_profiles, config.http_delivery_profiles);
    }
}

#[test]
fn microphone_gain_defaults_to_unity_and_preserves_old_percent_settings() {
    for (wire, gain_db, muted) in [
        (serde_json::json!({}), 0.0, false),
        (serde_json::json!({"volume_percent": 50}), -6.0, false),
        (serde_json::json!({"volume_percent": 1}), -30.0, false),
        (serde_json::json!({"volume_percent": 4}), -28.0, false),
        (
            serde_json::json!({"volume_percent": 0, "muted": true}),
            -40.0,
            true,
        ),
        (serde_json::json!({"volume_db": -6.25}), -6.25, false),
        (serde_json::json!({"volume_percent": 0}), -40.0, false),
        (serde_json::json!({"volume_db": -40.0}), -40.0, false),
        (
            serde_json::json!({"volume_db": 20.0, "volume_percent": 0}),
            20.0,
            false,
        ),
    ] {
        let mut profile = stt_profile("mic", "Mic", None, None, 0);
        profile.input = serde_json::from_value(wire.clone()).unwrap();
        let config = ParapperConfig {
            stt_profiles: vec![profile],
            ..ParapperConfig::default()
        };
        let runtime = config.config_for_stt_profile("mic").unwrap();
        assert!((runtime.input.volume_db - gain_db).abs() < 0.01, "{wire}");
        assert_eq!(runtime.input.muted, muted, "{wire}");
        let saved = serde_json::to_value(&config.stt_profiles[0].input).unwrap();
        assert!(saved.get("volume_percent").is_none());
        assert!((saved["volume_db"].as_f64().unwrap() - f64::from(gain_db)).abs() < 0.01);
    }
}

#[test]
fn stt_profile_resolution_isolated_from_global_flat_config_and_converts_volume() {
    let mut config = ParapperConfig::default();
    config.input.volume_db = 6.0;
    let mut first = stt_profile(
        "profile-1",
        "Profile 1",
        Some("host-a"),
        Some("device-a"),
        0,
    );
    first.input.volume_db = -6.0206;
    let mut second = stt_profile(
        "profile-2",
        "Profile 2",
        Some("host-b"),
        Some("device-b"),
        1,
    );
    second.input.volume_db = -12.0412;
    second.input.muted = true;
    second.segmentation.vad_threshold = 0.9;
    second.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
    let second_model = second.asr.model;
    config.stt_profiles = vec![first, second];

    let resolved = config
        .resolved_stt_profile("profile-2")
        .expect("profile should resolve");
    assert_eq!(resolved.name, "Profile 2");
    let source_config = config
        .config_for_stt_profile("profile-2")
        .expect("profile config should resolve");
    assert_eq!(source_config.input.device_host.as_deref(), Some("host-b"));
    assert_eq!(source_config.input.device_id.as_deref(), Some("device-b"));
    assert!(source_config.input.muted);
    assert!((source_config.input.volume_db - (-12.0412)).abs() < 0.01);
    assert!((source_config.segmentation.vad_threshold - 0.9).abs() < f32::EPSILON);
    assert_eq!(source_config.asr.model, second_model);
    assert!((config.input.volume_db - 6.0).abs() < f32::EPSILON);
}

#[test]
fn deleting_a_mapping_input_keeps_the_rules_unassigned_on_reload() {
    use crate::config::MappingInput;

    let settings = serde_json::json!({
        "translation_mappings": [{
            "id": "mt", "input_source": {"kind":"profile", "id":"removed"},
            "source_lang":"ja", "target_lang":"en"
        }],
        "speech_mappings": [{
            "id": "tts", "input_source": {"kind":"profile", "id":"removed"},
            "source_kind":"recognition", "talker":"voice", "volume":0
        }]
    });
    let mut config: ParapperConfig = serde_json::from_value(settings).unwrap();
    config.stt_profiles = vec![stt_profile("kept", "Kept", None, None, 0)];
    let saved = serde_json::to_value(config.normalized()).unwrap();
    let mut reloaded: ParapperConfig = serde_json::from_value(saved).unwrap();
    reloaded
        .stt_profiles
        .push(stt_profile("removed", "New mic", None, None, 0));
    let reloaded = reloaded.normalized();
    let mt = &reloaded.translation.mappings[0];
    let tts = &reloaded.speech.mappings[0];
    assert_eq!(
        (&mt.id, &mt.input_source),
        (&"mt".to_owned(), &MappingInput::Unassigned)
    );
    assert_eq!(
        (&tts.talker, &tts.input_source),
        (&"voice".to_owned(), &MappingInput::Unassigned)
    );
}

#[test]
fn stt_profiles_can_share_a_physical_or_default_input_channel() {
    for (host, device) in [(Some("host"), Some("device")), (None, None)] {
        let first = stt_profile("a", "A", host, device, 0);
        let mut second = stt_profile("b", "B", host, device, 0);
        second.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
        let config = ParapperConfig {
            stt_profiles: vec![first, second],
            ..ParapperConfig::default()
        };
        config
            .validate()
            .expect("profiles can share an input channel");
        let a = config.config_for_stt_profile("a").unwrap();
        let b = config.config_for_stt_profile("b").unwrap();
        assert_ne!(a.asr.model, b.asr.model);
        assert_eq!(a.input.device_id, b.input.device_id);
    }
}

#[test]
fn stt_profile_validation_rejects_duplicate_ids_names_and_invalid_volume() {
    let duplicate_id = ParapperConfig {
        stt_profiles: vec![
            stt_profile("same", "A", Some("host-a"), Some("device-a"), 0),
            stt_profile("same", "B", Some("host-b"), Some("device-b"), 1),
        ],
        ..ParapperConfig::default()
    };
    let duplicate_id_error = duplicate_id
        .validate()
        .expect_err("duplicate profile id must fail");
    assert!(
        duplicate_id_error
            .to_string()
            .contains("STT profile ids must be unique")
    );

    let duplicate_name = ParapperConfig {
        stt_profiles: vec![
            stt_profile("one", "Same", Some("host-a"), Some("device-a"), 0),
            stt_profile("two", "Same", Some("host-b"), Some("device-b"), 1),
        ],
        ..ParapperConfig::default()
    };
    let duplicate_name_error = duplicate_name
        .validate()
        .expect_err("duplicate profile name must fail");
    assert!(
        duplicate_name_error
            .to_string()
            .contains("STT profile names must be unique")
    );

    let mut invalid_volume_profile = stt_profile("one", "One", Some("host"), Some("device"), 0);
    invalid_volume_profile.input.volume_db = 21.0;
    let invalid_volume = ParapperConfig {
        stt_profiles: vec![invalid_volume_profile],
        ..ParapperConfig::default()
    };
    let invalid_volume_error = invalid_volume
        .validate()
        .expect_err("volume over +20 dB must fail");
    assert!(
        invalid_volume_error
            .to_string()
            .contains("volume must be between -40 and +20 dB")
    );
}

#[test]
fn default_device_profiles_reject_nonzero_channels() {
    let config = ParapperConfig {
        stt_profiles: vec![stt_profile("one", "One", None, None, 1)],
        ..ParapperConfig::default()
    };
    let error = config.validate().expect_err("OS default uses channel zero");
    assert!(error.to_string().contains("must use channel index 0"));
}

#[test]
fn second_stt_profile_uses_added_shared_translation_and_tts_rules_and_allows_their_removal() {
    let mut first = stt_profile("first", "First", Some("host"), Some("device"), 0);
    first.delivery_profile_id = Some("shared".to_owned());
    let mut second = stt_profile("second", "Second", Some("host"), Some("device"), 1);
    second.delivery_profile_id = Some("shared".to_owned());
    second.neo_http_enabled = false;
    second.developer_http_enabled = false;
    let mut config = ParapperConfig {
        stt_profiles: vec![first, second],
        delivery_profiles: vec![DeliveryProfileConfig {
            id: "shared".to_owned(),
            gui_enabled: true,
            translation_mapping_ids: vec!["old-translation".to_owned()],
            speech_mapping_ids: vec!["old-speech".to_owned()],
            http_profile_ids: Vec::new(),
            neo_text_enabled: true,
        }],
        ..ParapperConfig::default()
    };
    config.translation.mappings = serde_json::from_value(serde_json::json!([
            {"id": "old-translation", "source_asr_model": null, "backend": "local", "source_lang": "ja", "target_lang": "en"},
            {"id": "added-translation", "source_asr_model": null, "backend": "local", "source_lang": "en", "target_lang": "ja"}
        ])).expect("translation rules");
    config.speech.mappings = serde_json::from_value(serde_json::json!([
            {"id": "old-speech", "source_kind": "recognition", "backend": "ync", "talker": "voice", "volume": 1.0},
            {"id": "added-speech", "source_kind": "translation", "backend": "ync", "talker": "voice", "target_lang": "en", "volume": 1.0}
        ])).expect("speech rules");

    // Existing saved routes predate rules added in the common settings UI.
    // Removing a rule must also work before config normalization on save.
    for remove_old_rules in [false, true] {
        if remove_old_rules {
            config.translation.mappings.remove(0);
            config.speech.mappings.remove(0);
        }
        config
            .validate()
            .expect("shared rule edits must remain valid");
        for id in ["first", "second"] {
            let expected = super::DeliveryRouteSnapshot {
                profile_id: "shared".to_owned(),
                neo_text_enabled: true,
                ..config.legacy_delivery_route()
            };
            assert_eq!(
                config.resolved_delivery_route_for_stt_profile(id).unwrap(),
                expected
            );
        }
        assert!(config.neo_http_enabled_for_source("first"));
        assert!(!config.neo_http_enabled_for_source("second"));
        assert!(config.developer_http_enabled_for_source("first"));
        assert!(!config.developer_http_enabled_for_source("second"));
        let mut expected_profile = config.delivery_profiles[0].clone();
        expected_profile.translation_mapping_ids =
            config.legacy_delivery_route().translation_mapping_ids;
        expected_profile.speech_mapping_ids = config.legacy_delivery_route().speech_mapping_ids;
        assert_eq!(
            config.clone().normalized().delivery_profiles,
            vec![expected_profile]
        );
    }
}

#[test]
fn stt_profile_delivery_route_requires_an_existing_profile_and_preserves_legacy_fallback() {
    let mut config = ParapperConfig::default();
    let mut profile = stt_profile("one", "One", None, None, 0);
    profile.delivery_profile_id = Some("missing".to_owned());
    config.stt_profiles = vec![profile];
    let error = config
        .validate()
        .expect_err("unknown delivery profile must fail closed");
    assert!(
        error
            .to_string()
            .contains("references unknown delivery profile")
    );

    let valid = ParapperConfig {
        stt_profiles: vec![stt_profile("one", "One", None, None, 0)],
        ..ParapperConfig::default()
    };
    let route = valid
        .resolved_delivery_route_for_stt_profile("one")
        .expect("profile without delivery route should use legacy outputs");
    assert_eq!(route.profile_id, "legacy-default");
}

#[test]
fn stt_profile_nested_settings_use_the_same_normalization_rules_as_flat_settings() {
    let mut profile = stt_profile(" profile-1 ", "  Profile 1 ", None, None, 0);
    profile.segmentation.vad_interval_ms = 999;
    profile.segmentation.segment_start_speech_ms = 1;
    profile.turn.interim_result_silence_ms = 1;
    profile.turn.check_silence_ms = 1;
    profile.turn.namo_confidence_threshold = 2.0;
    profile.turn.namo_context_max_tokens = 999;
    profile.asr.language = AsrLanguage::Japanese;
    profile.asr.model = AsrModel::NemotronSpeechStreamingEn0_6BInt8;
    let normalized = ParapperConfig {
        stt_profiles: vec![profile],
        ..ParapperConfig::default()
    }
    .normalized();
    let profile = &normalized.stt_profiles[0];
    assert_eq!(profile.id, "profile-1");
    assert_eq!(profile.name, "Profile 1");
    assert_eq!(profile.segmentation.vad_interval_ms, 32);
    assert_eq!(profile.segmentation.segment_start_speech_ms, 32);
    assert_eq!(profile.turn.interim_result_silence_ms, 32);
    assert_eq!(profile.turn.check_silence_ms, 32);
    assert!((profile.turn.namo_confidence_threshold - 1.0).abs() < f32::EPSILON);
    assert_eq!(profile.turn.namo_context_max_tokens, 512);
    assert_eq!(profile.asr.model, AsrModel::ReazonSpeechK2V2);
}

#[test]
fn required_asr_models_union_all_stt_profiles() {
    let mut config = ParapperConfig::default();
    let mut first = stt_profile("one", "One", None, None, 0);
    first.asr.model = AsrModel::ReazonSpeechK2V2;
    first.asr.enabled_models = vec![first.asr.model];
    let mut second = stt_profile("two", "Two", Some("host"), Some("device"), 1);
    second.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
    second.asr.enabled_models = vec![second.asr.model];
    config.stt_profiles = vec![first, second];

    assert_eq!(
        config.required_asr_models(),
        vec![
            AsrModel::ReazonSpeechK2V2,
            AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8,
        ]
    );
}

#[test]
fn monolingual_stt_profile_requires_only_its_selected_models() {
    let mut profile = stt_profile("japanese", "Japanese", None, None, 0);
    profile.asr.model = AsrModel::ReazonSpeechK2V2;
    profile.asr.interim_model = None;
    profile.asr.multilingual_enabled = false;
    profile.asr.enabled_models = vec![
        AsrModel::ReazonSpeechK2V2,
        AsrModel::NemoParakeetTdt0_6BV2Int8,
    ];
    profile.turn.detector = TurnDetector::Namo;
    let config = ParapperConfig {
        stt_profiles: vec![profile],
        ..ParapperConfig::default()
    };

    assert_eq!(
        config.required_asr_models(),
        vec![AsrModel::ReazonSpeechK2V2]
    );
    assert_eq!(
        config.required_namo_turn_detector_languages(),
        vec![AsrLanguage::Japanese]
    );
}

#[test]
fn required_asr_models_exclude_disabled_stt_profiles() {
    let mut config = ParapperConfig::default();
    let mut enabled = stt_profile("enabled", "Enabled", None, None, 0);
    enabled.asr.model = AsrModel::ReazonSpeechK2V2;
    enabled.asr.enabled_models = vec![enabled.asr.model];
    let mut disabled = stt_profile("disabled", "Disabled", Some("host"), Some("device"), 1);
    disabled.enabled = false;
    disabled.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
    disabled.asr.enabled_models = vec![disabled.asr.model];
    config.stt_profiles = vec![enabled, disabled];

    assert_eq!(
        config.required_asr_models(),
        vec![AsrModel::ReazonSpeechK2V2]
    );
}
