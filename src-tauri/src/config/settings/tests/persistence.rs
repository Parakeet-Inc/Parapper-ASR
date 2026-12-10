use super::*;

#[test]
fn saved_nemotron_interim_and_runtime_profiles_keep_their_selected_latency() {
    let raw = serde_json::json!({
        "asr_model": "nemotron_speech_streaming_en_0_6b_160ms_int8",
        "enabled_asr_models": ["reazonspeech_k2_v2", "nemotron_3_5_asr_streaming_0_6b_1120ms_int8"],
        "interim_asr_model": "nemotron_3_5_asr_streaming_0_6b_1120ms_int8",
        "translation_mappings": [{
            "id": "translation",
            "source_asr_model": "nemotron_ja_320ms_local",
            "source_lang": "ja",
            "target_lang": "en"
        }],
        "speech_mappings": [{
            "id": "speech",
            "source_kind": "recognition",
            "source_asr_model": "nemotron_speech_streaming_en_0_6b_560ms_int8",
            "talker": "voice",
            "volume": 1.0
        }],
        "runtime_profiles": [
            {"id": "short", "model": "nemotron_ja_80ms_local"},
            {"id": "long", "model": "nemotron_ja_560ms_local"}
        ]
    });
    let config: ParapperConfig = serde_json::from_value(raw).unwrap();
    let saved = serde_json::to_value(config).unwrap();
    assert_eq!(saved["asr_model"], "nemotron_speech_streaming_en_0_6b_int8");
    assert_eq!(
        saved["enabled_asr_models"],
        serde_json::json!(["reazonspeech_k2_v2", "nemotron_3_5_asr_streaming_0_6b_int8"])
    );
    for key in ["translation_mappings", "speech_mappings"] {
        assert_eq!(
            saved[key][0]["input_source"],
            serde_json::json!({"kind": "unassigned"})
        );
        assert!(saved[key][0].get("source_asr_model").is_none());
    }
    assert_eq!(
        saved["interim_asr_model"],
        serde_json::json!({
            "model": "nemotron_3_5_asr_streaming_0_6b_int8", "params": {"latency_ms": 1120}
        })
    );
    assert_eq!(
        saved["asr_runtime_profiles"],
        serde_json::json!([
            {"id": "short", "model": "nemotron_ja_local", "params": {"latency_ms": 80}},
            {"id": "long", "model": "nemotron_ja_local", "params": {"latency_ms": 560}}
        ])
    );
    let restored: ParapperConfig = serde_json::from_value(saved.clone()).unwrap();
    assert_eq!(serde_json::to_value(restored).unwrap(), saved);
}

#[test]
fn legacy_enabled_noise_cancellation_without_target_keeps_vad_and_asr_processing() {
    let config = serde_json::from_str::<ParapperConfig>(
        r#"{
                "noise_cancellation_enabled": true,
                "noise_cancellation_model": "ul_unas"
            }"#,
    )
    .expect("legacy noise cancellation config should deserialize");

    assert!(config.noise_cancellation.enabled);
    assert_eq!(
        config.noise_cancellation.target,
        NoiseCancellationTarget::VadAndAsr
    );
}

#[test]
fn save_keeps_flat_config_file_shape() {
    let path = temporary_config_path("flat-shape");
    let mut config = ParapperConfig::default();
    config.neo.http_port = 16620;
    config.input.device_name = Some("Desk Mic".to_string());
    config.asr.language = AsrLanguage::English;
    config.asr.model = AsrModel::NemoParakeetTdt0_6BV2Int8;
    config.translation.enabled = true;
    config.turn.detector = TurnDetector::Namo;
    config.noise_cancellation.enabled = true;

    config
        .save(&path)
        .expect("flat config test should write config");
    let content = fs::read_to_string(&path).expect("flat config test should read config");
    let value = serde_json::from_str::<serde_json::Value>(&content).expect("saved config is json");
    let object = value.as_object().expect("saved config should be an object");

    for nested_key in [
        "neo",
        "input",
        "streaming_recognition",
        "asr",
        "translation",
        "speech",
        "models",
        "segmentation",
        "turn",
        "noise_cancellation",
        "vrc",
        "debug",
    ] {
        assert!(
            !object.contains_key(nested_key),
            "config file should not contain nested {nested_key} object"
        );
    }
    assert_eq!(object["neo_http_port"], serde_json::json!(16620));
    assert_eq!(object["input_device_name"], serde_json::json!("Desk Mic"));
    assert_eq!(
        object["input_source_kind"],
        serde_json::json!("desktop_audio")
    );
    assert_eq!(
        object["streaming_recognition_enabled"],
        serde_json::json!(false)
    );
    assert_eq!(object["asr_language"], serde_json::json!("english"));
    assert_eq!(
        object["asr_model"],
        serde_json::json!("nemo_parakeet_tdt_0_6b_v2_int8")
    );
    assert_eq!(object["translation_enabled"], serde_json::json!(true));
    assert!(!object.contains_key("translation_local_server_mode"));
    assert_eq!(object["ync_plugin_port"], serde_json::json!(8080));
    assert!(!object.contains_key("translation_plugin_http_port"));
    assert_eq!(
        object["translation_local_server_port"],
        serde_json::json!(18081)
    );
    assert_eq!(
        object["translation_local_server_model"],
        serde_json::json!("lfm2_q4")
    );
    assert_eq!(object["turn_detector"], serde_json::json!("namo"));
    assert_eq!(
        object["noise_cancellation_enabled"],
        serde_json::json!(true)
    );
    assert_eq!(
        object["noise_cancellation_target"],
        serde_json::json!("vad_only")
    );
    let _ = fs::remove_file(path);
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the compatibility fixture intentionally lists the complete legacy flat shape"
)]
fn flat_config_file_shape_loads_into_grouped_runtime_config() {
    let config = serde_json::from_str::<ParapperConfig>(
        r#"{
                "neo_http_enabled": false,
                "neo_http_port": 16620,
                "neo_send_timing": "final",
                "input_device_id": "mic-1",
                "input_device_host": "wasapi",
                "input_device_name": "Desk Mic",
                "input_volume_db": 4.5,
                "asr_language": "english",
                "asr_model": "nemo_parakeet_tdt_0_6b_v2_int8",
                "asr_precision": "int8",
                "asr_num_threads": 2,
                "asr_normalize_input_audio": false,
                "multilingual_asr_enabled": true,
                "enabled_asr_models": [
                    "nemo_parakeet_tdt_0_6b_v2_int8",
                    "reazonspeech_k2_v2"
                ],
                "translation_enabled": true,
                "translation_plugin_http_port": 18080,
                "translation_local_server_mode": "on",
                "translation_local_server_port": 18081,
                "translation_local_server_model": "cat_translate_0_8b_q4_k_quant",
                "translation_send_timing": "interim",
                "translation_mappings": [{
                    "id": "translate-en",
                    "source_asr_model": "nemo_parakeet_tdt_0_6b_v2_int8",
                    "target_lang": "ja_JP"
                }],
                "speech_mappings": [],
                "model_dir": "models",
                "vad_threshold": 0.6,
                "vad_interval_ms": 32,
                "segment_start_speech_ms": 128,
                "turn_detector": "namo",
                "interim_result_enabled": false,
                "interim_result_silence_ms": 128,
                "turn_check_silence_ms": 640,
                "namo_turn_confidence_threshold": 0.7,
                "namo_context_max_tokens": 128,
                "turn_rerecognize_full_on_complete": true,
                "noise_cancellation_enabled": true,
                "noise_cancellation_model": "ul_unas",
                "vrc_osc_micmute": true,
                "debug_asr_audio_playback": true,
                "recognition_log_limit": 100,
                "debug_audio_log_limit": 5
            }"#,
    )
    .expect("flat config json should deserialize")
    .normalized();

    assert!(!config.neo.http_enabled);
    assert_eq!(config.neo.http_port, 16620);
    assert_eq!(config.neo.send_timing, NeoSendTiming::Final);
    assert_eq!(config.input.device_id.as_deref(), Some("mic-1"));
    assert_eq!(config.input.device_host.as_deref(), Some("wasapi"));
    assert_eq!(config.input.device_name.as_deref(), Some("Desk Mic"));
    assert!((config.input.volume_db - 4.5).abs() < f32::EPSILON);
    assert_eq!(config.asr.language, AsrLanguage::English);
    assert_eq!(config.asr.model, AsrModel::NemoParakeetTdt0_6BV2Int8);
    assert_eq!(config.asr.precision, AsrPrecision::Int8);
    assert_eq!(config.asr.num_threads, 2);
    assert!(!config.asr.normalize_input_audio);
    assert!(config.asr.multilingual_enabled);
    assert_eq!(
        config.asr.enabled_models,
        vec![
            AsrModel::ReazonSpeechK2V2,
            AsrModel::NemoParakeetTdt0_6BV2Int8
        ]
    );
    assert!(config.translation.enabled);
    assert_eq!(config.translation.ync_plugin_port, 18080);
    assert_eq!(config.translation.local_server_port, 18081);
    assert_eq!(
        config.translation.local_server_model,
        LocalTranslationModel::CatTranslate0_8BQ4KQuant
    );
    assert_eq!(config.translation.send_timing, NeoSendTiming::Interim);
    assert_eq!(config.translation.mappings[0].id, "translate-en");
    assert_eq!(
        config.translation.mappings[0].backend,
        TranslationBackend::Ync
    );
    assert_eq!(
        config.translation.mappings[0].source_lang,
        TranslationLanguage::En
    );
    assert_eq!(
        config.translation.mappings[0].target_lang,
        TranslationLanguage::Ja
    );
    assert_eq!(config.models.dir.as_deref(), Some("models"));
    assert!((config.segmentation.vad_threshold - 0.6).abs() < f32::EPSILON);
    assert_eq!(config.segmentation.segment_start_speech_ms, 128);
    assert_eq!(config.turn.detector, TurnDetector::Namo);
    assert!(!config.turn.interim_result_enabled);
    assert_eq!(config.turn.check_silence_ms, 640);
    assert!(config.turn.rerecognize_full_on_complete);
    assert!(config.noise_cancellation.enabled);
    assert_eq!(
        config.noise_cancellation.target,
        NoiseCancellationTarget::VadAndAsr,
        "legacy files without an application target must preserve the old shared NC stream"
    );
    #[cfg(not(target_os = "macos"))]
    assert!(config.vrc.osc_micmute);
    #[cfg(target_os = "macos")]
    assert!(!config.vrc.osc_micmute);
    assert!(config.debug.asr_audio_playback);
    assert_eq!(config.debug.recognition_log_limit, Some(100));
    assert_eq!(config.debug.debug_audio_log_limit, Some(5));
}

#[test]
fn namo_turn_detector_value_loads_from_canonical_storage_value() {
    let config = serde_json::from_str::<ParapperConfig>(r#"{ "turn_detector": "namo" }"#)
        .expect("namo turn detector should deserialize")
        .normalized();

    assert_eq!(config.turn.detector, TurnDetector::Namo);
}

#[test]
fn legacy_beam_search_setting_migrates_to_accurate_and_is_not_saved_again() {
    let legacy = serde_json::from_str::<ParapperConfig>(
        r#"{ "asr_model": "reazonspeech_k2_v2", "asr_beam_search_enabled": true }"#,
    )
    .expect("legacy config should deserialize")
    .normalized();

    assert_eq!(legacy.asr.mode, AsrMode::Accurate);
    let persisted = serde_json::to_value(&legacy).expect("config should serialize");
    assert_eq!(persisted["asr_mode"], serde_json::json!("accurate"));
    assert!(
        persisted.get("asr_beam_search_enabled").is_none(),
        "new saves must not resurrect the deprecated setting"
    );
}

#[test]
fn explicit_asr_mode_wins_when_a_legacy_beam_setting_is_also_present() {
    let config = serde_json::from_str::<ParapperConfig>(
        r#"{
                "asr_model": "reazonspeech_k2_v2",
                "asr_mode": "fast",
                "asr_beam_search_enabled": true
            }"#,
    )
    .expect("mixed-version config should deserialize")
    .normalized();

    assert_eq!(config.asr.mode, AsrMode::Fast);
}

#[test]
fn asr_mode_serializes_with_fast_and_accurate_wire_values() {
    let mut config = ParapperConfig::default();
    assert_eq!(
        serde_json::to_value(&config).expect("default should serialize")["asr_mode"],
        serde_json::json!("fast")
    );

    config.asr.mode = AsrMode::Accurate;
    assert_eq!(
        serde_json::to_value(&config).expect("accurate should serialize")["asr_mode"],
        serde_json::json!("accurate")
    );
}

#[test]
fn namo_turn_detector_serializes_with_canonical_storage_value() {
    let mut config = ParapperConfig::default();
    config.turn.detector = TurnDetector::Namo;
    let value = serde_json::to_value(config).expect("config should serialize");

    assert_eq!(value["turn_detector"], serde_json::json!("namo"));
}

#[test]
fn load_invalid_legacy_config_falls_back_to_default() {
    let path = temporary_config_path("legacy-config");
    fs::write(
        &path,
        r#"{
                "asr_model": "removed_asr_model",
                "neo_http_port": 12345
            }"#,
    )
    .expect("failed to write test config");

    let config = ParapperConfig::load(&path).expect("legacy config should fall back");

    assert_eq!(config, ParapperConfig::default());
    let _ = fs::remove_file(path);
}

#[test]
fn load_rejects_well_formed_explicit_config_with_invalid_field_types() {
    let path = temporary_config_path("explicit-invalid-type");
    fs::write(
        &path,
        r#"{
                "capture_endpoint": {
                    "id": "interface-1",
                    "device_host": "wasapi",
                    "device_id": "mic-1"
                },
                "recognition_sources": [{
                    "source_id": "channel-1",
                    "speaker_label": "A",
                    "capture_endpoint_id": "interface-1",
                    "channel_index": "zero"
                }]
            }"#,
    )
    .expect("failed to write test config");

    let error = ParapperConfig::load(&path)
        .expect_err("invalid explicit field types must not fall back to defaults");

    assert_eq!(
        error.to_string(),
        format!(
            "Failed to parse explicit capture config: {}",
            path.display()
        )
    );
    assert!(
        error
            .chain()
            .any(|cause| cause.to_string().contains("invalid type")),
        "serde field error must remain in the error chain: {error:#}"
    );
    let _ = fs::remove_file(path);
}

#[test]
fn load_rejects_invalid_stt_profile_instead_of_falling_back_to_legacy_defaults() {
    let path = temporary_config_path("stt-profile-invalid-type");
    fs::write(
        &path,
        r#"{
                "stt_profiles": [{
                    "id": "profile-1",
                    "name": "Profile 1",
                    "input": {
                        "channel_index": "zero",
                        "volume_percent": 100,
                        "muted": false
                    },
                    "noise_cancellation": {
                        "enabled": false,
                        "model": "ul_unas",
                        "target": "vad_only"
                    },
                    "segmentation": {
                        "vad_threshold": 0.5,
                        "vad_interval_ms": 32,
                        "segment_start_speech_ms": 96
                    },
                    "turn": {
                        "detector": "simple",
                        "interim_result_enabled": true,
                        "interim_result_silence_ms": 96,
                        "check_silence_ms": 320,
                        "namo_confidence_threshold": 0.8,
                        "namo_context_max_tokens": 256,
                        "rerecognize_full_on_complete": false
                    },
                    "asr": {
                        "language": "japanese",
                        "model": "reazonspeech_k2_v2",
                        "interim_model": null,
                        "precision": "int8_float32",
                        "num_threads": 4,
                        "mode": "fast",
                        "hotwords_enabled": false,
                        "hotwords": [],
                        "normalize_input_audio": true,
                        "multilingual_enabled": false,
                        "enabled_models": ["reazonspeech_k2_v2"],
                        "runtime_profiles": []
                    }
                }]
            }"#,
    )
    .expect("failed to write test config");

    let error = ParapperConfig::load(&path)
        .expect_err("invalid STT profile must not fall back to legacy defaults");
    assert!(
        error
            .to_string()
            .contains("Failed to parse explicit capture config")
    );
    let _ = fs::remove_file(path);
}

#[test]
fn load_keeps_an_older_beta_stt_profile_when_new_nested_fields_are_absent() {
    let path = temporary_config_path("stt-profile-forward-compatible-defaults");
    fs::write(
        &path,
        r#"{
                "stt_profiles": [{
                    "id": "profile-1",
                    "name": "Profile 1",
                    "input": {
                        "channel_index": 0,
                        "volume_percent": 100
                    },
                    "noise_cancellation": {
                        "enabled": false,
                        "model": "ul_unas"
                    },
                    "segmentation": {
                        "vad_threshold": 0.5,
                        "vad_interval_ms": 32
                    },
                    "turn": {
                        "detector": "simple",
                        "interim_result_enabled": true,
                        "interim_result_silence_ms": 96,
                        "check_silence_ms": 320,
                        "namo_confidence_threshold": 0.8,
                        "namo_context_max_tokens": 256
                    },
                    "asr": {
                        "language": "japanese",
                        "model": "reazonspeech_k2_v2",
                        "precision": "int8_float32",
                        "num_threads": 4,
                        "mode": "fast"
                    }
                }]
            }"#,
    )
    .expect("failed to write older beta config");

    let loaded = ParapperConfig::load(&path)
        .expect("an older beta STT profile should remain usable after fields are added");
    let mut expected = stt_profile("profile-1", "Profile 1", None, None, 0);
    // An explicitly saved detector must survive a change to app defaults.
    expected.turn.detector = TurnDetector::Simple;
    assert_eq!(loaded.stt_profiles, vec![expected]);
    let _ = fs::remove_file(path);
}

#[test]
fn load_rejects_semantically_invalid_explicit_capture_shapes() {
    for (name, content, expected_cause) in [
        (
            "endpoint-only",
            r#"{
                    "capture_endpoint": {
                        "id": "interface-1",
                        "device_host": "wasapi",
                        "device_id": "mic-1"
                    }
                }"#,
            "explicit capture_endpoint requires recognition_sources",
        ),
        (
            "duplicate-source",
            r#"{
                    "capture_endpoint": {
                        "id": "interface-1",
                        "device_host": "wasapi",
                        "device_id": "mic-1"
                    },
                    "recognition_sources": [
                        {
                            "source_id": "channel-1",
                            "speaker_label": "A",
                            "capture_endpoint_id": "interface-1",
                            "channel_index": 0
                        },
                        {
                            "source_id": "channel-1",
                            "speaker_label": "B",
                            "capture_endpoint_id": "interface-1",
                            "channel_index": 1
                        }
                    ]
                }"#,
            "recognition source ids must be unique",
        ),
        (
            "empty-label",
            r#"{
                    "capture_endpoint": {
                        "id": "interface-1",
                        "device_host": "wasapi",
                        "device_id": "mic-1"
                    },
                    "recognition_sources": [{
                        "source_id": "channel-1",
                        "speaker_label": "  ",
                        "capture_endpoint_id": "interface-1",
                        "channel_index": 0
                    }]
                }"#,
            "recognition source speaker label must not be empty",
        ),
        (
            "empty-explicit-shape",
            r#"{
                    "capture_endpoint": null,
                    "recognition_sources": []
                }"#,
            "explicit capture config must include capture_endpoint and recognition_sources",
        ),
    ] {
        let path = temporary_config_path(name);
        fs::write(&path, content).expect("failed to write test config");

        let error = ParapperConfig::load(&path)
            .expect_err("semantic errors in explicit config must be returned");

        assert_eq!(
            error.to_string(),
            format!("Invalid explicit capture config: {}", path.display()),
            "case={name}"
        );
        assert!(
            error
                .chain()
                .any(|cause| cause.to_string() == expected_cause),
            "expected cause `{expected_cause}` for case={name}: {error:#}"
        );
        let _ = fs::remove_file(path);
    }
}

#[test]
fn load_normalizes_and_validates_valid_explicit_capture_config() {
    let path = temporary_config_path("explicit-valid");
    fs::write(
        &path,
        r#"{
                "capture_endpoint": {
                    "id": "  interface-1  ",
                    "device_host": "  wasapi  ",
                    "device_id": "  mic-1  ",
                    "device_name": "  Ｍｉｃ　Ａ  "
                },
                "recognition_sources": [{
                    "source_id": "  channel-1  ",
                    "speaker_label": "  Ａさん  ",
                    "capture_endpoint_id": "  interface-1  ",
                    "channel_index": 0
                }]
            }"#,
    )
    .expect("failed to write test config");

    let loaded = ParapperConfig::load(&path).expect("valid explicit config should load");

    assert_eq!(
        loaded.input.capture_endpoint,
        Some(CaptureEndpointConfig {
            id: "interface-1".to_string(),
            device_host: "wasapi".to_string(),
            device_id: "mic-1".to_string(),
            device_name: Some("Mic A".to_string()),
        })
    );
    assert_eq!(
        loaded.input.recognition_sources,
        vec![RecognitionSourceConfig {
            source_id: "channel-1".to_string(),
            speaker_label: "Aさん".to_string(),
            capture_endpoint_id: "interface-1".to_string(),
            channel_index: 0,
            asr_route_policy: Some(AsrRoutePolicyConfig {
                interim_runtime_id: None,
                completion_runtime_id: "legacy-completion".to_string(),
            }),
            delivery_profile_id: Some("legacy-default".to_string()),
        }]
    );
    assert_eq!(
        loaded.asr.runtime_profiles,
        vec![AsrRuntimeProfileConfig {
            id: "legacy-completion".to_string(),
            model_config: AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
        }]
    );
    loaded
        .validate()
        .expect("loaded explicit config must be valid");
    let _ = fs::remove_file(path);
}

#[test]
fn v051_startup_loads_legacy_input_volume_and_streaming_model_from_disk() {
    let path = temporary_config_path("v051-real-profile");
    let content = r#"{
        "input_source_kind": "desktop_audio",
        "translation_enabled": true,
        "translation_mappings": [{
            "id": "translate",
            "source_asr_model": null,
            "backend": "local",
            "local_model": "lfm2_q4",
            "source_lang": "ja",
            "target_lang": "en"
        }],
        "stt_profiles": [{
            "id": "mic",
            "name": "Microphone",
            "enabled": true,
            "input": {"channel_index": 0, "volume_percent": 50, "muted": false},
            "noise_cancellation": {"enabled": false, "model": "ul_unas", "target": "vad_only"},
            "segmentation": {"vad_threshold": 0.5, "vad_interval_ms": 32, "segment_start_speech_ms": 96},
            "turn": {
                "detector": "simple",
                "interim_result_enabled": true,
                "interim_result_silence_ms": 96,
                "check_silence_ms": 320,
                "namo_confidence_threshold": 0.8,
                "namo_context_max_tokens": 256,
                "rerecognize_full_on_complete": false
            },
            "asr": {
                "language": "japanese",
                "model": "reazonspeech_k2_v2",
                "interim_model": "nemotron_3_5_asr_streaming_0_6b_560ms_int8",
                "precision": "int8_float32",
                "num_threads": 4,
                "mode": "fast"
            }
        }]
    }"#;
    fs::write(&path, content).unwrap();

    let (config, backup) =
        ParapperConfig::load_for_startup(&path).expect("v0.5.1 config must open");
    assert_eq!(backup, None);
    let profile = config.resolved_stt_profile("mic").unwrap();
    assert!((profile.input.volume_db + 6.0).abs() < f32::EPSILON);
    assert_eq!(
        profile.asr.interim_model,
        AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 560)
    );
    assert_eq!(
        config.translation.mappings[0].input_source,
        crate::config::MappingInput::Unassigned
    );
    assert_eq!(fs::read_to_string(&path).unwrap(), content);
    let _ = fs::remove_file(path);
}

#[test]
fn startup_recovers_from_invalid_profile_json_and_preserves_the_saved_settings() {
    let path = temporary_config_path("invalid-config-startup");
    let content = br#"{"stt_profiles":[{"id":"mic","name":"Old microphone","input":{"channel_index":"invalid"}}]}"#;
    fs::write(&path, content).unwrap();

    let error = ParapperConfig::load(&path).expect_err("explicit settings are invalid");
    assert!(
        error
            .to_string()
            .contains("Failed to parse explicit capture config")
    );

    let (config, backup) = ParapperConfig::load_for_startup(&path).unwrap();
    let backup = backup.expect("invalid settings must be backed up before using defaults");
    assert_eq!(config, ParapperConfig::default());
    assert_eq!(fs::read(&path).unwrap(), content);
    config.save(&path).unwrap();
    assert_eq!(fs::read(&backup).unwrap(), content);
    let _ = fs::remove_file(backup);
    let _ = fs::remove_file(path);
}

#[test]
fn v051_saved_presets_leave_old_rules_unassigned_and_keep_explicit_input_choices() {
    use crate::config::MappingInput;

    let path = temporary_config_path("v051-saved-preset");
    let content = serde_json::json!({
        "presets": [{
            "name": "Saved workflow",
            "config": {
                "translation_mappings": [{
                    "id": "translate",
                    "source_asr_model": "reazonspeech_k2_v2",
                    "target_lang": "en"
                }, {
                    "id": "selected-input",
                    "source_asr_model": null,
                    "input_source": {"kind": "all"},
                    "target_lang": "ja"
                }],
                "speech_mappings": [{
                    "id": "read-translation",
                    "source_kind": "translation",
                    "source_asr_model": "reazonspeech_k2_v2",
                    "target_lang": "en",
                    "talker": "voice",
                    "volume": 1.0
                }]
            }
        }]
    });
    fs::write(&path, content.to_string()).unwrap();
    let presets = crate::config::load_config_presets(&path).unwrap();
    let preset = presets
        .iter()
        .find(|preset| preset.name == "Saved workflow")
        .unwrap();
    assert_eq!(
        preset
            .config
            .translation
            .mappings
            .iter()
            .map(|mapping| mapping.input_source.clone())
            .collect::<Vec<_>>(),
        vec![MappingInput::Unassigned, MappingInput::All,]
    );
    assert_eq!(
        preset.config.speech.mappings[0].input_source,
        MappingInput::Unassigned
    );
    let _ = fs::remove_file(path);
}
