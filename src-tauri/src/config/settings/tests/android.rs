use super::*;

#[test]
fn android_uses_local_translation_for_all_inputs_and_preserves_languages() {
    let rule = TranslationMapping {
        id: "translate".to_owned(),
        input_source: crate::config::MappingInput::Profile {
            id: "removed-desktop-input".to_owned(),
        },
        backend: TranslationBackend::Ync,
        local_model: LocalTranslationModel::CatTranslate0_8BQ4KQuant,
        source_lang: TranslationLanguage::Ja,
        target_lang: TranslationLanguage::En,
    };
    let mut config = ParapperConfig {
        stt_profiles: vec![stt_profile("mic", "Mic", None, None, 0)],
        ..ParapperConfig::default()
    };
    config.translation.mappings = vec![rule.clone()];

    assert_eq!(
        config
            .clone()
            .normalized_for_target(false)
            .translation
            .mappings,
        vec![rule.clone()]
    );
    assert_eq!(
        config.normalized_for_target(true).translation.mappings,
        vec![TranslationMapping {
            backend: TranslationBackend::Local,
            input_source: crate::config::MappingInput::All,
            ..rule
        },]
    );
}

#[test]
fn android_uses_local_tts_for_all_inputs_and_defaults_the_voice_for_imported_rules() {
    let mut config: ParapperConfig = serde_json::from_value(serde_json::json!({
        "speech_mappings": [{
            "id": "translated-speech",
            "input_source": {"kind": "unassigned"},
            "source_kind": "translation",
            "target_lang": "en",
            "backend": "ync",
            "talker": "external voice",
            "volume": 6.0
        }]
    }))
    .unwrap();
    config.stt_profiles = vec![stt_profile("mic", "Mic", None, None, 0)];
    let original = config.speech.mappings[0].clone();

    assert_eq!(
        config.clone().normalized_for_target(false).speech.mappings,
        vec![original.clone()]
    );
    assert_eq!(
        config.normalized_for_target(true).speech.mappings,
        vec![SpeechMapping {
            backend: SpeechBackend::LocalTts,
            input_source: crate::config::MappingInput::All,
            local_tts_voice: Some(LocalTtsVoice::default()),
            ..original
        },]
    );
}

#[test]
fn android_imported_desktop_profiles_start_only_one_microphone_and_keep_asr_settings() {
    let loopback = stt_profile(
        "speakers",
        "Speakers",
        Some("Wasapi (Loopback)"),
        Some("out"),
        0,
    );
    let mut mic = stt_profile("mic", "Microphone", Some("Wasapi"), Some("desktop-mic"), 3);
    mic.asr.num_threads = 3;
    let config = ParapperConfig {
        stt_profiles: vec![loopback, mic.clone()],
        ..ParapperConfig::default()
    };
    let normalized = config.normalized_for_target(true).normalized();
    mic.input = SttProfileInputConfig {
        volume_db: mic.input.volume_db,
        muted: mic.input.muted,
        ..SttProfileInputConfig::default()
    };
    mic.neo_http_enabled = false;
    mic.developer_http_enabled = false;
    assert_eq!(normalized.stt_profiles, vec![mic]);
    assert_eq!(normalized.input.source_kind, InputSourceKind::DesktopAudio);
    assert!(normalized.input.capture_endpoint.is_none());
    assert!(normalized.input.recognition_sources.is_empty());
    normalized
        .validate()
        .expect("single default microphone can start");
}

#[test]
fn android_imported_desktop_routes_keep_gui_delivery_and_disable_external_transports() {
    let mut mic = stt_profile("mic", "Microphone", None, None, 0);
    mic.delivery_profile_id = Some("external".to_owned());
    let mut config = ParapperConfig {
        stt_profiles: vec![mic],
        delivery_profiles: vec![DeliveryProfileConfig {
            id: "external".to_owned(),
            gui_enabled: true,
            translation_mapping_ids: Vec::new(),
            speech_mapping_ids: Vec::new(),
            http_profile_ids: vec!["events".to_owned()],
            neo_text_enabled: true,
        }],
        http_delivery_profiles: vec![HttpDeliveryProfileConfig {
            id: "events".to_owned(),
            url: "http://127.0.0.1:15522/events".to_owned(),
            payload_format: HttpPayloadFormat::TextEventV1,
            artifact_kinds: vec![HttpArtifactKind::Recognition],
            send_timing: NeoSendTiming::Interim,
        }],
        ..ParapperConfig::default()
    };
    config.neo.http_enabled = true;
    config.vrc.osc_micmute = true;
    config.streaming_recognition.enabled = true;
    for mode in [
        DeveloperConnectionMode::Http,
        DeveloperConnectionMode::WebSocket,
    ] {
        config.streaming_recognition.mode = mode;
        let android = config.clone().normalized_for_target(true);
        android.validate().expect("Android microphone config");
        let route = android
            .resolved_delivery_route_for_stt_profile("mic")
            .unwrap();
        assert!(route.gui_enabled);
        assert!(route.http_profiles.is_empty());
        assert!(!route.neo_text_enabled);
        assert!(!android.streaming_recognition.enabled);
        assert!(!android.developer_http_enabled_for_source("mic"));
        assert!(!android.neo.http_enabled);
        assert!(!android.vrc.osc_micmute);
        assert_eq!(
            android.http_delivery_profiles,
            config.http_delivery_profiles
        );
    }
    let desktop_route = config
        .resolved_delivery_route_for_stt_profile("mic")
        .unwrap();
    assert!(desktop_route.neo_text_enabled);
    assert_eq!(desktop_route.http_profiles, config.http_delivery_profiles);
}

#[test]
fn android_only_resets_missing_selection_and_keeps_profile_settings() {
    let mut profile = stt_profile(
        "mic",
        "USB microphone",
        Some("AAudio"),
        Some("aaudio:23"),
        1,
    );
    profile.input.volume_db = -3.0;
    let mut config = ParapperConfig {
        stt_profiles: vec![profile.clone()],
        ..ParapperConfig::default()
    };
    config.input.device_host = Some("AAudio".into());
    config.input.device_id = Some("aaudio:23".into());
    config.input.device_name = Some("USB microphone".into());
    assert!(!config.switch_missing_android_input_to_default("AAudio", "aaudio:24"));
    assert_eq!(config.stt_profiles[0], profile);
    assert!(config.switch_missing_android_input_to_default("AAudio", "aaudio:23"));
    profile.input = SttProfileInputConfig {
        volume_db: -3.0,
        ..SttProfileInputConfig::default()
    };
    assert_eq!(config.stt_profiles, vec![profile]);
    assert_eq!(
        (
            config.input.device_host,
            config.input.device_id,
            config.input.device_name
        ),
        (None, None, None)
    );
}

#[test]
fn android_saved_default_microphone_is_resolved_as_system_default() {
    for id in ["aaudio:-1", "AAudio:-1", "-1", "aaudio:0", "0"] {
        let mut legacy = ParapperConfig::default();
        legacy.input.device_host = Some("AAudio".into());
        legacy.input.device_id = Some(id.into());
        legacy.input.device_name = Some("Default Device".into());
        let profile = stt_profile("mic", "Microphone", Some("AAudio"), Some(id), 1);
        let config = ParapperConfig {
            stt_profiles: vec![profile],
            ..legacy.clone()
        };

        let normalized_legacy = legacy.normalized_for_target(true);
        assert_eq!(
            (
                normalized_legacy.input.device_host,
                normalized_legacy.input.device_id,
                normalized_legacy.input.device_name,
            ),
            (None, None, None),
            "{id}"
        );

        let normalized = config.normalized_for_target(true);
        assert_eq!(
            normalized.stt_profiles[0].input,
            SttProfileInputConfig::default()
        );
        normalized
            .validate()
            .expect("default microphone should validate");
    }
}

#[test]
fn android_legacy_loopback_config_uses_default_microphone_and_app_model_storage() {
    let mut config = ParapperConfig::default();
    config.input.device_host = Some("Wasapi (Loopback)".into());
    config.input.device_id = Some("speaker".into());
    config.models.dir = Some("C:/models".into());
    let normalized = config.normalized_for_target(true).normalized();
    assert_eq!(
        (
            normalized.input.device_host,
            normalized.input.device_id,
            normalized.models.dir
        ),
        (None, None, None)
    );
}
