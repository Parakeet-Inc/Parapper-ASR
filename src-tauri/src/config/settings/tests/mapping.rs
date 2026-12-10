use super::*;

#[test]
fn translation_defaults_are_disabled_and_speech_mappings_default_empty() {
    let config = ParapperConfig::default();

    assert!(!config.translation.enabled);
    assert_eq!(config.translation.ync_plugin_port, 8080);
    assert_eq!(config.translation.local_server_port, 18081);
    assert_eq!(
        config.translation.local_server_model,
        LocalTranslationModel::Lfm2Q4
    );
    assert_eq!(config.translation.send_timing, NeoSendTiming::Final);
    assert!(config.translation.mappings.is_empty());
    assert!(config.speech.mappings.is_empty());
}

#[test]
fn legacy_ync_plugin_port_loads_and_saves_only_the_canonical_key() {
    let config = serde_json::from_str::<ParapperConfig>(
        r#"{"translation_plugin_http_port": 18080, "translation_local_server_mode": "on"}"#,
    )
    .expect("legacy config should load");
    assert_eq!(config.translation.ync_plugin_port, 18080);

    let value = serde_json::to_value(config).expect("config should serialize");
    assert_eq!(value["ync_plugin_port"], serde_json::json!(18080));
    assert!(value.get("translation_plugin_http_port").is_none());
    assert!(value.get("translation_local_server_mode").is_none());
}

#[test]
fn speech_backend_serializes_as_ync() {
    assert_eq!(
        serde_json::to_string(&SpeechBackend::Ync).unwrap(),
        r#""ync""#
    );
}

#[test]
fn local_translation_model_serializes_as_model_file_quantization_name() {
    assert_eq!(
        serde_json::to_string(&LocalTranslationModel::Lfm2Q4).unwrap(),
        r#""lfm2_q4""#
    );
    assert_eq!(
        serde_json::to_string(&LocalTranslationModel::CatTranslate0_8BQ4KQuant).unwrap(),
        r#""cat_translate_0_8b_q4_k_quant""#
    );
    for legacy_value in [
        "f32",
        "fp32",
        "model",
        "q4",
        "q4f16",
        "q4_f16",
        "model_quantized",
        "k_quant",
        "q4_k_quant",
        "lfm2_q4_k_quant",
    ] {
        assert_eq!(
            serde_json::from_str::<LocalTranslationModel>(&format!(r#""{legacy_value}""#)).unwrap(),
            LocalTranslationModel::Lfm2Q4
        );
    }
    assert_eq!(
        serde_json::from_str::<LocalTranslationModel>(r#""cat-translate-0.8b-onnx-q4""#).unwrap(),
        LocalTranslationModel::CatTranslate0_8BQ4KQuant
    );
}

#[test]
fn published_cat_translation_config_remains_selected_after_normalization() {
    let config = serde_json::from_str::<ParapperConfig>(
        r#"{
                "translation_local_server_model": "cat_translate_0_8b_q4_k_quant",
                "translation_mappings": [{
                    "id": "legacy-cat",
                    "backend": "local",
                    "local_model": "cat_translate_0_8b_q4_k_quant",
                    "source_lang": "ja",
                    "target_lang": "en"
                }]
            }"#,
    )
    .expect("legacy CAT config should deserialize")
    .normalized();

    assert_eq!(
        config.translation.local_server_model,
        LocalTranslationModel::CatTranslate0_8BQ4KQuant
    );
    assert_eq!(
        config.translation.mappings[0].local_model,
        LocalTranslationModel::CatTranslate0_8BQ4KQuant
    );
}

#[test]
fn legacy_speech_backend_config_value_loads_as_ync() {
    let old_backend_value = ["yuka", "kone_neo"].concat();
    let config_json = format!(
        r#"{{
                "speech_mappings": [{{
                    "id": "speech-legacy-backend",
                    "source_kind": "recognition",
                    "target_lang": null,
                    "backend": "{old_backend_value}",
                    "talker": "ずんだもん/VOICEVOX",
                    "muted": false,
                    "volume": 1.0
                }}]
            }}"#
    );

    let config = serde_json::from_str::<ParapperConfig>(&config_json)
        .unwrap()
        .normalized();

    assert_eq!(config.speech.mappings[0].backend, SpeechBackend::Ync);
}

#[test]
fn translation_and_speech_mappings_are_normalized() {
    let config = config_with(|config| {
        config.asr.multilingual_enabled = true;
        config.asr.enabled_models = vec![AsrModel::ReazonSpeechK2V2];
        config.translation.mappings = vec![
            TranslationMapping {
                id: " translate-ja ".to_string(),
                input_source: crate::config::MappingInput::All,
                backend: TranslationBackend::Local,
                local_model: LocalTranslationModel::Lfm2Q4,
                source_lang: TranslationLanguage::Ja,
                target_lang: TranslationLanguage::En,
            },
            TranslationMapping {
                id: "same-language".to_string(),
                input_source: crate::config::MappingInput::All,
                backend: TranslationBackend::Ync,
                local_model: LocalTranslationModel::default(),
                source_lang: TranslationLanguage::En,
                target_lang: TranslationLanguage::En,
            },
        ];
        config.speech.mappings = vec![SpeechMapping {
            id: " speech-ja ".to_string(),
            source_kind: SpeechSourceKind::Translation,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: Some(" ".to_string()),
            backend: SpeechBackend::Ync,
            talker: " ずんだもん/VOICEVOX ".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: -99.0,
        }];
    });

    assert_eq!(config.translation.mappings.len(), 1);
    assert_eq!(config.translation.mappings[0].id, "translate-ja");
    assert_eq!(
        config.translation.mappings[0].backend,
        TranslationBackend::Local
    );
    assert_eq!(
        config.translation.mappings[0].source_lang,
        TranslationLanguage::Ja
    );
    assert_eq!(
        config.translation.mappings[0].target_lang,
        TranslationLanguage::En
    );
    assert_eq!(config.speech.mappings.len(), 1);
    assert_eq!(config.speech.mappings[0].id, "speech-ja");
    assert_eq!(config.speech.mappings[0].talker, "ずんだもん/VOICEVOX");
    assert!((config.speech.mappings[0].volume + 20.0).abs() < f32::EPSILON);
}

#[test]
fn unsupported_legacy_translation_target_drops_mapping_without_dropping_config() {
    let config = serde_json::from_str::<ParapperConfig>(
        r#"{
                "translation_enabled": true,
                "translation_mappings": [{
                    "id": "translate-fr",
                    "target_lang": "fr_FR"
                }]
            }"#,
    )
    .expect("unsupported legacy translation mapping should not reject whole config")
    .normalized();

    assert!(config.translation.enabled);
    assert!(config.translation.mappings.is_empty());
}

#[cfg(not(target_os = "macos"))]
#[test]
fn neo_text_input_disabled_keeps_translation_and_plugin_speech_available() {
    let config = config_with(|config| {
        config.neo.http_enabled = false;
        config.translation.enabled = true;
        config.speech.mappings = vec![SpeechMapping {
            id: "speech-neo".to_string(),
            source_kind: SpeechSourceKind::Recognition,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: None,
            backend: SpeechBackend::Ync,
            talker: "ずんだもん/VOICEVOX".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: 0.0,
        }];
    });

    assert!(config.translation.enabled);
    assert_eq!(config.speech.mappings[0].backend, SpeechBackend::Ync);
}

#[cfg(target_os = "macos")]
#[test]
fn unsupported_neo_http_platform_disables_text_input_translation_and_vrc_flags() {
    let config = config_with(|config| {
        config.neo.http_enabled = true;
        config.translation.enabled = true;
        config.vrc.osc_micmute = true;
    });

    assert!(!config.neo.http_enabled);
    assert!(!config.translation.enabled);
    assert!(!config.vrc.osc_micmute);
}

#[test]
fn speech_mapping_without_talker_is_kept_but_incomplete() {
    let config = config_with(|config| {
        config.speech.mappings = vec![SpeechMapping {
            id: " speech-empty ".to_string(),
            source_kind: SpeechSourceKind::Recognition,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: None,
            backend: SpeechBackend::Ync,
            talker: " ".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: 1.0,
        }];
    });

    assert_eq!(config.speech.mappings.len(), 1);
    assert_eq!(config.speech.mappings[0].id, "speech-empty");
    assert!(config.speech.mappings[0].talker.is_empty());
}

#[test]
fn local_tts_speech_mapping_defaults_voice() {
    let config = config_with(|config| {
        config.speech.mappings = vec![SpeechMapping {
            id: "speech-local-tts".to_string(),
            source_kind: SpeechSourceKind::Recognition,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: None,
            backend: SpeechBackend::LocalTts,
            talker: String::new(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: 1.0,
        }];
    });

    assert_eq!(
        config.speech.mappings[0].local_tts_voice,
        Some(LocalTtsVoice::Supertonic2Onnx)
    );
}

#[test]
fn removed_piper_speech_mapping_voices_migrate_to_supertonic2() {
    for removed_voice in [
        "vits_piper_en_US_kristin_medium",
        "vits_piper_en_US_john_medium",
        "vits_piper_en_US_norman_medium",
    ] {
        let config_json = r#"{
                "speech_mappings": [{
                    "id": "speech-removed-voice",
                    "source_kind": "recognition",
                    "target_lang": null,
                    "backend": "local_tts",
                    "talker": "",
                    "local_tts_voice": "REMOVED_VOICE",
                    "muted": false,
                    "volume": 1.0
                }]
            }"#
        .replace("REMOVED_VOICE", removed_voice);
        let config = serde_json::from_str::<ParapperConfig>(&config_json)
            .unwrap()
            .normalized();

        assert_eq!(
            config.speech.mappings[0].local_tts_voice,
            Some(LocalTtsVoice::Supertonic2Onnx),
            "removed voice {removed_voice} should migrate"
        );
        assert_eq!(
            config.speech.mappings[0].local_tts_language.as_deref(),
            Some("en")
        );
        assert_eq!(config.speech.mappings[0].local_tts_speaker_id, Some(0));
    }
}

#[test]
fn supertonic_speech_mapping_defaults_language_and_speaker() {
    let config = config_with(|config| {
        config.speech.mappings = vec![SpeechMapping {
            id: "speech-supertonic".to_string(),
            source_kind: SpeechSourceKind::Recognition,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: None,
            backend: SpeechBackend::LocalTts,
            talker: String::new(),
            local_tts_voice: Some(LocalTtsVoice::Supertonic2Onnx),
            local_tts_language: Some(" ES ".to_string()),
            local_tts_speaker_id: Some(99),
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: 1.0,
        }];
    });

    assert_eq!(
        config.speech.mappings[0].local_tts_language.as_deref(),
        Some("es")
    );
    assert_eq!(config.speech.mappings[0].local_tts_speaker_id, Some(9));
}

#[test]
fn supertonic3_speech_mapping_accepts_extended_languages() {
    let config = config_with(|config| {
        config.speech.mappings = vec![SpeechMapping {
            id: "speech-supertonic3".to_string(),
            source_kind: SpeechSourceKind::Recognition,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: None,
            backend: SpeechBackend::LocalTts,
            talker: String::new(),
            local_tts_voice: Some(LocalTtsVoice::Supertonic3Onnx),
            local_tts_language: Some(" JA ".to_string()),
            local_tts_speaker_id: Some(0),
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: 1.0,
        }];
    });

    assert_eq!(
        config.speech.mappings[0].local_tts_language.as_deref(),
        Some("ja")
    );
}

#[test]
fn quantized_supertonic3_preserves_its_model_identity_and_normalizes_voice_options() {
    let config = config_with(|config| {
        config.speech.mappings = vec![SpeechMapping {
            id: "speech-supertonic3-quantized".to_string(),
            source_kind: SpeechSourceKind::Recognition,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: None,
            backend: SpeechBackend::LocalTts,
            talker: String::new(),
            local_tts_voice: Some(LocalTtsVoice::Supertonic3OnnxQuantized),
            local_tts_language: Some(" JA ".to_string()),
            local_tts_speaker_id: Some(99),
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: 1.0,
        }];
    });

    assert_eq!(
        config.speech.mappings[0].local_tts_voice,
        Some(LocalTtsVoice::Supertonic3OnnxQuantized)
    );
    assert_eq!(
        config.speech.mappings[0].local_tts_language.as_deref(),
        Some("ja")
    );
    assert_eq!(config.speech.mappings[0].local_tts_speaker_id, Some(9));
    let value = serde_json::to_value(&config).expect("config should serialize");
    assert_eq!(
        value["speech_mappings"][0]["local_tts_voice"],
        serde_json::json!("supertonic_3_onnx_quantized")
    );
}
