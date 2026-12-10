use super::*;

#[test]
fn explicit_sources_resolve_independent_completion_and_interim_runtime_profiles() {
    let mut config = explicit_capture_config();
    config.asr.runtime_profiles = vec![
        AsrRuntimeProfileConfig {
            id: "ja-completion".to_owned(),
            model_config: AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
        },
        AsrRuntimeProfileConfig {
            id: "en-completion".to_owned(),
            model_config: AsrModelConfig::with_default_params(AsrModel::NemoParakeetTdt0_6BV2Int8),
        },
        AsrRuntimeProfileConfig {
            id: "en-interim".to_owned(),
            model_config: AsrModelConfig::nemotron(
                AsrModel::NemotronSpeechStreamingEn0_6BInt8,
                160,
            )
            .unwrap(),
        },
    ];
    config.input.recognition_sources[0].asr_route_policy = Some(AsrRoutePolicyConfig {
        interim_runtime_id: Some("en-interim".to_owned()),
        completion_runtime_id: "ja-completion".to_owned(),
    });
    config
        .input
        .recognition_sources
        .push(RecognitionSourceConfig {
            source_id: "channel-2".to_owned(),
            speaker_label: "B".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 1,
            asr_route_policy: Some(AsrRoutePolicyConfig {
                interim_runtime_id: None,
                completion_runtime_id: "en-completion".to_owned(),
            }),
            delivery_profile_id: None,
        });

    let config = config.normalized();

    config
        .validate()
        .expect("all referenced runtimes are valid");
    assert_eq!(
        config.required_asr_models(),
        vec![
            AsrModel::ReazonSpeechK2V2,
            AsrModel::NemoParakeetTdt0_6BV2Int8,
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
        ]
    );
    assert_eq!(
        config.resolved_asr_route_for_source("channel-2").unwrap(),
        ResolvedAsrRoutePolicy {
            interim_model: None,
            completion_model: AsrModel::NemoParakeetTdt0_6BV2Int8,
        }
    );
}

#[test]
fn explicit_config_without_routes_migrates_flat_models_to_explicit_runtime_profiles() {
    let mut config = explicit_capture_config();
    config.asr.model = AsrModel::NemoParakeetTdt0_6BV2Int8;
    config.asr.language = config.asr.model.language();
    config.asr.interim_model =
        Some(AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 160).unwrap());

    let config = config.normalized();

    assert_eq!(
        config.asr.runtime_profiles,
        vec![
            AsrRuntimeProfileConfig {
                id: "legacy-completion".to_owned(),
                model_config: AsrModelConfig::with_default_params(
                    AsrModel::NemoParakeetTdt0_6BV2Int8
                ),
            },
            AsrRuntimeProfileConfig {
                id: "legacy-interim".to_owned(),
                model_config: AsrModelConfig::nemotron(
                    AsrModel::NemotronSpeechStreamingEn0_6BInt8,
                    160
                )
                .unwrap(),
            },
        ]
    );
    assert_eq!(
        config.input.recognition_sources[0].asr_route_policy,
        Some(AsrRoutePolicyConfig {
            interim_runtime_id: Some("legacy-interim".to_owned()),
            completion_runtime_id: "legacy-completion".to_owned(),
        })
    );
    config
        .validate()
        .expect("normalized migration must be runnable without fallback");
}

#[test]
fn explicit_runtime_profiles_without_source_routes_are_not_completed_from_flat_asr_settings() {
    let mut config = explicit_capture_config();
    config.asr.runtime_profiles = vec![AsrRuntimeProfileConfig {
        id: "configured-completion".to_owned(),
        model_config: AsrModelConfig::with_default_params(AsrModel::NemoParakeetTdt0_6BV2Int8),
    }];

    let config = config.normalized();

    assert_eq!(
        config.asr.runtime_profiles,
        vec![AsrRuntimeProfileConfig {
            id: "configured-completion".to_owned(),
            model_config: AsrModelConfig::with_default_params(AsrModel::NemoParakeetTdt0_6BV2Int8),
        }]
    );
    assert_eq!(config.input.recognition_sources[0].asr_route_policy, None);
    assert!(
        config
            .validate()
            .expect_err("a partially authored ASR schema must not fall back")
            .to_string()
            .contains("requires an ASR route policy")
    );
}

#[test]
fn explicit_routes_reject_empty_duplicate_unknown_and_interim_only_completion_runtimes() {
    let mut empty_profile = explicit_capture_config();
    empty_profile.asr.runtime_profiles = vec![AsrRuntimeProfileConfig {
        id: " ".to_owned(),
        model_config: AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
    }];
    empty_profile.input.recognition_sources[0].asr_route_policy = Some(AsrRoutePolicyConfig {
        interim_runtime_id: None,
        completion_runtime_id: "completion".to_owned(),
    });

    let mut duplicate_profile = explicit_capture_config();
    duplicate_profile.asr.runtime_profiles = vec![
        AsrRuntimeProfileConfig {
            id: "completion".to_owned(),
            model_config: AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
        },
        AsrRuntimeProfileConfig {
            id: "completion".to_owned(),
            model_config: AsrModelConfig::with_default_params(AsrModel::NemoParakeetTdt0_6BV2Int8),
        },
    ];
    duplicate_profile.input.recognition_sources[0].asr_route_policy = Some(AsrRoutePolicyConfig {
        interim_runtime_id: None,
        completion_runtime_id: "completion".to_owned(),
    });

    let mut unknown_reference = explicit_capture_config();
    unknown_reference.asr.runtime_profiles = vec![AsrRuntimeProfileConfig {
        id: "completion".to_owned(),
        model_config: AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
    }];
    unknown_reference.input.recognition_sources[0].asr_route_policy = Some(AsrRoutePolicyConfig {
        interim_runtime_id: None,
        completion_runtime_id: "missing-completion".to_owned(),
    });

    let mut unknown_interim = explicit_capture_config();
    unknown_interim.asr.runtime_profiles = vec![AsrRuntimeProfileConfig {
        id: "completion".to_owned(),
        model_config: AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
    }];
    unknown_interim.input.recognition_sources[0].asr_route_policy = Some(AsrRoutePolicyConfig {
        interim_runtime_id: Some("missing-interim".to_owned()),
        completion_runtime_id: "completion".to_owned(),
    });

    let mut nemotron_completion = explicit_capture_config();
    nemotron_completion.asr.runtime_profiles = vec![AsrRuntimeProfileConfig {
        id: "streaming-only".to_owned(),
        model_config: AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 160)
            .unwrap(),
    }];
    nemotron_completion.input.recognition_sources[0].asr_route_policy =
        Some(AsrRoutePolicyConfig {
            interim_runtime_id: None,
            completion_runtime_id: "streaming-only".to_owned(),
        });

    for (config, expected_error) in [
        (empty_profile, "ASR runtime profile id must not be empty"),
        (duplicate_profile, "ASR runtime profile ids must be unique"),
        (
            unknown_reference,
            "references unknown completion ASR runtime \"missing-completion\"",
        ),
        (
            unknown_interim,
            "references unknown interim ASR runtime \"missing-interim\"",
        ),
        (nemotron_completion, "which does not support completion"),
    ] {
        let error = config
            .validate()
            .expect_err("invalid explicit route must fail");
        assert!(
            error.to_string().contains(expected_error),
            "expected {expected_error:?} in {error:#}"
        );
    }
}

#[test]
fn source_session_config_clone_uses_its_explicit_route_without_mutating_global_model() {
    let mut config = explicit_capture_config();
    config.asr.model = AsrModel::ReazonSpeechK2V2;
    config.asr.interim_model = None;
    config.asr.runtime_profiles = vec![
        AsrRuntimeProfileConfig {
            id: "en-completion".to_owned(),
            model_config: AsrModelConfig::with_default_params(AsrModel::NemoParakeetTdt0_6BV2Int8),
        },
        AsrRuntimeProfileConfig {
            id: "en-interim".to_owned(),
            model_config: AsrModelConfig::nemotron(
                AsrModel::NemotronSpeechStreamingEn0_6BInt8,
                160,
            )
            .unwrap(),
        },
    ];
    config.input.recognition_sources[0].asr_route_policy = Some(AsrRoutePolicyConfig {
        interim_runtime_id: Some("en-interim".to_owned()),
        completion_runtime_id: "en-completion".to_owned(),
    });

    let source_config = config
        .with_asr_route_for_source("channel-1")
        .expect("configured source route must resolve");

    assert_eq!(config.asr.model, AsrModel::ReazonSpeechK2V2);
    assert_eq!(config.asr.interim_model, None);
    assert_eq!(source_config.asr.model, AsrModel::NemoParakeetTdt0_6BV2Int8);
    assert_eq!(
        source_config.asr.interim_model,
        Some(AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 160).unwrap())
    );
    assert_eq!(
        source_config.asr.enabled_models,
        vec![
            AsrModel::NemoParakeetTdt0_6BV2Int8,
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
        ]
    );
}

#[test]
fn explicit_sources_can_share_the_same_completion_runtime_profile() {
    let mut config = explicit_capture_config();
    config.asr.runtime_profiles = vec![AsrRuntimeProfileConfig {
        id: "shared-ja".to_owned(),
        model_config: AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
    }];
    let shared_policy = AsrRoutePolicyConfig {
        interim_runtime_id: None,
        completion_runtime_id: "shared-ja".to_owned(),
    };
    config.input.recognition_sources[0].asr_route_policy = Some(shared_policy.clone());
    config
        .input
        .recognition_sources
        .push(RecognitionSourceConfig {
            source_id: "channel-2".to_owned(),
            speaker_label: "B".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 1,
            asr_route_policy: Some(shared_policy),
            delivery_profile_id: None,
        });

    let config = config.normalized();

    config
        .validate()
        .expect("more than one source can use one runtime profile");
    assert_eq!(
        config.required_asr_models(),
        vec![AsrModel::ReazonSpeechK2V2]
    );
}

#[test]
fn explicit_source_without_delivery_profile_migrates_legacy_outputs_to_persisted_default() {
    let mut config = explicit_capture_config();
    config.translation.mappings = vec![TranslationMapping {
        id: " translate-ja-en ".to_owned(),
        input_source: crate::config::MappingInput::All,
        backend: TranslationBackend::Ync,
        local_model: LocalTranslationModel::default(),
        source_lang: TranslationLanguage::Ja,
        target_lang: TranslationLanguage::En,
    }];
    let duplicate_translation = config.translation.mappings[0].clone();
    config.translation.mappings.push(duplicate_translation);
    config.translation.mappings.push(TranslationMapping {
        id: "same-language".to_owned(),
        input_source: crate::config::MappingInput::All,
        backend: TranslationBackend::Ync,
        local_model: LocalTranslationModel::default(),
        source_lang: TranslationLanguage::En,
        target_lang: TranslationLanguage::En,
    });
    config.speech.mappings = vec![SpeechMapping {
        id: " speech-en ".to_owned(),
        source_kind: SpeechSourceKind::Translation,
        input_source: crate::config::MappingInput::All,
        source_lang: None,
        target_lang: Some("en".to_owned()),
        backend: SpeechBackend::Ync,
        talker: "talker".to_owned(),
        local_tts_voice: None,
        local_tts_language: None,
        local_tts_speaker_id: None,
        output_device_id: None,
        output_device_host: None,
        output_device_name: None,
        muted: false,
        volume: 1.0,
    }];
    let duplicate_speech = config.speech.mappings[0].clone();
    config.speech.mappings.push(duplicate_speech);
    let mut discarded_speech = config.speech.mappings[0].clone();
    discarded_speech.id = " ".to_owned();
    config.speech.mappings.push(discarded_speech);

    let config = config.normalized();

    assert_eq!(
        config.input.recognition_sources[0]
            .delivery_profile_id
            .as_deref(),
        Some("legacy-default")
    );
    assert_eq!(
        config.delivery_profiles,
        vec![DeliveryProfileConfig {
            id: "legacy-default".to_owned(),
            gui_enabled: true,
            translation_mapping_ids: vec!["translate-ja-en".to_owned()],
            speech_mapping_ids: vec!["speech-en".to_owned()],
            http_profile_ids: Vec::new(),
            neo_text_enabled: false,
        }]
    );
    assert_eq!(
        config
            .resolved_delivery_route_for_source("channel-1")
            .expect("normalized explicit source must resolve a persisted delivery profile")
            .profile_id,
        "legacy-default"
    );
}

#[test]
fn explicit_multisource_accepts_global_developer_http_and_rejects_invalid_delivery_profiles() {
    let mut legacy_developer_http = explicit_capture_config();
    legacy_developer_http
        .input
        .recognition_sources
        .push(RecognitionSourceConfig {
            source_id: "channel-2".to_owned(),
            speaker_label: "B".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 1,
            asr_route_policy: None,
            delivery_profile_id: None,
        });
    let mut legacy_developer_http = legacy_developer_http.normalized();
    legacy_developer_http.streaming_recognition.enabled = true;
    legacy_developer_http.streaming_recognition.mode = DeveloperConnectionMode::Http;
    legacy_developer_http
        .validate()
        .expect("global Developer HTTP must accept every recognition source");

    let mut invalid_http_profile = explicit_capture_config().normalized();
    invalid_http_profile.delivery_profiles[0].http_profile_ids = vec!["events".to_owned()];
    invalid_http_profile.http_delivery_profiles = vec![HttpDeliveryProfileConfig {
        id: "events".to_owned(),
        url: "ftp://invalid.example/events".to_owned(),
        payload_format: HttpPayloadFormat::TextEventV1,
        artifact_kinds: vec![],
        send_timing: NeoSendTiming::Final,
    }];

    let mut missing_artifact = explicit_capture_config().normalized();
    missing_artifact.delivery_profiles[0].http_profile_ids = vec!["events".to_owned()];
    missing_artifact.http_delivery_profiles = vec![HttpDeliveryProfileConfig {
        id: "events".to_owned(),
        url: "https://example.invalid/events".to_owned(),
        payload_format: HttpPayloadFormat::TextEventV1,
        artifact_kinds: Vec::new(),
        send_timing: NeoSendTiming::Final,
    }];

    for (config, expected_error) in [
        (invalid_http_profile, "must use an HTTP(S) URL"),
        (missing_artifact, "must select at least one artifact kind"),
    ] {
        let error = config
            .validate()
            .expect_err("unsafe delivery config must fail");
        assert!(
            error.to_string().contains(expected_error),
            "expected {expected_error:?} in {error:#}"
        );
    }
}

#[test]
fn explicit_delivery_profiles_reject_partial_source_and_unknown_consumer_references() {
    let base = explicit_capture_config().normalized();

    let mut partial_source = base.clone();
    partial_source
        .input
        .recognition_sources
        .push(RecognitionSourceConfig {
            source_id: "channel-2".to_owned(),
            speaker_label: "B".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 1,
            asr_route_policy: Some(AsrRoutePolicyConfig {
                interim_runtime_id: None,
                completion_runtime_id: "legacy-completion".to_owned(),
            }),
            delivery_profile_id: None,
        });
    let partial_source = partial_source.normalized();

    let mut unknown_translation = base.clone();
    unknown_translation.delivery_profiles[0].translation_mapping_ids =
        vec!["missing-mt".to_owned()];

    let mut unknown_speech = base.clone();
    unknown_speech.delivery_profiles[0].speech_mapping_ids = vec!["missing-tts".to_owned()];

    let mut unknown_http = base;
    unknown_http.delivery_profiles[0].http_profile_ids = vec!["missing-http".to_owned()];

    for (config, expected_error) in [
        (partial_source, "requires a delivery profile"),
        (
            unknown_translation,
            "references unknown translation mapping \"missing-mt\"",
        ),
        (
            unknown_speech,
            "references unknown speech mapping \"missing-tts\"",
        ),
        (
            unknown_http,
            "references unknown HTTP profile \"missing-http\"",
        ),
    ] {
        let error = config
            .validate()
            .expect_err("unknown or partial delivery route must fail closed");
        assert!(
            error.to_string().contains(expected_error),
            "expected {expected_error:?} in {error:#}"
        );
    }
}

#[test]
fn explicit_profiles_without_source_associations_are_not_replaced_by_legacy_default() {
    let mut config = explicit_capture_config();
    config.delivery_profiles = vec![DeliveryProfileConfig {
        id: "new-profile".to_owned(),
        gui_enabled: false,
        translation_mapping_ids: Vec::new(),
        speech_mapping_ids: Vec::new(),
        http_profile_ids: Vec::new(),
        neo_text_enabled: false,
    }];

    let config = config.normalized();

    assert_eq!(config.delivery_profiles[0].id, "new-profile");
    assert_eq!(config.delivery_profiles.len(), 1);
    assert_eq!(
        config.input.recognition_sources[0].delivery_profile_id,
        None
    );
    assert!(
        config
            .validate()
            .expect_err("a partially authored delivery schema must not fall back")
            .to_string()
            .contains("requires a delivery profile")
    );
}
