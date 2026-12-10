use super::fixtures::*;

#[test]
fn translation_timing_decision_table() {
    let cases = [
        (NeoSendTiming::Interim, false, true),
        (NeoSendTiming::Interim, true, true),
        (NeoSendTiming::Final, false, false),
        (NeoSendTiming::Final, true, true),
    ];

    for (timing, is_final, expected) in cases {
        let config = parapper_config! {
            translation_send_timing: timing,
            ..ParapperConfig::default()
        };

        assert_eq!(
            translation_timing_allows(&config, is_final),
            expected,
            "timing={timing:?}, is_final={is_final}"
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn final_only_translation_skips_non_final_turn_results() {
    let config = parapper_config! {
        translation_enabled: true,
        translation_send_timing: NeoSendTiming::Final,
        translation_mappings: vec![translation_mapping("translate-en", "en")],
        ..ParapperConfig::default()
    };
    let output = recognized_output("turn-1", 1, "今日は...", false);

    assert!(build_translation_request(&config, "turn-1", &output).is_none());
}

#[cfg(not(target_os = "macos"))]
#[test]
fn final_only_translation_skips_namo_intermediate_turn_segments() {
    let config = parapper_config! {
        turn_detector: TurnDetector::Namo,
        translation_enabled: true,
        translation_send_timing: NeoSendTiming::Final,
        translation_mappings: vec![TranslationMapping {
            ..translation_mapping("translate-en", "en")
        }],
        ..ParapperConfig::default()
    };
    let output = RecognizedTextOutput {
        phrase: vec![0.0, 1.0].into(),
        detected_language: Some("ja".to_string()),
        elapsed_millis: 42,
        ..recognized_output("turn-namo-1", 1, "ここまでを翻訳します...", false)
    };

    assert!(build_translation_request(&config, "turn-namo-1", &output).is_none());
}

#[cfg(not(target_os = "macos"))]
#[test]
fn final_only_translation_sends_namo_completed_turn_results() {
    let config = parapper_config! {
        turn_detector: TurnDetector::Namo,
        translation_enabled: true,
        translation_send_timing: NeoSendTiming::Final,
        translation_mappings: vec![TranslationMapping {
            ..translation_mapping("translate-en", "en")
        }],
        ..ParapperConfig::default()
    };
    let output = RecognizedTextOutput {
        phrase: vec![0.0, 1.0].into(),
        detected_language: Some("ja".to_string()),
        elapsed_millis: 42,
        ..recognized_output("turn-namo-1", 1, "これは中途確定です。", true)
    };

    let request = build_translation_request(&config, "turn-namo-1", &output)
        .expect("Namo completed turn should be translated even with final-only timing");

    assert_eq!(request.source_text(), "これは中途確定です。");
    assert!(request.is_final());
}

#[cfg(not(target_os = "macos"))]
#[test]
fn namo_completed_turn_is_eligible_for_final_translation_and_speech() {
    let config = parapper_config! {
        turn_detector: TurnDetector::Namo,
        translation_enabled: true,
        translation_send_timing: NeoSendTiming::Final,
        translation_mappings: vec![TranslationMapping {
            ..translation_mapping("translate-en", "en")
        }],
        speech_mappings: vec![SpeechMapping {
            volume: 0.0,
            ..speech_mapping("speech-ja", SpeechSourceKind::Recognition)
        }],
        ..ParapperConfig::default()
    };
    let output = RecognizedTextOutput {
        phrase: vec![0.0, 1.0].into(),
        detected_language: Some("ja".to_string()),
        elapsed_millis: 42,
        ..recognized_output("turn-namo-final", 1, "TDで確定した文です。", true)
    };

    let translation = build_translation_request(&config, "turn-namo-final", &output)
        .expect("Namo completed turn should be translated with final-only timing");
    let speech = build_speech_requests(
        &config,
        "turn-namo-final",
        SpeechTextSource::Recognition { language: None },
        output.meta.is_final(),
        &output.text,
    );

    assert!(translation.is_final());
    assert_eq!(translation.source_text(), "TDで確定した文です。");
    assert_eq!(
        speech_request_snapshots(&speech),
        vec![SpeechRequestSnapshot {
            id: "speech-turn-namo-final-speech-ja".to_string(),
            source_event_id: "turn-namo-final".to_string(),
            source_meta: source_meta("turn-namo-final", 1, 1),
            source_kind: SpeechSourceKind::Recognition,
            target_lang: None,
            text: "TDで確定した文です。".to_string(),
            backend: SpeechBackend::Ync,
            talker: "ずんだもん-ノーマル/VOICEVOX".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_host: None,
            output_device_id: None,
        }]
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn final_only_translation_builds_only_one_request_for_namo_interim_and_final_pair() {
    let config = parapper_config! {
        turn_detector: TurnDetector::Namo,
        translation_enabled: true,
        translation_send_timing: NeoSendTiming::Final,
        translation_mappings: vec![TranslationMapping {
            ..translation_mapping("translate-en", "en")
        }],
        ..ParapperConfig::default()
    };
    let outputs = [
        RecognizedTextOutput {
            phrase: vec![0.0, 1.0].into(),
            detected_language: Some("ja".to_string()),
            elapsed_millis: 42,
            ..recognized_output("turn-namo-1", 1, "これは途中です...", false)
        },
        RecognizedTextOutput {
            phrase: vec![0.0, 1.0].into(),
            detected_language: Some("ja".to_string()),
            elapsed_millis: 84,
            ..recognized_output("turn-namo-1", 1, "これは確定です。", true)
        },
    ];

    let requests = outputs
        .iter()
        .filter_map(|output| build_translation_request(&config, "turn-namo-1", output))
        .collect::<Vec<_>>();

    assert_eq!(requests.len(), 1);
    assert!(requests[0].is_final());
    assert_eq!(requests[0].source_text(), "これは確定です。");
}

#[cfg(not(target_os = "macos"))]
#[test]
fn interim_translation_sends_non_final_turn_results_without_continuation_marker() {
    let config = parapper_config! {
        translation_enabled: true,
        translation_send_timing: NeoSendTiming::Interim,
        translation_mappings: vec![translation_mapping("translate-en", "en")],
        ..ParapperConfig::default()
    };
    let output = recognized_output("turn-1", 1, "今日は...", false);

    let request = build_translation_request(&config, "turn-1", &output)
        .expect("interim translation should accept non-final turn output");
    assert_eq!(request.source_text(), "今日は");
    assert!(!request.is_final());
}

#[cfg(not(target_os = "macos"))]
#[test]
fn translation_requests_work_across_turn_detector_modes() {
    for turn_detector in [TurnDetector::Simple, TurnDetector::Namo] {
        let config = parapper_config! {
            turn_detector: turn_detector,
            translation_enabled: true,
            translation_send_timing: NeoSendTiming::Interim,
            translation_mappings: vec![translation_mapping("translate-en", "en")],
            ..ParapperConfig::default()
        };

        for is_final in [false, true] {
            let output = recognized_output(
                "turn-1",
                1,
                if is_final {
                    "今日は。"
                } else {
                    "今日は..."
                },
                is_final,
            );

            let request = build_translation_request(&config, "turn-1", &output)
                .unwrap_or_else(|| panic!("translation request missing for {turn_detector:?}"));

            assert_eq!(
                request.source_text(),
                if is_final {
                    "今日は。"
                } else {
                    "今日は"
                }
            );
            assert_eq!(request.is_final(), is_final);
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn translation_request_survives_when_neo_text_input_is_disabled() {
    let config = parapper_config! {
        neo_http_enabled: false,
        translation_enabled: true,
        translation_send_timing: NeoSendTiming::Final,
        translation_mappings: vec![translation_mapping("translate-en", "en")],
        ..ParapperConfig::default()
    }
    .normalized();
    let output = recognized_output(
        "turn-translation-without-neo-text",
        1,
        "翻訳対象です。",
        true,
    );

    let request = build_translation_request(&config, "turn-translation-without-neo-text", &output)
        .expect("translation plugin should not depend on NEO text input");

    assert_eq!(request.source_text(), "翻訳対象です。");
    assert!(request.is_final());
}

#[test]
fn translation_mappings_keep_top_priority() {
    let targets = translation_targets_for_mappings(
        &[
            TranslationMapping {
                backend: TranslationBackend::Local,
                local_model: LocalTranslationModel::Lfm2Q4,
                ..translation_mapping("translate-en-primary", "en")
            },
            TranslationMapping {
                backend: TranslationBackend::Ync,
                ..translation_mapping("translate-en-secondary", "en")
            },
            TranslationMapping {
                source_lang: TranslationLanguage::En,
                target_lang: TranslationLanguage::Ja,
                ..translation_mapping("translate-en-ja", "ja")
            },
        ],
        "legacy-single-source",
        AsrLanguage::Japanese,
        None,
    );

    assert_eq!(targets.len(), 1);
    assert_eq!(
        targets[0].provider_id,
        TranslationProviderId::Local(LocalTranslationModel::Lfm2Q4)
    );
    assert_eq!(targets[0].source_lang, TranslationLanguage::Ja);
    assert_eq!(targets[0].target_lang, TranslationLanguage::En);
}

#[test]
fn translation_mapping_source_language_selects_expected_backend_target() {
    let targets = translation_targets_for_mappings(
        &[
            TranslationMapping {
                backend: TranslationBackend::Ync,
                source_lang: TranslationLanguage::Ja,
                target_lang: TranslationLanguage::En,
                ..translation_mapping("translate-ja-en", "en")
            },
            TranslationMapping {
                backend: TranslationBackend::Local,
                source_lang: TranslationLanguage::En,
                target_lang: TranslationLanguage::Ja,
                ..translation_mapping("translate-en-ja", "ja")
            },
        ],
        "legacy-single-source",
        AsrLanguage::Multilingual,
        Some("en"),
    );

    assert_eq!(targets.len(), 1);
    assert_eq!(
        targets[0].provider_id,
        TranslationProviderId::Local(LocalTranslationModel::Lfm2Q4)
    );
    assert_eq!(targets[0].source_lang, TranslationLanguage::En);
    assert_eq!(targets[0].target_lang, TranslationLanguage::Ja);
}
