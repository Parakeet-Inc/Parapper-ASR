use super::fixtures::*;

#[test]
fn speech_mapping_matches_recognition_source() {
    let mapping = SpeechMapping {
        talker: "ずんだもん/VOICEVOX".to_string(),
        ..speech_mapping("speech-ja", SpeechSourceKind::Recognition)
    };

    assert!(speech_mapping_matches(
        &mapping,
        SpeechTextSource::Recognition { language: None },
        "legacy-single-source",
    ));
    assert!(!speech_mapping_matches(
        &mapping,
        SpeechTextSource::Translation { target_lang: "en" },
        "legacy-single-source",
    ));
}

#[test]
fn speech_mapping_matches_recognition_profile_id() {
    let mapping = SpeechMapping {
        input_source: crate::config::MappingInput::Profile {
            id: "mic-a".to_owned(),
        },
        talker: "Microsoft Zira Desktop/SAPI5".to_string(),
        ..speech_mapping("speech-en-asr", SpeechSourceKind::Recognition)
    };

    assert!(speech_mapping_matches(
        &mapping,
        SpeechTextSource::Recognition { language: None },
        "mic-a",
    ));
    assert!(!speech_mapping_matches(
        &mapping,
        SpeechTextSource::Recognition { language: None },
        "mic-b",
    ));
}

#[test]
fn build_speech_requests_preserves_the_top_mapping_output_settings() {
    let config = parapper_config! {
        speech_mappings: vec![
            SpeechMapping {
                talker: "First voice".to_string(),
                output_device_id: Some("mapping-output-id".to_string()),
                output_device_host: Some("mapping-host".to_string()),
                output_device_name: Some("Mapping output".to_string()),
                volume: 6.0,
                ..speech_mapping("speech-first", SpeechSourceKind::Recognition)
            },
            SpeechMapping {
                talker: "Second voice".to_string(),
                ..speech_mapping("speech-second", SpeechSourceKind::Recognition)
            },
        ],
        ..ParapperConfig::default()
    };

    let requests = build_speech_requests(
        &config,
        "turn-1",
        SpeechTextSource::Recognition { language: None },
        true,
        "こんにちは。",
    );

    assert_eq!(
        speech_request_snapshots(&requests),
        vec![SpeechRequestSnapshot {
            id: "speech-turn-1-speech-first".to_string(),
            source_event_id: "turn-1".to_string(),
            source_meta: source_meta("turn-1", 1, 1),
            source_kind: SpeechSourceKind::Recognition,
            target_lang: None,
            text: "こんにちは。".to_string(),
            backend: SpeechBackend::Ync,
            talker: "First voice".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_host: Some("mapping-host".to_string()),
            output_device_id: Some("mapping-output-id".to_string()),
        },]
    );
    assert!((requests[0].volume - 1.995_262_4).abs() < 0.000_1);
}

#[test]
fn build_speech_requests_uses_only_matching_recognition_profile_mapping() {
    let config = parapper_config! {
        speech_mappings: vec![
            SpeechMapping {
                input_source: crate::config::MappingInput::Profile { id: "mic-b".to_owned() },
                talker: "Japanese ASR voice".to_string(),
                ..speech_mapping("speech-ja-asr", SpeechSourceKind::Recognition)
            },
            SpeechMapping {
                input_source: crate::config::MappingInput::Profile { id: "stt-profile-1".to_owned() },
                talker: "English ASR voice".to_string(),
                ..speech_mapping("speech-en-asr", SpeechSourceKind::Recognition)
            },
            SpeechMapping {
                talker: "Fallback voice".to_string(),
                ..speech_mapping("speech-any-asr", SpeechSourceKind::Recognition)
            },
        ],
        ..ParapperConfig::default()
    };

    let requests = build_speech_requests(
        &config,
        "turn-en",
        SpeechTextSource::Recognition { language: None },
        true,
        "Hello.",
    );

    assert_eq!(
        speech_request_snapshots(&requests),
        vec![SpeechRequestSnapshot {
            id: "speech-turn-en-speech-en-asr".to_string(),
            source_event_id: "turn-en".to_string(),
            source_meta: source_meta("turn-en", 1, 1),
            source_kind: SpeechSourceKind::Recognition,
            target_lang: None,
            text: "Hello.".to_string(),
            backend: SpeechBackend::Ync,
            talker: "English ASR voice".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_host: None,
            output_device_id: None,
        },]
    );
}

#[test]
fn build_speech_requests_skips_muted_mapping() {
    let config = parapper_config! {
        speech_mappings: vec![SpeechMapping {
            talker: "Muted voice".to_string(),
            muted: true,
            ..speech_mapping("speech-muted", SpeechSourceKind::Recognition)
        }],
        ..ParapperConfig::default()
    };

    let requests = build_speech_requests(
        &config,
        "turn-muted",
        SpeechTextSource::Recognition { language: None },
        true,
        "ミュート中です。",
    );

    assert!(requests.is_empty());
}

#[test]
fn build_speech_requests_sends_once_for_namo_interim_and_final_pair_by_source_kind() {
    struct SpeechOnceCase<'a> {
        name: &'a str,
        mapping: SpeechMapping,
        source_event_id: &'a str,
        source: SpeechTextSource<'a>,
        interim_text: &'a str,
        final_text: &'a str,
        expected_id: &'a str,
        expected_kind: SpeechSourceKind,
        expected_target_lang: Option<&'a str>,
        expected_talker: &'a str,
    }

    let cases = [
        SpeechOnceCase {
            name: "recognition",
            mapping: speech_mapping("speech-ja", SpeechSourceKind::Recognition),
            source_event_id: "turn-namo-1",
            source: SpeechTextSource::Recognition { language: None },
            interim_text: "途中読み上げです...",
            final_text: "確定読み上げです。",
            expected_id: "speech-turn-namo-1-speech-ja",
            expected_kind: SpeechSourceKind::Recognition,
            expected_target_lang: None,
            expected_talker: "ずんだもん-ノーマル/VOICEVOX",
        },
        SpeechOnceCase {
            name: "translation",
            mapping: SpeechMapping {
                target_lang: Some("en".to_string()),
                talker: "Microsoft Zira Desktop/SAPI5".to_string(),
                ..speech_mapping("speech-en", SpeechSourceKind::Translation)
            },
            source_event_id: "turn-namo-1|en",
            source: SpeechTextSource::Translation { target_lang: "en" },
            interim_text: "This is interim.",
            final_text: "This is final.",
            expected_id: "speech-turn-namo-1|en-speech-en",
            expected_kind: SpeechSourceKind::Translation,
            expected_target_lang: Some("en"),
            expected_talker: "Microsoft Zira Desktop/SAPI5",
        },
    ];

    for case in cases {
        let config = parapper_config! {
            turn_detector: TurnDetector::Namo,
            speech_mappings: vec![case.mapping],
            ..ParapperConfig::default()
        };

        let requests = [
            build_speech_requests(
                &config,
                case.source_event_id,
                case.source,
                false,
                case.interim_text,
            ),
            build_speech_requests(
                &config,
                case.source_event_id,
                case.source,
                true,
                case.final_text,
            ),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

        assert_eq!(
            speech_request_snapshots(&requests),
            vec![SpeechRequestSnapshot {
                id: case.expected_id.to_string(),
                source_event_id: case.source_event_id.to_string(),
                source_meta: source_meta(case.source_event_id, 1, 1),
                source_kind: case.expected_kind,
                target_lang: case.expected_target_lang.map(ToString::to_string),
                text: case.final_text.to_string(),
                backend: SpeechBackend::Ync,
                talker: case.expected_talker.to_string(),
                local_tts_voice: None,
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_host: None,
                output_device_id: None,
            }],
            "case={}",
            case.name
        );
    }
}

#[test]
fn build_speech_requests_skips_namo_intermediate_segments_by_source_kind() {
    struct NamoIntermediateSkipCase<'a> {
        name: &'a str,
        mapping: SpeechMapping,
        source_event_id: &'a str,
        source: SpeechTextSource<'a>,
        text: &'a str,
    }

    let cases = [
        NamoIntermediateSkipCase {
            name: "recognition",
            mapping: speech_mapping("speech-namo", SpeechSourceKind::Recognition),
            source_event_id: "turn-namo-1",
            source: SpeechTextSource::Recognition { language: None },
            text: "ここまでを読み上げます...",
        },
        NamoIntermediateSkipCase {
            name: "translation",
            mapping: SpeechMapping {
                target_lang: Some("en".to_string()),
                talker: "Microsoft Zira Desktop/SAPI5".to_string(),
                ..speech_mapping("speech-en", SpeechSourceKind::Translation)
            },
            source_event_id: "turn-namo-1|en",
            source: SpeechTextSource::Translation { target_lang: "en" },
            text: "I will read this segment.",
        },
    ];

    for case in cases {
        let config = parapper_config! {
            turn_detector: TurnDetector::Namo,
            speech_mappings: vec![case.mapping],
            ..ParapperConfig::default()
        };

        let requests =
            build_speech_requests(&config, case.source_event_id, case.source, false, case.text);

        assert!(requests.is_empty(), "case={}", case.name);
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
fn recognition_speech_is_sent_once_for_interim_and_final_pair() {
    let server = MockHttpServer::start_until_idle(
        Duration::from_millis(500),
        move |request, _index| {
            assert!(
                request.contains(r#""operation":"speech""#),
                "unexpected mock request: {request}"
            );
            assert!(
                request.contains(r#""id":"speech-turn-namo-1-speech-ja""#),
                "unexpected speech id: {request}"
            );
            assert!(
                request.contains("確定読み上げです。"),
                "unexpected speech text: {request}"
            );
            json_response(
                r#"{"operation":"speech","status":"sended","id":"speech-turn-namo-1-speech-ja","text":"ok"}"#,
            )
        },
    );
    let config = parapper_config! {
        turn_detector: TurnDetector::Namo,
        ync_plugin_port: server.port(),
        speech_mappings: vec![speech_mapping("speech-ja", SpeechSourceKind::Recognition)],
        ..ParapperConfig::default()
    };
    let requests = [
        build_speech_requests(
            &config,
            "turn-namo-1",
            SpeechTextSource::Recognition { language: None },
            false,
            "途中読み上げです...",
        ),
        build_speech_requests(
            &config,
            "turn-namo-1",
            SpeechTextSource::Recognition { language: None },
            true,
            "確定読み上げです。",
        ),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();

    spawn_speech_requests(None, requests);

    let received = server.recv_request();
    assert_eq!(
        request_id_from_plugin_request(&received),
        "speech-turn-namo-1-speech-ja"
    );
    assert!(
        server
            .try_recv_request(Duration::from_millis(500))
            .is_none(),
        "interim/final pair must not send a second recognition speech request"
    );
    server.join();
}

#[test]
fn speech_mapping_matches_translation_target() {
    let mapping = SpeechMapping {
        target_lang: Some("en".to_string()),
        talker: "ずんだもん/VOICEVOX".to_string(),
        ..speech_mapping("speech-en", SpeechSourceKind::Translation)
    };

    assert!(speech_mapping_matches(
        &mapping,
        SpeechTextSource::Translation { target_lang: "en" },
        "legacy-single-source",
    ));
    assert!(!speech_mapping_matches(
        &mapping,
        SpeechTextSource::Translation { target_lang: "ja" },
        "legacy-single-source",
    ));
}

#[test]
fn build_speech_requests_uses_translated_text_for_translation_mapping() {
    let config = parapper_config! {
        speech_mappings: vec![SpeechMapping {
            target_lang: Some("en".to_string()),
            talker: "Microsoft Zira Desktop/SAPI5".to_string(),
            ..speech_mapping("speech-en", SpeechSourceKind::Translation)
        }],
        ..ParapperConfig::default()
    };

    let requests = build_speech_requests(
        &config,
        "turn-1|en",
        SpeechTextSource::Translation { target_lang: "en" },
        true,
        "Hello.",
    );

    assert_eq!(
        speech_request_snapshots(&requests),
        vec![SpeechRequestSnapshot {
            id: "speech-turn-1|en-speech-en".to_string(),
            source_event_id: "turn-1|en".to_string(),
            source_meta: source_meta("turn-1|en", 1, 1),
            source_kind: SpeechSourceKind::Translation,
            target_lang: Some("en".to_string()),
            text: "Hello.".to_string(),
            backend: SpeechBackend::Ync,
            talker: "Microsoft Zira Desktop/SAPI5".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_host: None,
            output_device_id: None,
        }]
    );
}

#[test]
fn build_speech_requests_keeps_supertonic_language_and_speaker() {
    let config = parapper_config! {
        speech_mappings: vec![SpeechMapping {
            target_lang: Some("es_ES".to_string()),
            backend: SpeechBackend::LocalTts,
            talker: String::new(),
            local_tts_voice: Some(LocalTtsVoice::Supertonic2Onnx),
            local_tts_language: Some("es".to_string()),
            local_tts_speaker_id: Some(3),
            ..speech_mapping("speech-supertonic", SpeechSourceKind::Translation)
        }],
        ..ParapperConfig::default()
    };

    let requests = build_speech_requests(
        &config,
        "turn-1|es_ES",
        SpeechTextSource::Translation {
            target_lang: "es_ES",
        },
        true,
        "Hola.",
    );

    assert_eq!(
        speech_request_snapshots(&requests),
        vec![SpeechRequestSnapshot {
            id: "speech-turn-1|es_ES-speech-supertonic".to_string(),
            source_event_id: "turn-1|es_ES".to_string(),
            source_meta: source_meta("turn-1|es_ES", 1, 1),
            source_kind: SpeechSourceKind::Translation,
            target_lang: Some("es_ES".to_string()),
            text: "Hola.".to_string(),
            backend: SpeechBackend::LocalTts,
            talker: String::new(),
            local_tts_voice: Some(LocalTtsVoice::Supertonic2Onnx),
            local_tts_language: Some("es".to_string()),
            local_tts_speaker_id: Some(3),
            output_device_host: None,
            output_device_id: None,
        }]
    );
}
