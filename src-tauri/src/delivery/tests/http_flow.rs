use super::fixtures::*;

#[cfg(not(target_os = "macos"))]
#[test]
fn speech_requests_are_sent_in_queue_order() {
    let (id_sender, id_receiver) = mpsc::channel::<String>();
    let server = MockHttpServer::start(2, move |request, index| {
        handle_speech_test_request(request, &id_sender, index == 0)
    });
    let port = server.port();
    spawn_speech_requests(
        None,
        vec![QueuedSpeechRequest {
            port,
            id: "speech-order-1".to_string(),
            source_event_id: "speech-order-1".to_string(),
            source_meta: source_meta("speech-order-1", 1, 1),
            source_kind: SpeechSourceKind::Recognition,
            target_lang: None,
            text: "first".to_string(),
            backend: SpeechBackend::Ync,
            talker: "ずんだもん/VOICEVOX".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_host: None,
            output_device_id: None,
            volume: 1.0,
        }],
    );
    spawn_speech_requests(
        None,
        vec![QueuedSpeechRequest {
            port,
            id: "speech-order-2".to_string(),
            source_event_id: "speech-order-2".to_string(),
            source_meta: source_meta("speech-order-2", 2, 2),
            source_kind: SpeechSourceKind::Recognition,
            target_lang: None,
            text: "second".to_string(),
            backend: SpeechBackend::Ync,
            talker: "ずんだもん/VOICEVOX".to_string(),
            local_tts_voice: None,
            local_tts_language: None,
            local_tts_speaker_id: None,
            output_device_host: None,
            output_device_id: None,
            volume: 1.0,
        }],
    );

    let ids = vec![
        id_receiver.recv_timeout(Duration::from_secs(1)).unwrap(),
        id_receiver.recv_timeout(Duration::from_secs(1)).unwrap(),
    ];
    assert_eq!(ids, vec!["speech-order-1", "speech-order-2"]);
    server.join();
}

#[cfg(not(target_os = "macos"))]
#[test]
#[expect(clippy::too_many_lines)]
fn consecutive_speech_requests_are_received_by_mock_in_queue_order() {
    let response_delay = Duration::from_millis(20);
    let server = TimedMockHttpServer::start(4, move |request, _index| {
        let request_id = request_id_from_plugin_request(request);
        std::thread::sleep(response_delay);
        let body = format!(
            r#"{{"operation":"speech","status":"sended","id":"{request_id}","text":"ok"}}"#
        );
        json_response(&body)
    });
    let port = server.port();
    let started_at = Instant::now();

    spawn_speech_requests(
        None,
        vec![
            QueuedSpeechRequest {
                port,
                id: "speech-consecutive-1".to_string(),
                source_event_id: "speech-consecutive-1".to_string(),
                source_meta: source_meta("speech-consecutive", 1, 1),
                source_kind: SpeechSourceKind::Recognition,
                target_lang: None,
                text: "first".to_string(),
                backend: SpeechBackend::Ync,
                talker: "Microsoft Zira Desktop/SAPI5".to_string(),
                local_tts_voice: None,
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_host: None,
                output_device_id: None,
                volume: 1.0,
            },
            QueuedSpeechRequest {
                port,
                id: "speech-consecutive-2".to_string(),
                source_event_id: "speech-consecutive-2".to_string(),
                source_meta: source_meta("speech-consecutive", 2, 2),
                source_kind: SpeechSourceKind::Recognition,
                target_lang: None,
                text: "second".to_string(),
                backend: SpeechBackend::Ync,
                talker: "Microsoft Zira Desktop/SAPI5".to_string(),
                local_tts_voice: None,
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_host: None,
                output_device_id: None,
                volume: 1.0,
            },
            QueuedSpeechRequest {
                port,
                id: "speech-consecutive-3".to_string(),
                source_event_id: "speech-consecutive-3".to_string(),
                source_meta: source_meta("speech-consecutive", 3, 3),
                source_kind: SpeechSourceKind::Recognition,
                target_lang: None,
                text: "third".to_string(),
                backend: SpeechBackend::Ync,
                talker: "Microsoft Zira Desktop/SAPI5".to_string(),
                local_tts_voice: None,
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_host: None,
                output_device_id: None,
                volume: 1.0,
            },
            QueuedSpeechRequest {
                port,
                id: "speech-consecutive-4".to_string(),
                source_event_id: "speech-consecutive-4".to_string(),
                source_meta: source_meta("speech-consecutive", 4, 4),
                source_kind: SpeechSourceKind::Recognition,
                target_lang: None,
                text: "fourth".to_string(),
                backend: SpeechBackend::Ync,
                talker: "Microsoft Zira Desktop/SAPI5".to_string(),
                local_tts_voice: None,
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_host: None,
                output_device_id: None,
                volume: 1.0,
            },
        ],
    );

    let mut received_ids = Vec::new();
    for _ in 0..4 {
        let received = server.recv_request();
        let elapsed = received.received_at.duration_since(started_at);
        let request_id = request_id_from_plugin_request(&received.raw).to_string();
        println!(
            "mock_received_speech id={} elapsed_ms={}",
            request_id,
            elapsed.as_millis()
        );
        assert!(
            received.raw.contains(r#""operation":"speech""#),
            "mock received a non-speech request: {}",
            received.raw
        );
        assert!(
            received
                .raw
                .contains(r#""talker":"Microsoft Zira Desktop/SAPI5""#),
            "mock received an unexpected talker: {}",
            received.raw
        );
        received_ids.push(request_id);
    }

    assert_eq!(
        received_ids,
        vec![
            "speech-consecutive-1",
            "speech-consecutive-2",
            "speech-consecutive-3",
            "speech-consecutive-4",
        ]
    );
    server.join();
}

#[cfg(not(target_os = "macos"))]
#[test]
fn consecutive_translation_results_send_speech_to_mock_in_queue_order() {
    let speech_response_delay = Duration::from_millis(20);
    let max_expected_receive_elapsed = Duration::from_secs(1);
    let server = start_translation_speech_mock(speech_response_delay);
    let config = translation_speech_config(server.port());
    let started_at = Instant::now();

    send_mock_translation_turns(&config);
    let (mut translated_ids, mut speech_ids) =
        collect_translation_speech_mock_requests(&server, started_at, max_expected_receive_elapsed);

    translated_ids.sort();
    speech_ids.sort();
    assert_eq!(
        translated_ids,
        vec![
            "turn-translation-1",
            "turn-translation-2",
            "turn-translation-3",
            "turn-translation-4",
        ]
    );
    assert_eq!(
        speech_ids,
        vec![
            "speech-turn-translation-1|en-speech-en",
            "speech-turn-translation-2|en-speech-en",
            "speech-turn-translation-3|en-speech-en",
            "speech-turn-translation-4|en-speech-en",
        ]
    );
    server.join();
}

#[cfg(not(target_os = "macos"))]
#[test]
fn final_only_translation_and_translation_speech_are_sent_once_for_interim_and_final_pair() {
    let server = TimedMockHttpServer::start_until_idle(
        Duration::from_millis(500),
        move |request, _index| {
            let request_id = request_id_from_plugin_request(request);
            if request.contains(r#""operation":"translate""#) {
                let body = format!(
                    r#"{{"operation":"translate","status":"success","id":"{request_id}","lang":"en","text":"translated {request_id}"}}"#
                );
                return json_response(&body);
            }
            assert!(
                request.contains(r#""operation":"speech""#),
                "unexpected mock request: {request}"
            );
            let body = format!(
                r#"{{"operation":"speech","status":"sended","id":"{request_id}","text":"ok"}}"#
            );
            json_response(&body)
        },
    );
    let config = translation_speech_config(server.port());
    let outputs = [
        recognized_output("turn-translation-once", 1, "翻訳途中です...", false),
        recognized_output("turn-translation-once", 1, "翻訳確定です。", true),
    ];

    for output in &outputs {
        if let Some(request) = build_translation_request(&config, "turn-translation-once", output) {
            let translations = translate_and_spawn_speech_for_test(&request)
                .expect("mock translation should succeed");
            assert_eq!(
                translations,
                vec![(
                    "en".to_string(),
                    "translated turn-translation-once".to_string()
                )]
            );
        }
    }

    let mut translated_ids = Vec::new();
    let mut speech_ids = Vec::new();
    for _ in 0..2 {
        let received = server.recv_request();
        let request_id = request_id_from_plugin_request(&received.raw).to_string();
        if received.raw.contains(r#""operation":"translate""#) {
            translated_ids.push(request_id);
        } else {
            assert!(received.raw.contains(r#""operation":"speech""#));
            speech_ids.push(request_id);
        }
    }

    assert_eq!(translated_ids, vec!["turn-translation-once"]);
    assert_eq!(
        speech_ids,
        vec!["speech-turn-translation-once|en-speech-en"]
    );
    assert!(
        server
            .try_recv_request(Duration::from_millis(500))
            .is_none(),
        "interim/final pair must not send extra translation or speech requests"
    );
    server.join();
}

#[cfg(not(target_os = "macos"))]
#[test]
fn non_final_translation_result_does_not_send_speech_to_mock() {
    let server = TimedMockHttpServer::start_until_idle(
        Duration::from_millis(500),
        move |request, _index| {
            let request_id = request_id_from_plugin_request(request);
            if request.contains(r#""operation":"translate""#) {
                let body = format!(
                    r#"{{"operation":"translate","status":"success","id":"{request_id}","lang":"en","text":"translated {request_id}"}}"#
                );
                return json_response(&body);
            }
            assert!(
                request.contains(r#""operation":"speech""#),
                "unexpected mock request: {request}"
            );
            let body = format!(
                r#"{{"operation":"speech","status":"sended","id":"{request_id}","text":"ok"}}"#
            );
            json_response(&body)
        },
    );
    let config = parapper_config! {
        translation_send_timing: NeoSendTiming::Interim,
        ..translation_speech_config(server.port())
    };
    let recognized_text_id = "turn-translation-interim";
    let output = RecognizedTextOutput {
        phrase: vec![0.0, 1.0].into(),
        detected_language: Some("ja".to_string()),
        ..recognized_output(recognized_text_id, 1, "翻訳途中です...", false)
    };
    let request = build_translation_request(&config, recognized_text_id, &output)
        .expect("Namo-style interim translation request should be built");

    let translations =
        translate_and_spawn_speech_for_test(&request).expect("mock translation should succeed");

    assert_eq!(
        translations,
        vec![("en".to_string(), format!("translated {recognized_text_id}"))]
    );
    let received = server.recv_request();
    assert!(received.raw.contains(r#""operation":"translate""#));
    assert!(
        server
            .try_recv_request(Duration::from_millis(500))
            .is_none(),
        "non-final translation result must not trigger speech"
    );
    server.join();
}

fn start_translation_speech_mock(speech_response_delay: Duration) -> TimedMockHttpServer {
    TimedMockHttpServer::start(8, move |request, _index| {
        let request_id = request_id_from_plugin_request(request);
        if request.contains(r#""operation":"translate""#) {
            let body = format!(
                r#"{{"operation":"translate","status":"success","id":"{request_id}","lang":"en","text":"translated {request_id}"}}"#
            );
            return json_response(&body);
        }
        assert!(
            request.contains(r#""operation":"speech""#),
            "unexpected mock request: {request}"
        );
        std::thread::sleep(speech_response_delay);
        let body = format!(
            r#"{{"operation":"speech","status":"sended","id":"{request_id}","text":"ok"}}"#
        );
        json_response(&body)
    })
}

fn translation_speech_config(port: u16) -> ParapperConfig {
    parapper_config! {
        translation_enabled: true,
        ync_plugin_port: port,
        translation_send_timing: NeoSendTiming::Final,
        translation_mappings: vec![TranslationMapping {
            ..translation_mapping("translate-en", "en")
        }],
        speech_mappings: vec![SpeechMapping {
            target_lang: Some("en".to_string()),
            talker: "Microsoft Zira Desktop/SAPI5".to_string(),
            ..speech_mapping("speech-en", SpeechSourceKind::Translation)
        }],
        ..ParapperConfig::default()
    }
}

fn send_mock_translation_turns(config: &ParapperConfig) {
    for turn_index in 1..=4 {
        let recognized_text_id = format!("turn-translation-{turn_index}");
        let text = format!("翻訳テスト{turn_index}。");
        let output = recognized_output(&recognized_text_id, turn_index, &text, true);
        let request = build_translation_request(config, &recognized_text_id, &output)
            .expect("final translation request should be built");
        let translations =
            translate_and_spawn_speech_for_test(&request).expect("mock translation should succeed");
        assert_eq!(
            translations,
            vec![("en".to_string(), format!("translated {recognized_text_id}"))]
        );
    }
}

fn collect_translation_speech_mock_requests(
    server: &TimedMockHttpServer,
    started_at: Instant,
    max_expected_receive_elapsed: Duration,
) -> (Vec<String>, Vec<String>) {
    let mut translated_ids = Vec::new();
    let mut speech_ids = Vec::new();
    for _ in 0..8 {
        let received = server.recv_request();
        let elapsed = received.received_at.duration_since(started_at);
        let request_id = request_id_from_plugin_request(&received.raw).to_string();
        if received.raw.contains(r#""operation":"translate""#) {
            println!(
                "mock_received_translate id={} elapsed_ms={}",
                request_id,
                elapsed.as_millis()
            );
            translated_ids.push(request_id);
        } else {
            assert_translation_speech_request(
                &received.raw,
                &request_id,
                elapsed,
                max_expected_receive_elapsed,
            );
            speech_ids.push(request_id);
        }
    }
    (translated_ids, speech_ids)
}

fn assert_translation_speech_request(
    request: &str,
    request_id: &str,
    elapsed: Duration,
    max_expected_receive_elapsed: Duration,
) {
    assert!(
        request.contains(r#""operation":"speech""#),
        "mock received unexpected request: {request}"
    );
    println!(
        "mock_received_translation_speech id={} elapsed_ms={}",
        request_id,
        elapsed.as_millis()
    );
    assert!(
        elapsed < max_expected_receive_elapsed,
        "translation speech POST did not reach the mock promptly: elapsed={elapsed:?}, request={request}"
    );
    assert!(
        request.contains(r#""talker":"Microsoft Zira Desktop/SAPI5""#),
        "mock received an unexpected talker: {request}"
    );
}

fn handle_speech_test_request(
    request: &str,
    id_sender: &mpsc::Sender<String>,
    delay_response: bool,
) -> String {
    let request_id = request_id_from_plugin_request(request).to_string();
    id_sender.send(request_id.clone()).unwrap();
    if delay_response {
        std::thread::sleep(Duration::from_millis(180));
    }
    let body =
        format!(r#"{{"operation":"speech","status":"sended","id":"{request_id}","text":"ok"}}"#);
    json_response(&body)
}
