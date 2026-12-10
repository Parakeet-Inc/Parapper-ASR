use crate::{
    config::{DeliveryRouteSnapshot, ParapperConfig},
    delivery::{RecognizedTextOutput, dispatch_recognized_text, spawn_mute_check_if_needed},
    recognition::RecognitionStreamEvent,
    state::AppState,
};
use std::sync::mpsc::Sender;
use tauri::{AppHandle, Manager};

pub(crate) use parapper_stt_engine::ports::RecognitionOutputSink as TurnOutputSink;

pub(crate) struct WebSocketTurnOutputSink {
    sender: Sender<RecognitionStreamEvent>,
}

impl WebSocketTurnOutputSink {
    pub(crate) fn new(sender: Sender<RecognitionStreamEvent>) -> Self {
        Self { sender }
    }
}

impl parapper_stt_engine::ports::RecognitionOutputSink for WebSocketTurnOutputSink {
    fn emit(&mut self, output: RecognizedTextOutput) {
        if self
            .sender
            .send(RecognitionStreamEvent::Output(Box::new(output)))
            .is_err()
        {
            log::debug!("WebSocket recognition output receiver is gone");
        }
    }
}

pub(crate) struct CompositeTurnOutputSink {
    sinks: Vec<Box<dyn TurnOutputSink>>,
}

impl CompositeTurnOutputSink {
    pub(crate) fn new(sinks: Vec<Box<dyn TurnOutputSink>>) -> Self {
        Self { sinks }
    }
}

impl parapper_stt_engine::ports::RecognitionOutputSink for CompositeTurnOutputSink {
    fn emit(&mut self, output: RecognizedTextOutput) {
        let Some((last, preceding)) = self.sinks.split_last_mut() else {
            return;
        };
        for sink in preceding {
            sink.emit(output.clone());
        }
        last.emit(output);
    }
}

#[cfg(test)]
pub(crate) struct NoopTurnOutputSink;

#[cfg(test)]
impl parapper_stt_engine::ports::RecognitionOutputSink for NoopTurnOutputSink {
    fn emit(&mut self, _output: RecognizedTextOutput) {}
}

pub(crate) struct DeliveryTurnOutputSink {
    handle: AppHandle,
    config: ParapperConfig,
    route: DeliveryRouteSnapshot,
    shared_processing: bool,
}

impl DeliveryTurnOutputSink {
    pub(crate) fn new(handle: AppHandle, config: &ParapperConfig) -> Self {
        Self {
            handle,
            config: config.clone(),
            route: config.legacy_delivery_route(),
            shared_processing: false,
        }
    }

    pub(crate) fn new_for_source(
        handle: AppHandle,
        config: &ParapperConfig,
        source_id: &str,
    ) -> anyhow::Result<Self> {
        let route = config.resolved_delivery_route_for_source(source_id)?;
        Ok(Self {
            handle,
            config: config.clone(),
            route,
            shared_processing: false,
        })
    }

    /// Constructs a profile-owned sink with the delivery route resolved at
    /// profile startup. Subsequent live configuration updates may change
    /// shared translation/TTS rules, but cannot redirect an in-flight profile.
    pub(crate) fn new_for_stt_profile(
        handle: AppHandle,
        config: &ParapperConfig,
        profile_id: &str,
    ) -> anyhow::Result<Self> {
        let route = config.resolved_delivery_route_for_stt_profile(profile_id)?;
        Ok(Self {
            handle,
            config: config.clone(),
            route,
            shared_processing: true,
        })
    }

    #[cfg(test)]
    pub(crate) fn update_config(&mut self, config: &ParapperConfig) {
        self.config = config.clone();
    }
}

impl parapper_stt_engine::ports::RecognitionOutputSink for DeliveryTurnOutputSink {
    fn emit(&mut self, output: RecognizedTextOutput) {
        let config = self
            .handle
            .try_state::<AppState>()
            .and_then(|state| state.runtime_config_snapshot().ok())
            .unwrap_or_else(|| self.config.clone());
        let mute_check = spawn_mute_check_if_needed(&self.handle, &config);
        let mut route = self.route.clone();
        if self.shared_processing {
            config.apply_shared_processing_rules(&mut route);
        }
        dispatch_recognized_text(&self.handle, &config, mute_check, &output, &route);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    use tauri::Listener;

    use crate::{
        config::{AsrLanguage, AsrModel, DeliveryProfileConfig, RecognitionSourceConfig},
        delivery::{RecognitionSourceMeta, RecognizedTextMeta},
        recognition::events::RecognizedTextEvent,
    };

    #[test]
    fn websocket_only_sink_emits_the_complete_structured_output_once() {
        let (sender, receiver) = mpsc::channel();
        let expected = recognized_output("ws-only", "構造化出力。");
        let mut sink = WebSocketTurnOutputSink::new(sender);

        sink.emit(expected.clone());

        assert_eq!(
            receiver.try_iter().collect::<Vec<_>>(),
            vec![RecognitionStreamEvent::Output(Box::new(expected))]
        );
    }

    #[test]
    fn composite_sink_emits_the_same_output_once_to_each_sink() {
        let (first_sender, first_receiver) = mpsc::channel();
        let (second_sender, second_receiver) = mpsc::channel();
        let expected = recognized_output("composite", "複合出力。");
        let mut sink = CompositeTurnOutputSink::new(vec![
            Box::new(WebSocketTurnOutputSink::new(first_sender)),
            Box::new(WebSocketTurnOutputSink::new(second_sender)),
        ]);

        sink.emit(expected.clone());

        assert_eq!(
            first_receiver.try_iter().collect::<Vec<_>>(),
            vec![RecognitionStreamEvent::Output(Box::new(expected.clone()))]
        );
        assert_eq!(
            second_receiver.try_iter().collect::<Vec<_>>(),
            vec![RecognitionStreamEvent::Output(Box::new(expected))]
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn delivery_turn_output_sink_emit_dispatches_recognized_text_with_updated_config() {
        let handle = tauri_test_handle();
        let (sender, receiver) = mpsc::channel::<RecognizedTextEvent>();
        let _event_id = handle.listen("parapper://recognized-text", move |event| {
            let payload = serde_json::from_str::<RecognizedTextEvent>(event.payload())
                .expect("recognized text event payload should decode");
            sender
                .send(payload)
                .expect("recognized text event should be recorded");
        });
        let initial_config = parapper_config! {
            neo_http_enabled: false,
            debug_asr_audio_playback: false,
            ..ParapperConfig::default()
        };
        let updated_config = parapper_config! {
            neo_http_enabled: false,
            debug_asr_audio_playback: true,
            ..ParapperConfig::default()
        };
        let mut sink = DeliveryTurnOutputSink::new(handle, &initial_config);

        sink.update_config(&updated_config);
        sink.emit(recognized_output("turn-output-sink", "配信テスト。"));

        let event = receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("DeliveryTurnOutputSink should dispatch a recognized-text UI event");
        assert_eq!(event.id, "turn-output-sink");
        assert_eq!(event.text, "配信テスト。");
        assert!(event.is_final);
        assert_eq!(
            event.source.identity.source_id.as_str(),
            parapper_stt_engine::SourceId::LEGACY_SINGLE_SOURCE
        );
        assert_eq!(event.source.identity.channel_index, None);
        assert_eq!(event.source.turn_id, 1);
        assert_eq!(event.audio_frames, 2);
        assert_eq!(event.debug_asr_audio_samples, Some(vec![0.5, -0.5]));
        assert_eq!(
            event.debug_asr_audio_sample_rate,
            Some(crate::audio::ASR_SAMPLE_RATE),
            "emit must use the latest config passed through update_config"
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn source_delivery_route_remains_the_startup_snapshot_after_live_config_update() {
        let handle = tauri_test_handle();
        let (sender, receiver) = mpsc::channel::<RecognizedTextEvent>();
        let _event_id = handle.listen("parapper://recognized-text", move |event| {
            let payload = serde_json::from_str::<RecognizedTextEvent>(event.payload())
                .expect("recognized text event payload should decode");
            sender
                .send(payload)
                .expect("recognized text event should be recorded");
        });
        let mut startup_config = ParapperConfig::default();
        startup_config.input.recognition_sources = vec![RecognitionSourceConfig {
            source_id: "channel-1".to_owned(),
            speaker_label: "Speaker 1".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 0,
            delivery_profile_id: Some("startup-route".to_owned()),
            asr_route_policy: None,
        }];
        startup_config.delivery_profiles = vec![DeliveryProfileConfig {
            id: "startup-route".to_owned(),
            gui_enabled: false,
            translation_mapping_ids: Vec::new(),
            speech_mapping_ids: Vec::new(),
            http_profile_ids: Vec::new(),
            neo_text_enabled: false,
        }];
        let mut updated_config = startup_config.clone();
        updated_config.delivery_profiles[0].gui_enabled = true;
        let mut sink = DeliveryTurnOutputSink::new_for_source(handle, &startup_config, "channel-1")
            .expect("explicit source route should resolve at startup");

        sink.update_config(&updated_config);
        sink.emit(recognized_output("route-snapshot", "起動時の経路。"));

        assert!(
            receiver.recv_timeout(Duration::from_millis(100)).is_err(),
            "a live config update must not enable a GUI route excluded by the source startup snapshot"
        );
    }

    fn recognized_output(id: &str, text: &str) -> RecognizedTextOutput {
        RecognizedTextOutput {
            phrase: vec![0.5, -0.5].into(),
            text: text.to_string(),
            source_asr_model: AsrModel::ReazonSpeechK2V2,
            source_asr_latency_ms: None,
            source_language: AsrLanguage::Japanese,
            detected_language: None,
            meta: RecognizedTextMeta::replace_turn(
                id.to_string(),
                RecognitionSourceMeta {
                    identity: parapper_stt_engine::SourceIdentitySnapshot::legacy_single_source(),
                    turn_session_id: 1,
                    turn_id: 1,
                    turn_revision: 0,
                    output_sequence: 1,
                    segment_id: 1,
                    previous_segment_id: None,
                },
                true,
            ),
            elapsed_millis: 37,
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn interleaved_sources_keep_neo_text_ids_through_empty_final_and_next_turn() {
        use crate::connect::test_support::{MockHttpServer, json_response};
        use crate::recognition::output_receiver::TurnOutputReceiver;
        use serde_json::{Value, json};
        let server = MockHttpServer::start_until_idle(Duration::from_secs(1), |request, _| {
            assert!(request.starts_with("POST /api/input HTTP/1.1\r\n"));
            json_response("{}")
        });
        let mut config = ParapperConfig::default();
        config.neo.http_enabled = true;
        config.neo.http_port = server.port();
        let mut receiver = TurnOutputReceiver::new(Box::new(DeliveryTurnOutputSink::new(
            tauri_test_handle(),
            &config,
        )));
        let mut ids = std::collections::HashMap::new();
        // Producer/receiver boundary: ASR is bypassed. Exercise actual receiver,
        // dispatch, shared NEO queue and HTTP transport, including partials.
        for (index, (session, turn, text, is_final)) in [
            (991, 1, "A draft", false),
            (992, 1, "B draft", false),
            (991, 1, "", true),
            (991, 2, "A next", false),
            (992, 1, "B final", true),
            (991, 2, "A final", true),
        ]
        .into_iter()
        .enumerate()
        {
            let mut output = recognized_output("display", text);
            output.meta.source.turn_session_id = session;
            output.meta.source.identity.source_id = format!("neo-interleaved-{session}").into();
            output.meta.source.turn_id = turn;
            output.meta.source.output_sequence = u64::try_from(index).unwrap() + 1;
            output.meta.is_final = is_final;
            receiver.emit(output.clone());
            let raw = server.recv_request();
            let body: Value = serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
            let id = ids
                .entry((session, turn))
                .or_insert_with(|| body["textID"].clone());
            assert_eq!(
                body,
                json!({"Text": text, "fixedText": is_final, "textID": id})
            );
            if is_final {
                output.meta.source.output_sequence += 100;
                output.meta.is_final = false;
                output.text = "late replay".into();
                receiver.emit(output);
            }
        }
        assert_ne!(ids[&(991, 1)], ids[&(992, 1)]);
        assert_ne!(ids[&(991, 1)], ids[&(991, 2)]);
        assert_eq!(server.try_recv_request(Duration::from_secs(2)), None);
        server.join();
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "keeps real producer events, delayed replay, and all downstream effects visible in one regression"
    )]
    fn empty_final_turns_reach_legacy_apis_without_translation_or_speech_in_both_languages() {
        use crate::{
            connect::test_support::{MockHttpServer, json_response},
            recognition::{RecognitionDriver, RecognitionSession, events::TranslationTextEvent},
        };
        use parapper_stt_engine::transcription::task::{AsrRequest, AsrResult, AsrResultStatus};

        struct SuccessfulAsr {
            empty_first_turns: bool,
            final_attempts: usize,
            result: Option<AsrResult>,
            remaining_polls: u32,
            text: &'static str,
        }
        impl parapper_stt_engine::ports::AsrRequestRunner for SuccessfulAsr {
            fn submit(&mut self, request: AsrRequest) -> bool {
                self.remaining_polls = if request.kind
                    == parapper_stt_engine::transcription::task::AsrTaskKind::InterimDisplay
                {
                    0
                } else {
                    24
                };
                let text =
                    if request.target.first_segment_id == Some(parapper_stt_engine::SegmentId(1)) {
                        ""
                    } else if request.kind
                        == parapper_stt_engine::transcription::task::AsrTaskKind::InterimDisplay
                    {
                        "partial"
                    } else {
                        self.text
                    };
                let mut status =
                    AsrResultStatus::Ok(parapper_models::asr::AsrTranscript::from_text(text));
                if request.kind
                    == parapper_stt_engine::transcription::task::AsrTaskKind::Rerecognition
                {
                    self.final_attempts += 1;
                    if self.empty_first_turns {
                        status = match self.final_attempts {
                            1 => AsrResultStatus::Ok(
                                parapper_models::asr::AsrTranscript::from_text(""),
                            ),
                            2 => AsrResultStatus::Failed("final ASR failed".into()),
                            _ => status,
                        };
                    }
                }
                self.result = Some(AsrResult {
                    request_id: request.request_id,
                    kind: request.kind,
                    target: request.target,
                    route: request.route,
                    status,
                    completed_at_frame: request.created_at_frame,
                    elapsed_millis: 1,
                });
                true
            }
            fn try_recv_result(&mut self) -> Option<AsrResult> {
                if self.remaining_polls > 0 {
                    self.remaining_polls -= 1;
                    return None;
                }
                self.result.take()
            }
        }
        for empty_first_turns in [false, true] {
            for (session_id, source_lang, target_lang, text, model, interim_model) in [
                (
                    93,
                    "ja",
                    "en",
                    "こんにちは。",
                    AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8,
                    AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
                ),
                (
                    94,
                    "en",
                    "ja",
                    "Hello.",
                    AsrModel::NemoParakeetTdt0_6BV2Int8,
                    AsrModel::NemotronSpeechStreamingEn0_6BInt8,
                ),
            ] {
                let server =
                    MockHttpServer::start_until_idle(Duration::from_secs(2), |request, _| {
                        assert!(request.starts_with("POST / HTTP/1.1\r\n"));
                        if request.contains(r#""operation":"translate""#) {
                            json_response(
                                r#"{"operation":"translate","status":"success","text":"hello"}"#,
                            )
                        } else {
                            assert!(request.contains(r#""operation":"speech""#));
                            let id = crate::connect::test_support::request_id_from_plugin_request(
                                request,
                            );
                            json_response(&format!(
                                r#"{{"operation":"speech","status":"sended","id":"{id}"}}"#
                            ))
                        }
                    });
                let neo_server =
                    MockHttpServer::start_until_idle(Duration::from_secs(2), |request, _| {
                        assert!(request.starts_with("POST /api/input HTTP/1.1\r\n"));
                        json_response("{}")
                    });
                let legacy_server =
                    MockHttpServer::start_until_idle(Duration::from_secs(2), |request, _| {
                        assert!(request.starts_with("POST /events HTTP/1.1\r\n"));
                        json_response("{}")
                    });
                let handle = tauri_test_handle();
                let (ui_sender, ui) = mpsc::channel::<RecognizedTextEvent>();
                handle.listen("parapper://recognized-text", move |event| {
                    ui_sender
                        .send(serde_json::from_str(event.payload()).unwrap())
                        .unwrap();
                });
                let (translation_sender, translations) = mpsc::channel::<TranslationTextEvent>();
                handle.listen("parapper://translated-text", move |event| {
                    translation_sender
                        .send(serde_json::from_str(event.payload()).unwrap())
                        .unwrap();
                });
                let mut config = ParapperConfig::default();
                config.neo.http_enabled = true;
                config.neo.http_port = neo_server.port();
                config.streaming_recognition.enabled = true;
                config.streaming_recognition.mode = crate::config::DeveloperConnectionMode::Http;
                config.streaming_recognition.http_url =
                    format!("http://127.0.0.1:{}/events", legacy_server.port());
                config.turn.detector = crate::config::TurnDetector::Morph;
                config.turn.rerecognize_full_on_complete = true;
                config.turn.interim_result_enabled = true;
                config.turn.check_silence_ms = 256;
                config.segmentation.vad_interval_ms = 32;
                config.segmentation.segment_start_speech_ms = 64;
                config.asr.model = model;
                config.asr.language = model.language();
                config.asr.interim_model = Some(
                    parapper_models::asr::AsrModelConfig::with_default_params(interim_model),
                );
                config.translation.enabled = true;
                config.translation.send_timing = crate::config::NeoSendTiming::Final;
                config.translation.ync_plugin_port = server.port();
                config.translation.mappings = serde_json::from_value(serde_json::json!([
            {"id":"en", "input_source":{"kind":"all"}, "backend":"ync", "source_lang":source_lang, "target_lang":target_lang}
        ])).unwrap();
                config.speech.mappings = serde_json::from_value(serde_json::json!([
            {"id":"tts", "source_kind":"translation", "input_source":{"kind":"all"}, "target_lang":target_lang, "backend":"ync", "talker":"voice", "volume":0.0}
        ])).unwrap();
                let (ws_sender, websocket) = mpsc::channel();
                let sink = CompositeTurnOutputSink::new(vec![
                    Box::new(WebSocketTurnOutputSink::new(ws_sender)),
                    Box::new(DeliveryTurnOutputSink::new(handle, &config)),
                ]);
                let session = RecognitionSession::new_for_test_with_all_io(
                    &config,
                    session_id,
                    Box::new(SuccessfulAsr {
                        empty_first_turns,
                        final_attempts: 0,
                        result: None,
                        remaining_polls: 0,
                        text,
                    }),
                    Box::new(crate::recognition::turn_adapter::NoopTurnDecisionRunner),
                    Box::new(sink),
                    None,
                    None,
                );
                let mut runtime = RecognitionDriver::new(session, &config);
                // Exercise the producer's real Started/Extended/Closed events and timeout
                // ticks. Only native ASR inference is replaced with successful transcripts.
                // First interval produces no text and consumes a Segment ID without a Turn.
                // Completion responses then take 24 polls (768ms), longer than the timeout.
                for _ in 0..if empty_first_turns { 5 } else { 3 } {
                    for frame in 0..200 {
                        let speech = frame < 40;
                        runtime.push_vad_frame(
                            &[if speech { 0.5 } else { 0.0 }; 512],
                            parapper_models::vad::VadResult {
                                is_speech: speech,
                                probability: if speech { 1.0 } else { 0.0 },
                            },
                        );
                        runtime.step();
                    }
                }
                let outputs: Vec<_> = websocket
                    .try_iter()
                    .map(|event| match event {
                        RecognitionStreamEvent::Output(output) => *output,
                        RecognitionStreamEvent::SpeechStarted => {
                            panic!("unexpected speech-start event")
                        }
                    })
                    .collect();
                let finals: Vec<_> = outputs
                    .iter()
                    .filter(|output| output.meta.is_final)
                    .cloned()
                    .collect();
                if !empty_first_turns {
                    // Slow final ASR outlives the timeout: its result is final directly,
                    // without reopening the frozen Turn for another interim.
                    assert_eq!(
                        outputs
                            .iter()
                            .map(|output| (
                                output.meta.source.turn_id,
                                output.source_asr_model,
                                output.meta.is_final
                            ))
                            .collect::<Vec<_>>(),
                        vec![
                            (1, interim_model, false),
                            (1, model, true),
                            (2, interim_model, false),
                            (2, model, true)
                        ],
                    );
                }
                assert_eq!(
                    finals
                        .iter()
                        .filter(|output| output.text.is_empty())
                        .map(|output| output.meta.source.turn_id)
                        .collect::<Vec<_>>(),
                    if empty_first_turns {
                        vec![1, 2]
                    } else {
                        vec![]
                    }
                );
                let finals: Vec<_> = finals
                    .into_iter()
                    .filter(|output| !output.text.is_empty())
                    .collect();
                assert_eq!(
                    finals
                        .iter()
                        .map(|output| (output.meta.source.turn_id, output.text.as_str()))
                        .collect::<Vec<_>>(),
                    if empty_first_turns {
                        vec![(3, text), (4, text)]
                    } else {
                        vec![(1, text), (2, text)]
                    }
                );
                for expected in &finals {
                    let event = translations.recv_timeout(Duration::from_secs(5)).unwrap_or_else(|err| panic!("translation {session_id} cancel={empty_first_turns} turn={} {err:?}", expected.meta.source.turn_id));
                    assert_eq!(
                        (event.source, event.translated_text, event.is_final),
                        (expected.meta.source.clone(), "hello".into(), true)
                    );
                }
                // Inject replay at the producer/receiver boundary after actual confirmation.
                // Neither a new sequence nor a new revision may reopen the accepted Turn.
                for final_output in outputs.iter().filter(|output| output.meta.is_final) {
                    for is_final in [false, true] {
                        let mut replay = final_output.clone();
                        replay.meta.source.output_sequence += 100;
                        replay.meta.source.turn_revision += 1;
                        replay.meta.is_final = is_final;
                        replay.meta.update_mode =
                            parapper_stt_engine::RecognizedTextUpdateMode::Replace;
                        replay.text = "遅延した更新。".into();
                        runtime.io.output_sink.emit(replay);
                    }
                }
                assert_eq!(
                    ui.try_iter()
                        .map(|event| (event.source, event.text, event.is_final))
                        .collect::<Vec<_>>(),
                    outputs
                        .iter()
                        .map(|output| (
                            output.meta.source.clone(),
                            output.text.clone(),
                            output.meta.is_final
                        ))
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    websocket.try_iter().collect::<Vec<_>>(),
                    Vec::<RecognitionStreamEvent>::new()
                );
                let collect_json = |server: &MockHttpServer| {
                    let mut bodies = Vec::new();
                    while let Some(raw) = server.try_recv_request(Duration::from_secs(3)) {
                        bodies.push(
                            serde_json::from_str::<serde_json::Value>(
                                raw.split_once("\r\n\r\n").unwrap().1,
                            )
                            .unwrap(),
                        );
                    }
                    bodies
                };
                let legacy = collect_json(&legacy_server);
                assert_eq!(
                    legacy
                        .iter()
                        .map(|body| (
                            body["turn_session_id"].as_u64().unwrap(),
                            body["turn_id"].as_u64().unwrap(),
                            body["text"].as_str().unwrap(),
                            body["type"].as_str().unwrap()
                        ))
                        .collect::<Vec<_>>(),
                    outputs
                        .iter()
                        .map(|output| (
                            output.meta.source.turn_session_id,
                            output.meta.source.turn_id,
                            output.text.as_str(),
                            if output.meta.is_final {
                                "turn.final"
                            } else {
                                "turn.partial"
                            }
                        ))
                        .collect::<Vec<_>>()
                );
                let neo = collect_json(&neo_server);
                assert_eq!(
                    neo.iter()
                        .filter(|body| body["fixedText"] == true)
                        .map(|body| (
                            body["textID"]
                                .as_str()
                                .unwrap()
                                .rsplit_once('-')
                                .unwrap()
                                .1
                                .parse::<u64>()
                                .unwrap(),
                            body["Text"].as_str().unwrap()
                        ))
                        .collect::<Vec<_>>(),
                    outputs
                        .iter()
                        .filter(|output| output.meta.is_final)
                        .map(|output| (output.meta.source.turn_id, output.text.as_str()))
                        .collect::<Vec<_>>()
                );
                for body in &neo {
                    if body["fixedText"] == false {
                        assert!(
                            neo.iter()
                                .any(|final_body| final_body["textID"] == body["textID"]
                                    && final_body["fixedText"] == true)
                        );
                    }
                }
                neo_server.join();
                legacy_server.join();
                let mut expected_requests = Vec::new();
                for output in finals {
                    let id = output.meta.id;
                    expected_requests.push(serde_json::json!({"operation":"translate", "params":[{"id":id, "lang":target_lang, "text":text}]}));
                    expected_requests.push(serde_json::json!({"operation":"speech", "params":[{"id":format!("speech-{id}|{target_lang}-tts"), "talker":"voice", "text":"hello", "volume":1.0}]}));
                }
                let mut actual_requests = Vec::new();
                while let Some(raw) = server.try_recv_request(Duration::from_secs(3)) {
                    actual_requests.push(
                        serde_json::from_str::<serde_json::Value>(
                            raw.split_once("\r\n\r\n").unwrap().1,
                        )
                        .unwrap(),
                    );
                }
                actual_requests.sort_by_key(ToString::to_string);
                expected_requests.sort_by_key(ToString::to_string);
                assert_eq!(actual_requests, expected_requests);
                assert!(translations.try_recv().is_err());
                server.join();
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "keeps migration, live routing, and speech rule reordering in one session"
    )]
    fn live_translation_and_speech_rules_scope_consecutive_results_by_source_and_language() {
        use crate::connect::test_support::{MockHttpServer, json_response};
        use crate::recognition::events::TranslationTextEvent;
        let server = MockHttpServer::start_until_idle(Duration::from_secs(1), |request, _| {
            assert!(request.starts_with("POST / HTTP/1.1\r\n"));
            if request.contains(r#""operation":"translate""#) {
                json_response(r#"{"operation":"translate","status":"success","text":"hello"}"#)
            } else {
                assert!(request.contains(r#""operation":"speech""#));
                let id = crate::connect::test_support::request_id_from_plugin_request(request);
                json_response(&format!(
                    r#"{{"operation":"speech","status":"sended","id":"{id}"}}"#
                ))
            }
        });
        let handle = tauri_test_handle();
        let (sender, receiver) = mpsc::channel::<TranslationTextEvent>();
        handle.listen("parapper://translated-text", move |event| {
            sender
                .send(serde_json::from_str(event.payload()).unwrap())
                .unwrap();
        });
        let mut config = ParapperConfig::default();
        config.translation.enabled = true;
        config.translation.send_timing = crate::config::NeoSendTiming::Final;
        config.translation.ync_plugin_port = server.port();
        config.stt_profiles = ["stt-profile-1", "legacy-single-source"]
            .into_iter()
            .map(|id| shared_output_profile(id, &config))
            .collect();
        config.delivery_profiles = vec![DeliveryProfileConfig {
            id: "shared".to_owned(),
            gui_enabled: true,
            translation_mapping_ids: Vec::new(),
            speech_mapping_ids: Vec::new(),
            http_profile_ids: Vec::new(),
            neo_text_enabled: false,
        }];
        let mut sinks = ["stt-profile-1", "legacy-single-source"].map(|id| {
            DeliveryTurnOutputSink::new_for_stt_profile(handle.clone(), &config, id).unwrap()
        });
        // Start with old route snapshots, then add rules in the common settings.
        config.translation.mappings = serde_json::from_value(serde_json::json!([
            {"id":"shared-translation", "source_asr_model":null, "backend":"ync", "source_lang":"ja", "target_lang":"en"}
        ])).unwrap();
        config.speech.mappings = serde_json::from_value(serde_json::json!([
            {"id":"shared-tts", "source_kind":"recognition", "source_asr_model":"reazonspeech_k2_v2", "backend":"ync", "talker":"voice", "volume":0.0}
        ])).unwrap();
        for (source_id, sink) in ["stt-profile-1", "legacy-single-source"]
            .into_iter()
            .zip(&mut sinks)
        {
            sink.update_config(&config);
            let mut output =
                recognized_output(&format!("{source_id}-legacy"), "旧設定では送信しない。");
            output.meta.source.identity = parapper_stt_engine::SourceIdentitySnapshot::new(
                source_id.into(),
                source_id.to_owned(),
                "capture".to_owned(),
                Some(0),
            );
            output.meta.source.turn_id = 0;
            sink.emit(output);
        }
        config.translation.mappings[0].input_source = crate::config::MappingInput::All;
        config.speech.mappings[0].input_source = crate::config::MappingInput::All;
        config.speech.mappings[0].source_kind = crate::config::SpeechSourceKind::Translation;
        config.speech.mappings[0].target_lang = Some("en".to_owned());
        let mut expected_requests = Vec::new();
        let mut expected_sources = Vec::new();
        for turn in 1..=6 {
            if turn == 3 {
                config.translation.mappings = serde_json::from_value(serde_json::json!([
                    {"id":"first-ja", "input_source":{"kind":"profile","id":"stt-profile-1"}, "backend":"ync", "source_lang":"ja", "target_lang":"en"},
                    {"id":"second-en", "input_source":{"kind":"profile","id":"legacy-single-source"}, "backend":"ync", "source_lang":"en", "target_lang":"ja"}
                ])).unwrap();
                config.speech.mappings = serde_json::from_value(serde_json::json!([
                    {"id":"first-direct", "input_source":{"kind":"profile","id":"stt-profile-1"}, "source_kind":"recognition", "source_lang":"ja", "backend":"ync", "talker":"original", "volume":0.0},
                    {"id":"second-translated", "input_source":{"kind":"profile","id":"legacy-single-source"}, "source_kind":"translation", "target_lang":"ja", "backend":"ync", "talker":"localized", "volume":0.0},
                    {"id":"first-direct-alt", "input_source":{"kind":"profile","id":"stt-profile-1"}, "source_kind":"recognition", "source_lang":"ja", "backend":"ync", "talker":"alternate original", "volume":0.0},
                    {"id":"second-translated-alt", "input_source":{"kind":"profile","id":"legacy-single-source"}, "source_kind":"translation", "target_lang":"ja", "backend":"ync", "talker":"alternate localized", "volume":0.0}
                ])).unwrap();
            }
            if turn == 5 {
                config.speech.mappings.swap(0, 2);
                config.speech.mappings.swap(1, 3);
            }
            let (language, text) = if matches!(turn, 4 | 6) {
                ("en", "How are you?")
            } else {
                ("ja", "こんにちは。")
            };
            for (source_id, sink) in ["stt-profile-1", "legacy-single-source"]
                .into_iter()
                .zip(&mut sinks)
            {
                sink.update_config(&config);
                let id = format!("{source_id}-{turn}");
                let mut output = recognized_output(&id, text);
                output.detected_language = Some(language.to_owned());
                output.meta.source.identity = parapper_stt_engine::SourceIdentitySnapshot::new(
                    source_id.into(),
                    source_id.to_owned(),
                    "capture".to_owned(),
                    Some(0),
                );
                output.meta.source.turn_id = turn;
                // Producer output boundary: draft then confirmed text. ASR and
                // segmentation are bypassed; real dispatch/queues/HTTP/UI are used.
                output.meta.is_final = false;
                sink.emit(output.clone());
                output.meta.is_final = true;
                sink.emit(output.clone());
                let (target, speech_id, voice, speech_text) = match (turn, source_id) {
                    (1 | 2, _) => ("en", format!("speech-{id}|en-shared-tts"), "voice", "hello"),
                    (3, "stt-profile-1") => {
                        ("en", format!("speech-{id}-first-direct"), "original", text)
                    }
                    (4, "legacy-single-source") => (
                        "ja",
                        format!("speech-{id}|ja-second-translated"),
                        "localized",
                        "hello",
                    ),
                    (5, "stt-profile-1") => (
                        "en",
                        format!("speech-{id}-first-direct-alt"),
                        "alternate original",
                        text,
                    ),
                    (6, "legacy-single-source") => (
                        "ja",
                        format!("speech-{id}|ja-second-translated-alt"),
                        "alternate localized",
                        "hello",
                    ),
                    _ => continue,
                };
                expected_sources.push(output.meta.source.clone());
                expected_requests.push(serde_json::json!({"operation":"translate", "params":[{"id":id, "lang":target, "text":text}]}));
                expected_requests.push(serde_json::json!({"operation":"speech", "params":[{"id":speech_id, "talker":voice, "text":speech_text, "volume":1.0}]}));
            }
        }
        let mut actual_sources = Vec::new();
        for _ in &expected_sources {
            let event = receiver
                .recv_timeout(Duration::from_secs(20))
                .expect("each confirmed turn must reach the translation UI after worker startup");
            actual_sources.push(event.source);
            assert_eq!(
                (event.translated_text.as_str(), event.is_final),
                ("hello", true)
            );
        }
        let source_order =
            |source: &RecognitionSourceMeta| (source.identity.source_id.clone(), source.turn_id);
        actual_sources.sort_by_key(source_order);
        expected_sources.sort_by_key(source_order);
        assert_eq!(actual_sources, expected_sources);
        let mut requests = Vec::new();
        while let Some(raw) = server.try_recv_request(Duration::from_secs(2)) {
            requests.push(
                serde_json::from_str::<serde_json::Value>(raw.split_once("\r\n\r\n").unwrap().1)
                    .unwrap(),
            );
        }
        // Translation and speech have independent workers; compare complete
        // payloads while allowing them to interleave.
        requests.sort_by_key(ToString::to_string);
        expected_requests.sort_by_key(ToString::to_string);
        assert_eq!(requests, expected_requests);
        assert!(receiver.try_recv().is_err());
        server.join();
    }

    #[cfg(not(target_os = "macos"))]
    fn shared_output_profile(id: &str, config: &ParapperConfig) -> crate::config::SttProfileConfig {
        crate::config::SttProfileConfig {
            id: id.to_owned(),
            name: id.to_owned(),
            enabled: true,
            neo_http_enabled: false,
            developer_http_enabled: false,
            display_color: crate::config::SttProfileDisplayColor::Green,
            input: crate::config::SttProfileInputConfig {
                kind: crate::config::SttProfileInputKind::DesktopAudio,
                device_host: None,
                device_id: None,
                device_name: None,
                channel_index: 0,
                volume_db: 0.0,
                muted: false,
            },
            noise_cancellation: config.noise_cancellation.clone(),
            segmentation: config.segmentation.clone(),
            turn: config.turn.clone(),
            asr: config.asr.clone(),
            delivery_profile_id: Some("shared".to_owned()),
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn tauri_test_handle() -> tauri::AppHandle {
        let builder = tauri::Builder::default();
        #[cfg(any(windows, target_os = "linux"))]
        let builder = builder.any_thread();
        let app = builder
            .build(tauri::test::mock_context(tauri::test::noop_assets()))
            .expect("test app should build");
        app.handle().clone()
    }
}
