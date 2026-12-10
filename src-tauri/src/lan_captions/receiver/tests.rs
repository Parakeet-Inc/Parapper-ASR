use std::{
    collections::HashMap,
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::{Duration, Instant},
};

use parapper_stt_engine::{AsrModelConfig, RecognizedTurn, SourceIdentitySnapshot};
use serde_json::json;
#[cfg(any(windows, target_os = "linux"))]
use tauri::Manager;
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    sync::{oneshot, watch},
    time::timeout,
};
use uuid::Uuid;
use wtransport::{ClientConfig, Endpoint, endpoint::ConnectOptions, tls::Sha256Digest};

#[cfg(any(windows, target_os = "linux"))]
use super::delivery::deliver_with_config;
use super::{
    ReceiverSlot, SOURCE_ID,
    runtime::{OFFER_TTL, Pairing, Pairings, ProfileOffer, ReceiverStatus, bind},
    stream::{accept_child, receive_captions, serve_children},
};
use crate::{
    config::{AsrLanguage, AsrModel},
    lan_captions::{
        ingress::CaptionIngress,
        pairing::offer_fragment,
        protocol::{CaptionRecognition, ChildProfile, NATIVE_PAGE},
    },
};
#[cfg(any(windows, target_os = "linux"))]
use crate::{
    config::{ParapperConfig, SttProfileInputKind},
    lan_captions::protocol::CaptionFrame,
    recognition::take_next_turn_session_id,
    state::AppState,
};

pub(super) fn profile_offer(id: &str, origin: &str, path: &str) -> ProfileOffer {
    ProfileOffer::new(
        Pairing {
            origin: origin.to_owned(),
            path: path.to_owned(),
            deadline: Instant::now() + OFFER_TTL,
        },
        SourceIdentitySnapshot::new(
            id.to_owned().into(),
            id.to_owned(),
            SOURCE_ID.to_owned(),
            None,
        ),
    )
}

#[cfg(any(windows, target_os = "linux"))]
#[test]
fn lan_turn_final_uses_translation_and_speech_settings_changed_after_its_draft() {
    use crate::{
        config::{NeoSendTiming, SttProfileInputConfig},
        connect::test_support::{MockHttpServer, json_response, request_id_from_plugin_request},
        state::tests::stt_profile,
    };
    let app = tauri::Builder::default()
        .any_thread()
        .build(tauri::test::mock_context(tauri::test::noop_assets()))
        .unwrap();
    let server = MockHttpServer::start_until_idle(Duration::from_secs(2), |request, _| {
        assert!(request.starts_with("POST / HTTP/1.1\r\n"));
        if request.contains(r#""operation":"translate""#) {
            json_response(r#"{"operation":"translate","status":"success","text":"hello"}"#)
        } else {
            let id = request_id_from_plugin_request(request);
            json_response(&json!({"operation":"speech","status":"sended","id":id}).to_string())
        }
    });
    let mut profile = stt_profile("child", "unused", 0);
    profile.input = SttProfileInputConfig {
        kind: SttProfileInputKind::LanCaption,
        ..Default::default()
    };
    let mut config = ParapperConfig {
        stt_profiles: vec![profile],
        ..ParapperConfig::default()
    };
    config.translation.ync_plugin_port = server.port();
    config.translation.send_timing = NeoSendTiming::Final;
    config.translation.mappings = serde_json::from_value(json!([
            {"id":"tr","backend":"ync","source_lang":"ja","input_source":{"kind":"all"},"target_lang":"en"}
        ]))
        .unwrap();
    config.speech.mappings = serde_json::from_value(json!([
            {"id":"voice","source_kind":"recognition","input_source":{"kind":"all"},"backend":"ync","talker":"voice","volume":0.0}
        ]))
        .unwrap();

    let session = take_next_turn_session_id();
    let mut ingress = CaptionIngress::new(session);
    let mut draft = None;
    // Start at the decoded child frame; ingress, dispatch, and both plugin queues are real.
    for (turn_id, sequence, is_final, enabled, text) in [
        (1, 1, false, true, "停止前"),
        (1, 2, true, false, "停止後"),
        (2, 3, false, false, "再開前"),
        (2, 4, true, true, "再開後"),
    ] {
        config.translation.enabled = enabled;
        config.speech.mappings[0].muted = !enabled;
        let frame = CaptionFrame {
            turn_id,
            sequence,
            is_final,
            text: text.into(),
            profile: None,
            recognition: None,
        };
        ingress
            .publish_frame(frame, Some(1), |output| {
                deliver_with_config(app.handle(), config.clone(), &output, &mut draft);
            })
            .unwrap();
    }
    let mut requests = Vec::new();
    for _ in 0..2 {
        let raw = server
            .try_recv_request(Duration::from_secs(10))
            .expect("plugin request");
        let body = raw.split_once("\r\n\r\n").unwrap().1;
        requests.push(serde_json::from_str::<serde_json::Value>(body).unwrap());
    }
    requests.sort_by_key(|body| body["operation"].as_str().unwrap().to_owned());
    let id = format!("lan-{session}-2");
    assert_eq!(
        requests,
        vec![
            json!({"operation":"speech","params":[{"id":format!("speech-{id}-voice"),"talker":"voice","text":"再開後","volume":1.0}]}),
            json!({"operation":"translate","params":[{"id":id,"lang":"en","text":"再開後"}]}),
        ]
    );
    assert!(server.try_recv_request(Duration::from_secs(3)).is_none());
    server.join();
}

async fn native_qr(receiver: &ReceiverSlot, profile_id: &str) -> (String, SocketAddr, [u8; 32]) {
    let slot = receiver.receiver.lock().await;
    let server = slot.as_ref().unwrap();
    let pairings = server.pairings.lock().unwrap();
    let token = pairings[profile_id]
        .pairing
        .path
        .strip_prefix("/captions/")
        .unwrap();
    let address = server.endpoint.local_addr().unwrap();
    let digest = server.certificate.digest;
    let fragment = offer_fragment(address, digest, token);
    (format!("{NATIVE_PAGE}#{fragment}"), address, digest)
}

#[cfg(any(windows, target_os = "linux"))]
#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "checks certificate renewal and the Start/Stop gate through the live sinks"
)]
async fn paired_children_keep_start_stop_delivery_across_certificate_renewal() {
    use crate::{
        config::SttProfileInputConfig,
        connect::test_support::{MockHttpServer, json_response},
        lan_captions::sender::CaptionSender,
        recognition::{RecognitionStatus, events::RecognizedTextEvent},
        state::tests::{stt_profile, test_app_state},
    };
    use tauri::Listener;

    let neo = MockHttpServer::start_until_idle(Duration::from_secs(2), |request, _| {
        assert!(request.starts_with("POST /api/input HTTP/1.1\r\n"));
        json_response("{}")
    });
    let receive_neo = || {
        let request = neo.recv_request();
        serde_json::from_str::<serde_json::Value>(request.split_once("\r\n\r\n").unwrap().1)
            .unwrap()
    };
    let mut profile = stt_profile("child", "unused", 0);
    profile.input = SttProfileInputConfig {
        kind: SttProfileInputKind::LanCaption,
        ..SttProfileInputConfig::default()
    };
    let mut second_profile = profile.clone();
    second_profile.id = "second-child".into();
    second_profile.name = "second child".into();
    let mut config = ParapperConfig {
        stt_profiles: vec![profile, second_profile],
        ..ParapperConfig::default()
    };
    config.neo.http_enabled = true;
    config.neo.http_port = neo.port();
    let app = tauri::Builder::default()
        .any_thread()
        .manage(test_app_state(&config, RecognitionStatus::Idle))
        .manage(ReceiverSlot::default())
        .build(tauri::test::mock_context(tauri::test::noop_assets()))
        .unwrap();
    let handle = app.handle();
    let (output, mut ui_events) = tokio::sync::mpsc::unbounded_channel::<RecognizedTextEvent>();
    handle.listen("parapper://recognized-text", move |event| {
        output
            .send(serde_json::from_str(event.payload()).unwrap())
            .unwrap();
    });

    timeout(Duration::from_secs(10), async {
        let receiver = handle.state::<ReceiverSlot>();
        let state = handle.state::<AppState>();
        receiver
            .start("child".to_owned(), "127.0.0.1", None, handle.clone())
            .await
            .unwrap();
        let (qr, address, digest) = native_qr(&receiver, "child").await;
        let mut child = CaptionSender::connect(&qr, &ChildProfile::default())
            .await
            .unwrap();

        let caption = |turn, revision, is_final, text: &str| {
            CaptionIngress::new(1).output(
                turn,
                revision,
                is_final,
                text.to_owned(),
                &CaptionRecognition::legacy_japanese(),
            )
        };
        let quiet = Duration::from_millis(250);
        child.send(&caption(1, 1, true, "開始前")).await.unwrap();
        assert!(timeout(quiet, ui_events.recv()).await.is_err());

        assert_eq!(
            state.start_audio_input(handle.clone()).await.unwrap(),
            RecognitionStatus::Listening
        );
        child.send(&caption(2, 2, false, "認識中")).await.unwrap();
        let draft = ui_events.recv().await.unwrap();
        assert!(!draft.is_final);
        assert_eq!(draft.text, "認識中");
        let neo_draft = receive_neo();
        let text_id = &neo_draft["textID"];
        assert!(text_id.is_string());
        assert_eq!(
            neo_draft,
            json!({"Text": "認識中", "fixedText": false, "textID": text_id})
        );

        // Move the certificate clock to expiry after the child has authenticated.
        receiver
            .receiver
            .lock()
            .await
            .as_mut()
            .unwrap()
            .certificate
            .not_after = time::OffsetDateTime::now_utc();
        receiver
            .start("second-child".to_owned(), "127.0.0.1", None, handle.clone())
            .await
            .unwrap();
        let (refreshed_qr, refreshed_address, refreshed_digest) =
            native_qr(&receiver, "second-child").await;
        assert_ne!(refreshed_digest, digest);
        assert_eq!(refreshed_address, address);
        let next_child = CaptionSender::connect(&refreshed_qr, &ChildProfile::default())
            .await
            .unwrap();
        drop(next_child);

        assert_eq!(
            state.stop_audio_input(handle).await,
            RecognitionStatus::Stopped
        );
        let cleared = ui_events.recv().await.unwrap();
        assert_eq!(cleared.id, draft.id);
        assert_eq!(cleared.source.turn_revision, draft.source.turn_revision + 1);
        assert!(cleared.is_final && cleared.text.is_empty());
        assert_eq!(
            receive_neo(),
            json!({"Text": "", "fixedText": true, "textID": text_id})
        );
        assert!(receiver.status("child".into()).await.connected);
        child.send(&caption(2, 3, true, "停止直後")).await.unwrap();
        child.send(&caption(3, 4, false, "停止中")).await.unwrap();
        assert!(timeout(quiet, ui_events.recv()).await.is_err());

        assert_eq!(
            state.start_audio_input(handle.clone()).await.unwrap(),
            RecognitionStatus::Listening
        );
        child
            .send(&caption(3, 5, true, "停止中から継続"))
            .await
            .unwrap();
        child
            .send(&caption(4, 6, true, "再開後の発話"))
            .await
            .unwrap();
        child.send(&caption(5, 7, true, "次の発話")).await.unwrap();
        for (turn_id, text) in [(4, "再開後の発話"), (5, "次の発話")] {
            let turn = ui_events.recv().await.unwrap();
            assert_eq!(turn.source.turn_id, turn_id);
            assert_eq!(turn.source.turn_session_id, draft.source.turn_session_id);
            assert!(turn.is_final);
            assert_eq!(turn.text, text);
            let request = receive_neo();
            let next_id = request["textID"].as_str().unwrap();
            assert!(next_id.ends_with(&format!("-{turn_id}")));
            assert_eq!(
                request,
                json!({"Text": text, "fixedText": true, "textID": next_id})
            );
        }
        assert!(ui_events.try_recv().is_err());
        state.stop_audio_input(handle).await;
        receiver.stop("child", handle).await;
        receiver.stop("second-child", handle).await;
    })
    .await
    .expect("LAN reception lifecycle timed out");
    // No other NEO request may arrive, including while recognition was stopped.
    assert!(neo.try_recv_request(Duration::from_secs(3)).is_none());
    neo.join();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "keeps concurrent children and QR reissue in one scenario"
)]
async fn concurrent_children_share_one_profile_and_keep_independent_turns_across_qr_reissue() {
    use crate::lan_captions::sender::CaptionSender;
    use parapper_stt_engine::SttProfileDisplayColor::{Blue, Green, Red};
    use tokio::sync::mpsc;

    const HOST_TOKEN: &str = "22222222222222222222222222222222";
    const NEW_VENUE_TOKEN: &str = "33333333333333333333333333333333";
    timeout(Duration::from_secs(10), async {
        let venue_token = crate::lan_captions::protocol::native_pairing_token();
        let (endpoint, certificate) =
            bind(Ipv4Addr::LOCALHOST, time::OffsetDateTime::now_utc()).unwrap();
        let digest = certificate.digest;
        let address = endpoint.local_addr().unwrap();
        let pairings = Arc::new(Pairings::new(HashMap::from([
            (
                "venue".to_owned(),
                profile_offer("venue", NATIVE_PAGE, &format!("/captions/{venue_token}")),
            ),
            (
                "host".to_owned(),
                profile_offer("host", NATIVE_PAGE, &format!("/captions/{HOST_TOKEN}")),
            ),
        ])));
        let qr = |token| format!("{NATIVE_PAGE}#{}", offer_fragment(address, digest, token));
        let (stop, stopped) = oneshot::channel();
        let (publish, mut outputs) = mpsc::unbounded_channel::<RecognizedTurn>();
        let (notify, mut statuses) = mpsc::unbounded_channel();
        let reception = watch::Sender::new(Some(1));
        let task = tokio::spawn(serve_children(
            endpoint,
            pairings.clone(),
            stopped,
            reception.subscribe(),
            move || {
                let publish = publish.clone();
                move |output| publish.send(output).unwrap()
            },
            move |status| notify.send(status).unwrap(),
        ));
        let mut first = CaptionSender::connect(
            &qr(&venue_token),
            &ChildProfile {
                name: "会場".into(),
                color: Some(Blue),
            },
        )
        .await
        .unwrap();
        assert_eq!(statuses.recv().await.unwrap().profile_id, "venue");
        let mut same_profile = CaptionSender::connect(
            &qr(&venue_token),
            &ChildProfile {
                name: "会場B".into(),
                color: Some(Green),
            },
        )
        .await
        .unwrap();
        assert!(statuses.recv().await.unwrap().connected);
        pairings
            .lock()
            .unwrap()
            .get_mut("venue")
            .unwrap()
            .pairing
            .path = format!("/captions/{NEW_VENUE_TOKEN}");
        let mut second = CaptionSender::connect(
            &qr(HOST_TOKEN),
            &ChildProfile {
                name: "司会".into(),
                color: Some(Red),
            },
        )
        .await
        .unwrap();
        assert_eq!(statuses.recv().await.unwrap().profile_id, "host");
        let recognition = CaptionRecognition::legacy_japanese();
        let draft = CaptionIngress::new(42).output(1, 1, false, "東京".to_owned(), &recognition);
        first.send(&draft).await.unwrap();
        let first_draft = outputs.recv().await.unwrap();
        same_profile.send(&draft).await.unwrap();
        let same_profile_draft = outputs.recv().await.unwrap();
        assert_eq!(
            same_profile_draft.meta.source.identity.source_id.as_str(),
            "venue"
        );
        assert_eq!(
            same_profile_draft.meta.source.identity.speaker_label,
            "会場B"
        );
        assert_ne!(first_draft.meta.id, same_profile_draft.meta.id);
        first
            .update_profile(ChildProfile {
                name: "  会場A  ".into(),
                color: Some(Red),
            })
            .await
            .unwrap();
        first.send(&draft).await.unwrap();
        let renamed = outputs.recv().await.unwrap();
        assert_eq!(renamed.meta.id, first_draft.meta.id);
        assert_eq!(renamed.meta.source.identity.speaker_label, "会場A");
        assert_eq!(renamed.meta.source.identity.display_color, Some(Red));
        same_profile.send(&draft).await.unwrap();
        let unchanged = outputs.recv().await.unwrap();
        assert_eq!(
            unchanged.meta.source.identity,
            same_profile_draft.meta.source.identity
        );
        first.update_profile(ChildProfile::default()).await.unwrap();
        first.send(&draft).await.unwrap();
        let defaults = outputs.recv().await.unwrap();
        assert_eq!(defaults.meta.id, first_draft.meta.id);
        assert_eq!(defaults.meta.source.identity.speaker_label, "venue");
        drop(same_profile);
        assert_eq!(
            outputs.recv().await.unwrap().meta.id,
            same_profile_draft.meta.id
        );
        assert!(statuses.recv().await.unwrap().connected);
        second.send(&draft).await.unwrap();
        let second_draft = outputs.recv().await.unwrap();
        let a = &first_draft.meta.source;
        let b = &second_draft.meta.source;
        assert_eq!(
            (&*a.identity.speaker_label, a.identity.display_color),
            ("会場", Some(Blue))
        );
        assert_eq!(
            (&*b.identity.speaker_label, b.identity.display_color),
            ("司会", Some(Red))
        );
        assert_eq!(a.identity.source_id.as_str(), "venue");
        assert_eq!(b.identity.source_id.as_str(), "host");
        assert_ne!(first_draft.meta.id, second_draft.meta.id);
        assert_eq!(a.turn_id, b.turn_id);

        drop(first);
        let cleared = outputs.recv().await.unwrap();
        assert_eq!(cleared.meta.id, first_draft.meta.id);
        assert!(cleared.meta.is_final && cleared.text.is_empty());
        assert_eq!(
            statuses.recv().await.unwrap(),
            ReceiverStatus {
                profile_id: "venue".to_owned(),
                running: true,
                connected: false,
            }
        );
        assert!(
            CaptionSender::connect(&qr(&venue_token), &ChildProfile::default())
                .await
                .is_err()
        );
        let mut reconnected =
            CaptionSender::connect(&qr(NEW_VENUE_TOKEN), &ChildProfile::default())
                .await
                .unwrap();
        assert!(statuses.recv().await.unwrap().connected);
        reconnected.send(&draft).await.unwrap();
        let new_draft = outputs.recv().await.unwrap();
        assert_eq!(new_draft.meta.source.identity.source_id.as_str(), "venue");
        assert_ne!(new_draft.meta.source.turn_session_id, a.turn_session_id);
        pairings.lock().unwrap().remove("venue");
        assert_eq!(outputs.recv().await.unwrap().meta.id, new_draft.meta.id);
        assert_eq!(
            statuses.recv().await.unwrap(),
            ReceiverStatus::stopped("venue".to_owned())
        );

        let final_output =
            CaptionIngress::new(42).output(1, 2, true, "東京です".to_owned(), &recognition);
        second.send(&final_output).await.unwrap();
        let finished = outputs.recv().await.unwrap();
        assert_eq!(finished.meta.id, second_draft.meta.id);
        assert!(finished.meta.is_final);
        assert_eq!(finished.text, "東京です");
        stop.send(()).unwrap();
        task.await.unwrap();
        assert!(!statuses.recv().await.unwrap().connected);
        assert!(outputs.try_recv().is_err());
    })
    .await
    .expect("multiple-client pairing timed out");
}

#[tokio::test]
async fn native_child_sends_legacy_frames_for_an_older_pc_pairing_qr() {
    use crate::lan_captions::sender::CaptionSender;

    let (endpoint, certificate) =
        bind(Ipv4Addr::LOCALHOST, time::OffsetDateTime::now_utc()).unwrap();
    // Legacy PCs issue a UUIDv4 and reject unknown JSON fields.
    let token = Uuid::new_v4().simple().to_string();
    let path = format!("/captions/{token}");
    let qr = format!(
        "{NATIVE_PAGE}#{}",
        offer_fragment(endpoint.local_addr().unwrap(), certificate.digest, &token)
    );
    let pc = async {
        let connection = accept_child(&endpoint, NATIVE_PAGE, &path).await.unwrap();
        let (_, stream) = connection.accept_uni().await.unwrap().unwrap();
        let mut lines = BufReader::new(stream).lines();
        for (sequence, is_final, text) in [(1, false, "こん"), (2, true, "こんにちは")] {
            let line = lines.next_line().await.unwrap().unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&line).unwrap(),
                json!({
                    "turn_id": 1, "sequence": sequence, "is_final": is_final, "text": text
                })
            );
        }
    };
    let child = async {
        let mut sender = CaptionSender::connect(&qr, &ChildProfile::default())
            .await
            .unwrap();
        sender
            .update_profile(ChildProfile {
                name: "PCが未対応の名前変更".to_owned(),
                color: None,
            })
            .await
            .unwrap();
        let source = CaptionIngress::new(4);
        for (revision, is_final, text) in [(1, false, "こん"), (2, true, "こんにちは")] {
            sender
                .send(&source.output(
                    1,
                    revision,
                    is_final,
                    text.into(),
                    &CaptionRecognition::legacy_japanese(),
                ))
                .await
                .unwrap();
        }
        sender
    };
    Box::pin(timeout(Duration::from_secs(10), async {
        tokio::join!(pc, child)
    }))
    .await
    .expect("legacy PC did not receive both captions");
}

#[tokio::test]
async fn paired_child_can_send_a_new_turn_after_an_unfinished_draft() {
    use crate::lan_captions::sender::CaptionSender;

    timeout(Duration::from_secs(10), async {
        let (endpoint, certificate) =
            bind(Ipv4Addr::LOCALHOST, time::OffsetDateTime::now_utc()).unwrap();
        let token = crate::lan_captions::protocol::native_pairing_token();
        let path = format!("/captions/{token}");
        let fragment = offer_fragment(endpoint.local_addr().unwrap(), certificate.digest, &token);
        let qr = format!("{NATIVE_PAGE}#{fragment}");
        let receiver = async {
            let connection = accept_child(&endpoint, NATIVE_PAGE, &path).await.unwrap();
            let mut ingress = CaptionIngress::new(42);
            let mut outputs = Vec::new();
            let (_session, mut reception) = watch::channel(Some(1));
            receive_captions(&connection, &mut ingress, &mut reception, |output| {
                outputs.push(output);
            })
            .await
            .unwrap();
            outputs
        };
        let child = async {
            let mut sender = CaptionSender::connect(&qr, &ChildProfile::default())
                .await
                .unwrap();
            let source = CaptionIngress::new(4);
            let japanese = AsrModelConfig::with_default_params(AsrModel::KanariaJaLocal);
            let multilingual =
                AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 160).unwrap();
            let english = AsrModelConfig::with_default_params(AsrModel::NemoParakeetTdt0_6BV2Int8);
            for (turn_id, revision, is_final, text, model, detected) in [
                (31, 1, false, "東京", japanese, None),
                (37, 1, false, "Hello", multilingual, Some("en")),
                (37, 2, true, "Hello there", multilingual, Some("en")),
                (38, 1, true, "Goodbye", english, None),
            ] {
                let recognition = CaptionRecognition {
                    model_config: model,
                    source_language: model.model.language(),
                    detected_language: detected.map(str::to_owned),
                };
                let output = source.output(turn_id, revision, is_final, text.into(), &recognition);
                sender.send(&output).await.unwrap();
            }
            sender.stream.finish().await.unwrap();
            sender
        };
        let (outputs, _sender) = tokio::join!(receiver, child);
        let japanese = (
            AsrModel::KanariaJaLocal,
            None,
            AsrLanguage::Japanese,
            Some("ja"),
        );
        let multilingual = (
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            Some(160),
            AsrLanguage::Multilingual,
            Some("en"),
        );
        let english = (
            AsrModel::NemoParakeetTdt0_6BV2Int8,
            None,
            AsrLanguage::English,
            Some("en"),
        );
        assert_eq!(
            outputs
                .iter()
                .map(|event| (
                    event.meta.source.output_sequence,
                    event.meta.source.turn_id,
                    event.meta.is_final,
                    event.text.as_str(),
                    (
                        event.source_asr_model,
                        event.source_asr_latency_ms,
                        event.source_language,
                        event.detected_language.as_deref()
                    ),
                ))
                .collect::<Vec<_>>(),
            [
                (1, 1, false, "東京", japanese),
                (2, 1, true, "", japanese),
                (3, 2, false, "Hello", multilingual),
                (4, 2, true, "Hello there", multilingual),
                (5, 3, true, "Goodbye", english),
            ]
        );
    })
    .await
    .expect("native pairing and send timed out");
}
