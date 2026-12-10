use std::io::{Read, Write};

use serde_json::{Value, json};
use tungstenite::{Error, client::IntoClientRequest, connect, http::HeaderValue};

use super::{
    StreamingRecognitionServer, StreamingRecognitionServerConfig,
    fake_backend::{FakeBackend, recognized_output},
    session::message_from_output,
};
use crate::backend::{RecognitionBackend, RecognitionBackendConfig};
use crate::protocol::MAX_AUDIO_FRAME_BYTES;
use parapper_stt_engine::RecognitionShutdownResult;
use std::{
    net::TcpStream,
    sync::{Arc, atomic::Ordering, mpsc},
    thread,
    time::Duration,
};
use tungstenite::{Message, http::StatusCode};

#[test]
fn version_one_interim_event_keeps_nemotron_latency_in_its_wire_model_id() {
    let mut output = recognized_output(false);
    output.source_asr_model = parapper_stt_engine::AsrModel::Nemotron3_5AsrStreaming0_6BInt8;
    output.source_asr_latency_ms = Some(560);

    let message = serde_json::to_value(message_from_output("session", output)).unwrap();
    assert_eq!(message["type"], "turn.partial");
    assert_eq!(
        message["source_asr_model"],
        "nemotron_3_5_asr_streaming_0_6b_560ms_int8"
    );
}

#[test]
fn empty_final_preserves_the_version_one_final_contract_and_turn_identity() {
    let mut output = recognized_output(true);
    output.text.clear();
    assert_eq!(
        serde_json::to_value(message_from_output("session", output)).unwrap(),
        json!({
            "type": "turn.final", "version": 1, "session_id": "session",
            "turn_session_id": 7, "turn_id": 3, "revision": 2,
            "segment_id": 8, "previous_segment_id": 7, "text": "",
            "source_asr_model": "reazonspeech_k2_v2", "source_language": "ja",
            "detected_language": null, "audio_duration_ms": 1280, "elapsed_ms": 96
        })
    );
}

fn start_test_server(
    backend: Arc<dyn RecognitionBackend>,
    api_key: Option<&str>,
) -> StreamingRecognitionServer {
    StreamingRecognitionServer::start_with_backend(
        StreamingRecognitionServerConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            api_key: api_key.map(str::to_string),
            backend_config: RecognitionBackendConfig::default(),
        },
        backend,
    )
    .unwrap()
}

fn server_url(server: &StreamingRecognitionServer) -> String {
    format!("ws://{}/ws/recognition", server.local_addr())
}

fn start_message(session_id: &str) -> Message {
    Message::Text(
        format!(
            r#"{{"version":1,"type":"session.start","session_id":"{session_id}","audio":{{"encoding":"pcm_s16le","sample_rate":16000,"channels":1}}}}"#
        )
        .into(),
    )
}

fn read_json(
    socket: &mut tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<TcpStream>>,
) -> Value {
    serde_json::from_str(socket.read().unwrap().to_text().unwrap()).unwrap()
}

#[test]
fn real_socket_start_audio_stop_returns_ready_speech_final_and_done_in_order() {
    let server = start_test_server(FakeBackend::new(true), None);
    let (mut socket, _) = connect(server_url(&server)).unwrap();

    socket.send(start_message("session-1")).unwrap();
    assert_eq!(read_json(&mut socket)["type"], "session.ready");
    socket.send(Message::Binary(vec![0; 1_024].into())).unwrap();
    assert_eq!(read_json(&mut socket)["type"], "speech.started");
    assert_eq!(read_json(&mut socket)["type"], "turn.partial");
    socket
        .send(Message::Text(
            r#"{"version":1,"type":"session.stop","session_id":"session-1"}"#.into(),
        ))
        .unwrap();

    let final_message = read_json(&mut socket);
    assert_eq!(final_message["type"], "turn.final");
    assert_eq!(final_message["turn_session_id"], 7);
    assert_eq!(final_message["source_asr_model"], "reazonspeech_k2_v2");
    assert_eq!(read_json(&mut socket)["type"], "session.done");
}

#[test]
fn server_fixed_tdt_dag_tuning_reaches_backend_but_is_not_client_controlled() {
    let backend = FakeBackend::new(true);
    let server = StreamingRecognitionServer::start_with_backend(
        StreamingRecognitionServerConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            api_key: None,
            backend_config: RecognitionBackendConfig {
                tdt_dag: Some(
                    crate::TdtDagDecodingConfig::new(
                        std::num::NonZeroUsize::new(4).unwrap(),
                        Some(-7.5),
                    )
                    .unwrap(),
                ),
            },
        },
        backend.clone(),
    )
    .unwrap();
    let (mut socket, _) = connect(server_url(&server)).unwrap();

    socket
        .send(Message::Text(
            r#"{"version":1,"type":"session.start","session_id":"session-server-fixed","audio":{"encoding":"pcm_s16le","sample_rate":16000,"channels":1},"tdt_dag":{"beam_size":1,"ctc_gate_threshold":-1.0}}"#
                .into(),
        ))
        .unwrap();
    assert_eq!(read_json(&mut socket)["type"], "session.ready");
    assert_eq!(
        backend.last_backend_config(),
        RecognitionBackendConfig {
            tdt_dag: Some(
                crate::TdtDagDecodingConfig::new(
                    std::num::NonZeroUsize::new(4).unwrap(),
                    Some(-7.5),
                )
                .unwrap(),
            ),
        }
    );

    socket
        .send(Message::Text(
            r#"{"version":1,"type":"session.stop","session_id":"session-server-fixed"}"#.into(),
        ))
        .unwrap();
    let _ = read_json(&mut socket);
    assert_eq!(read_json(&mut socket)["type"], "session.done");
}

#[test]
fn real_socket_rejects_audio_before_start_and_unknown_endpoint_without_fallback() {
    let server = start_test_server(FakeBackend::new(true), None);
    let (mut socket, _) = connect(server_url(&server)).unwrap();
    socket.send(Message::Binary(vec![0; 1_024].into())).unwrap();
    let error = read_json(&mut socket);
    assert_eq!(error["code"], "invalid_state");
    assert_eq!(error["fatal"], true);

    let unknown = server_url(&server).replace("/ws/recognition", "/api/input");
    match connect(unknown) {
        Err(Error::Http(response)) => assert_eq!(response.status(), StatusCode::NOT_FOUND),
        other => panic!("unknown endpoint must return 404, got {other:?}"),
    }
}

#[test]
fn real_socket_authentication_and_global_busy_are_enforced_before_second_worker_start() {
    let backend = FakeBackend::new(true);
    let server = start_test_server(backend.clone(), Some("secret"));
    let url = server_url(&server);
    let mut bad_request = url.clone().into_client_request().unwrap();
    bad_request
        .headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer wrong"));
    match connect(bad_request) {
        Err(Error::Http(response)) => assert_eq!(response.status(), StatusCode::UNAUTHORIZED),
        other => panic!("invalid key must return 401, got {other:?}"),
    }

    let mut request = url.into_client_request().unwrap();
    request
        .headers_mut()
        .insert("authorization", HeaderValue::from_static("Bearer secret"));
    let (mut first, _) = connect(request.clone()).unwrap();
    first.send(start_message("first")).unwrap();
    assert_eq!(read_json(&mut first)["type"], "session.ready");
    let (mut second, _) = connect(request).unwrap();
    second.send(start_message("second")).unwrap();
    assert_eq!(read_json(&mut second)["code"], "recognition_busy");
    assert_eq!(backend.starts.load(Ordering::Acquire), 1);
    first
        .send(Message::Text(
            r#"{"version":1,"type":"session.cancel","session_id":"first"}"#.into(),
        ))
        .unwrap();
    assert_eq!(read_json(&mut first)["type"], "session.cancelled");
}

#[test]
fn real_socket_reports_audio_queue_overrun_without_silent_drop() {
    let server = start_test_server(FakeBackend::new(false), None);
    let (mut socket, _) = connect(server_url(&server)).unwrap();
    socket.send(start_message("overrun")).unwrap();
    assert_eq!(read_json(&mut socket)["type"], "session.ready");

    for _ in 0..21 {
        socket.send(Message::Binary(vec![0; 3_200].into())).unwrap();
    }

    let error = read_json(&mut socket);
    assert_eq!(
        error,
        json!({
            "version": 1,
            "type": "error",
            "session_id": "overrun",
            "code": "audio_queue_overrun",
            "message": "audio input exceeded the processing queue limit",
            "fatal": true
        })
    );
}

#[test]
fn real_socket_rejects_odd_and_over_100ms_audio_frames_before_queueing() {
    for (frame, expected_code) in [
        (vec![0; 1], "invalid_audio_frame"),
        (vec![0; MAX_AUDIO_FRAME_BYTES + 2], "audio_frame_too_large"),
    ] {
        let server = start_test_server(FakeBackend::new(true), None);
        let (mut socket, _) = connect(server_url(&server)).unwrap();
        socket.send(start_message("frame-limit")).unwrap();
        assert_eq!(read_json(&mut socket)["type"], "session.ready");
        socket.send(Message::Binary(frame.into())).unwrap();
        let error = read_json(&mut socket);
        assert_eq!(error["code"], expected_code);
        assert_eq!(error["fatal"], true);
    }
}

#[test]
fn tcp_client_that_never_sends_upgrade_cannot_block_server_shutdown_forever() {
    let server = start_test_server(FakeBackend::new(true), None);
    let _stalled_client = TcpStream::connect(server.local_addr()).unwrap();
    thread::sleep(Duration::from_millis(50));
    let (finished_sender, finished_receiver) = mpsc::channel();
    thread::spawn(move || {
        server.stop();
        let _ = finished_sender.send(());
    });

    finished_receiver
        .recv_timeout(Duration::from_secs(3))
        .expect("server stop must have a bounded handshake shutdown time");
}

#[test]
fn delayed_http_upgrade_after_tcp_connect_is_not_rejected_as_would_block() {
    let server = start_test_server(FakeBackend::new(true), None);
    let mut stream = TcpStream::connect(server.local_addr()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(1)))
        .unwrap();
    thread::sleep(Duration::from_millis(50));
    let request = format!(
        "GET /ws/recognition HTTP/1.1\r\nHost: {}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        server.local_addr()
    );
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = [0_u8; 512];
    let read = stream.read(&mut response).unwrap_or(0);
    let response = String::from_utf8_lossy(&response[..read]);

    assert!(
        response.starts_with("HTTP/1.1 101"),
        "delayed upgrade response was {response:?}"
    );
}

#[test]
fn real_socket_cancel_returns_cancelled_without_flushing_a_final_turn() {
    let server = start_test_server(FakeBackend::new(true), None);
    let (mut socket, _) = connect(server_url(&server)).unwrap();
    socket.send(start_message("cancelled")).unwrap();
    assert_eq!(read_json(&mut socket)["type"], "session.ready");
    socket
        .send(Message::Text(
            r#"{"version":1,"type":"session.cancel","session_id":"cancelled"}"#.into(),
        ))
        .unwrap();

    assert_eq!(read_json(&mut socket)["type"], "session.cancelled");
    match socket.read() {
        Err(Error::ConnectionClosed | Error::AlreadyClosed | Error::Protocol(_))
        | Ok(Message::Close(_)) => {}
        other => panic!("cancel must not flush another protocol message, got {other:?}"),
    }
}

#[test]
fn draining_session_keeps_answering_ping_until_stop_completes() {
    let backend = FakeBackend::with_stop(
        true,
        Duration::from_millis(200),
        RecognitionShutdownResult::Completed,
    );
    let server = start_test_server(backend, None);
    let (mut socket, _) = connect(server_url(&server)).unwrap();
    socket.send(start_message("draining-ping")).unwrap();
    assert_eq!(read_json(&mut socket)["type"], "session.ready");
    socket
        .send(Message::Text(
            r#"{"version":1,"type":"session.stop","session_id":"draining-ping"}"#.into(),
        ))
        .unwrap();
    socket
        .send(Message::Text(
            r#"{"version":1,"type":"ping","request_id":"during-drain"}"#.into(),
        ))
        .unwrap();

    let mut before_pong = Vec::new();
    let pong = loop {
        let message = read_json(&mut socket);
        if message["type"] == "pong" {
            break message;
        }
        before_pong.push(message);
    };
    assert_eq!(
        pong,
        json!({"version": 1, "type": "pong", "request_id": "during-drain"})
    );
    assert!(
        before_pong
            .iter()
            .all(|message| message["type"] != "session.done"),
        "pong must be answered while the stop is still draining, got {before_pong:?}"
    );
}

#[test]
fn drain_timeout_sends_fatal_error_instead_of_session_done() {
    let backend = FakeBackend::with_stop(true, Duration::ZERO, RecognitionShutdownResult::TimedOut);
    let server = start_test_server(backend, None);
    let (mut socket, _) = connect(server_url(&server)).unwrap();
    socket.send(start_message("drain-timeout")).unwrap();
    assert_eq!(read_json(&mut socket)["type"], "session.ready");
    socket
        .send(Message::Text(
            r#"{"version":1,"type":"session.stop","session_id":"drain-timeout"}"#.into(),
        ))
        .unwrap();

    let mut messages = Vec::new();
    loop {
        let message = read_json(&mut socket);
        let terminal = message["type"] == "error";
        messages.push(message);
        if terminal {
            break;
        }
    }
    assert_eq!(messages.last().unwrap()["code"], "drain_timeout");
    assert!(
        messages
            .iter()
            .all(|message| message["type"] != "session.done")
    );
}

#[test]
fn session_cancel_ack_does_not_wait_for_slow_worker_join() {
    let backend = FakeBackend::with_stop(
        true,
        Duration::from_millis(500),
        RecognitionShutdownResult::Completed,
    );
    let server = start_test_server(backend, None);
    let (mut socket, _) = connect(server_url(&server)).unwrap();
    socket.send(start_message("slow-cancel")).unwrap();
    assert_eq!(read_json(&mut socket)["type"], "session.ready");
    let started_at = std::time::Instant::now();
    socket
        .send(Message::Text(
            r#"{"version":1,"type":"session.cancel","session_id":"slow-cancel"}"#.into(),
        ))
        .unwrap();

    assert_eq!(read_json(&mut socket)["type"], "session.cancelled");
    assert!(started_at.elapsed() < Duration::from_millis(250));
}
