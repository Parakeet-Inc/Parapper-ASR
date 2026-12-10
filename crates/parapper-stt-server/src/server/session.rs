use crate::{
    backend::{
        BackendStartError, InputSendError, RecognitionBackend, RecognitionBackendConfig,
        RecognitionStreamEvent, StartedRecognitionSession,
    },
    protocol::{
        ErrorCode, PROTOCOL_VERSION, ProtocolAction, ProtocolError, ServerMessage, SessionProtocol,
    },
};
use anyhow::Result;
use parapper_stt_engine::{
    AsrLanguage, RecognitionShutdownResult, RecognizedTextOutput, SAMPLE_RATE_HZ,
};
use std::{
    net::TcpStream,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::{self, JoinHandle},
};
use tungstenite::{Message, WebSocket};

struct ActiveConnectionSession {
    session_id: String,
    recognition: StartedRecognitionSession,
    drain_receiver: Option<Receiver<RecognitionShutdownResult>>,
    drain_join: Option<JoinHandle<()>>,
}

#[allow(
    clippy::too_many_lines,
    reason = "the transport state loop mirrors the protocol actions in one auditable location"
)]
pub(super) fn run_session(
    websocket: &mut WebSocket<TcpStream>,
    backend: &dyn RecognitionBackend,
    backend_config: RecognitionBackendConfig,
    shutdown: &AtomicBool,
) {
    let mut protocol = SessionProtocol::new();
    let mut active: Option<ActiveConnectionSession> = None;

    loop {
        if let Some(session) = active.as_mut()
            && send_pending_events(websocket, session).is_err()
        {
            cancel_recognition_in_background(session);
            return;
        }
        if let Some(result) = active.as_mut().and_then(poll_drain_result) {
            let mut session = active.take().expect("polled active session");
            join_drain_thread(&mut session);
            if send_pending_events(websocket, &mut session).is_err() {
                return;
            }
            match result {
                RecognitionShutdownResult::Completed => {
                    if protocol.mark_done().is_err() {
                        return;
                    }
                    let _ = send_message(
                        websocket,
                        &ServerMessage::SessionDone {
                            version: PROTOCOL_VERSION,
                            session_id: session.session_id,
                        },
                    );
                }
                RecognitionShutdownResult::TimedOut => {
                    let _ = send_message(
                        websocket,
                        &ServerMessage::error(
                            Some(&session.session_id),
                            ErrorCode::DrainTimeout,
                            "recognition drain exceeded its time limit",
                        ),
                    );
                }
                RecognitionShutdownResult::Cancelled => {
                    let _ = send_message(
                        websocket,
                        &ServerMessage::error(
                            Some(&session.session_id),
                            ErrorCode::RecognitionFailed,
                            "recognition drain was cancelled",
                        ),
                    );
                }
            }
            return;
        }
        if shutdown.load(Ordering::Acquire) {
            if let Some(session) = active.as_mut() {
                session.recognition.input.take();
                if let Some(mut active_recognition) = session.recognition.active.take() {
                    active_recognition.cancel();
                }
                join_drain_thread(session);
                let _ = send_pending_events(websocket, session);
                let _ = send_message(
                    websocket,
                    &ServerMessage::error(
                        Some(&session.session_id),
                        ErrorCode::ServerStopping,
                        "Parapper is stopping",
                    ),
                );
            }
            return;
        }

        match websocket.read() {
            Ok(Message::Text(text)) => {
                let action = match protocol.on_text(text.as_str()) {
                    Ok(action) => action,
                    Err(error) => {
                        send_protocol_error(websocket, active.as_ref(), &error);
                        cancel_active(&mut active);
                        return;
                    }
                };
                match action {
                    ProtocolAction::Start {
                        session_id, audio, ..
                    } => match backend.start(&session_id, &audio, backend_config) {
                        Ok(recognition) => {
                            active = Some(ActiveConnectionSession {
                                session_id: session_id.clone(),
                                recognition,
                                drain_receiver: None,
                                drain_join: None,
                            });
                            if send_message(websocket, &ServerMessage::ready(&session_id)).is_err()
                            {
                                cancel_active(&mut active);
                                return;
                            }
                        }
                        Err(error) => {
                            let (code, message) = backend_error(error);
                            let _ = send_message(
                                websocket,
                                &ServerMessage::error(Some(&session_id), code, message),
                            );
                            return;
                        }
                    },
                    ProtocolAction::GracefulStop => {
                        if let Some(session) = active.as_mut() {
                            session.recognition.input.take();
                            begin_graceful_stop(session);
                        }
                    }
                    ProtocolAction::Cancel => {
                        if let Some(mut session) = active.take() {
                            session.recognition.input.take();
                            cancel_recognition_in_background(&mut session);
                            let _ = send_message(
                                websocket,
                                &ServerMessage::SessionCancelled {
                                    version: PROTOCOL_VERSION,
                                    session_id: session.session_id,
                                },
                            );
                        }
                        return;
                    }
                    ProtocolAction::Pong { request_id } => {
                        if send_message(
                            websocket,
                            &ServerMessage::Pong {
                                version: PROTOCOL_VERSION,
                                request_id,
                            },
                        )
                        .is_err()
                        {
                            cancel_active(&mut active);
                            return;
                        }
                    }
                    ProtocolAction::Audio { .. } => {}
                    #[cfg(test)]
                    ProtocolAction::None => {}
                }
            }
            Ok(Message::Binary(bytes)) => {
                if let Err(error) = protocol.on_binary(bytes.len()) {
                    send_protocol_error(websocket, active.as_ref(), &error);
                    cancel_active(&mut active);
                    return;
                }
                let Some(session) = active.as_ref() else {
                    return;
                };
                let Some(input_sender) = session.recognition.input.as_ref() else {
                    return;
                };
                match input_sender.try_send(pcm_s16le_to_f32(&bytes)) {
                    Ok(()) => {}
                    Err(InputSendError::Overrun) => {
                        let _ = send_message(
                            websocket,
                            &ServerMessage::error(
                                Some(&session.session_id),
                                ErrorCode::AudioQueueOverrun,
                                "audio input exceeded the processing queue limit",
                            ),
                        );
                        cancel_active(&mut active);
                        return;
                    }
                    Err(InputSendError::Disconnected) => {
                        let _ = send_message(
                            websocket,
                            &ServerMessage::error(
                                Some(&session.session_id),
                                ErrorCode::RecognitionFailed,
                                "recognition input worker disconnected",
                            ),
                        );
                        cancel_active(&mut active);
                        return;
                    }
                }
            }
            Ok(Message::Close(_))
            | Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => {
                cancel_active(&mut active);
                return;
            }
            Ok(_) => {}
            Err(tungstenite::Error::Io(error))
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) => {}
            Err(_) => {
                cancel_active(&mut active);
                return;
            }
        }
    }
}

fn backend_error(error: BackendStartError) -> (ErrorCode, &'static str) {
    match error {
        BackendStartError::Busy => (
            ErrorCode::RecognitionBusy,
            "another recognition session is active",
        ),
        BackendStartError::ModelUnavailable => (
            ErrorCode::ModelUnavailable,
            "recognition model is unavailable",
        ),
    }
}

fn cancel_active(active: &mut Option<ActiveConnectionSession>) {
    if let Some(mut session) = active.take() {
        session.recognition.input.take();
        cancel_recognition_in_background(&mut session);
    }
}

fn cancel_recognition_in_background(session: &mut ActiveConnectionSession) {
    let Some(mut active) = session.recognition.active.take() else {
        return;
    };
    if let Err(error) = thread::Builder::new()
        .name("parapper-recognition-cancel".to_string())
        .spawn(move || active.cancel())
    {
        log::warn!("Failed to spawn recognition cancellation: {error}");
    }
}

fn begin_graceful_stop(session: &mut ActiveConnectionSession) {
    let Some(mut active) = session.recognition.active.take() else {
        return;
    };
    let (sender, receiver) = mpsc::channel();
    session.drain_receiver = Some(receiver);
    let spawn = thread::Builder::new()
        .name("parapper-recognition-drain".to_string())
        .spawn(move || {
            let _ = sender.send(active.stop());
        });
    match spawn {
        Ok(handle) => session.drain_join = Some(handle),
        Err(error) => {
            log::warn!("Failed to spawn recognition drain: {error}");
            let (fallback_sender, fallback_receiver) = mpsc::channel();
            let _ = fallback_sender.send(RecognitionShutdownResult::Cancelled);
            session.drain_receiver = Some(fallback_receiver);
        }
    }
}

fn join_drain_thread(session: &mut ActiveConnectionSession) {
    if let Some(handle) = session.drain_join.take()
        && let Err(error) = handle.join()
    {
        log::warn!("Recognition drain thread panicked: {error:?}");
    }
}

fn poll_drain_result(session: &mut ActiveConnectionSession) -> Option<RecognitionShutdownResult> {
    let receiver = session.drain_receiver.as_ref()?;
    match receiver.try_recv() {
        Ok(result) => Some(result),
        Err(TryRecvError::Empty) => None,
        Err(TryRecvError::Disconnected) => Some(RecognitionShutdownResult::Cancelled),
    }
}

fn send_pending_events(
    websocket: &mut WebSocket<TcpStream>,
    session: &mut ActiveConnectionSession,
) -> Result<(), tungstenite::Error> {
    while let Ok(event) = session.recognition.event_receiver.try_recv() {
        match event {
            RecognitionStreamEvent::SpeechStarted => send_message(
                websocket,
                &ServerMessage::SpeechStarted {
                    version: PROTOCOL_VERSION,
                    session_id: session.session_id.clone(),
                },
            )?,
            RecognitionStreamEvent::Output(output) => {
                send_message(
                    websocket,
                    &message_from_output(&session.session_id, *output),
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn message_from_output(session_id: &str, output: RecognizedTextOutput) -> ServerMessage {
    let source = &output.meta.source;
    let source_asr_model = output.legacy_nemotron_id().unwrap_or_else(|| {
        serde_json::to_value(output.source_asr_model)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("{:?}", output.source_asr_model))
    });
    let source_language = source_language_code(output.source_language).to_string();
    let elapsed_ms = u64::try_from(output.elapsed_millis).unwrap_or(u64::MAX);
    if output.meta.is_final {
        let audio_duration_ms = u64::try_from(output.phrase.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(1_000)
            / u64::from(SAMPLE_RATE_HZ);
        ServerMessage::TurnFinal {
            version: PROTOCOL_VERSION,
            session_id: session_id.to_string(),
            turn_session_id: source.turn_session_id,
            turn_id: source.turn_id,
            revision: source.turn_revision,
            segment_id: source.segment_id,
            previous_segment_id: source.previous_segment_id,
            text: output.text,
            source_asr_model,
            source_language,
            detected_language: output.detected_language,
            audio_duration_ms,
            elapsed_ms,
        }
    } else {
        ServerMessage::TurnPartial {
            version: PROTOCOL_VERSION,
            session_id: session_id.to_string(),
            turn_session_id: source.turn_session_id,
            turn_id: source.turn_id,
            revision: source.turn_revision,
            segment_id: source.segment_id,
            previous_segment_id: source.previous_segment_id,
            text: output.text,
            source_asr_model,
            source_language,
            detected_language: output.detected_language,
            elapsed_ms,
        }
    }
}

fn source_language_code(language: AsrLanguage) -> &'static str {
    match language {
        AsrLanguage::Japanese => "ja",
        AsrLanguage::English => "en",
        AsrLanguage::EuropeanMultilingual | AsrLanguage::Multilingual => "mul",
    }
}

fn send_protocol_error(
    websocket: &mut WebSocket<TcpStream>,
    active: Option<&ActiveConnectionSession>,
    error: &ProtocolError,
) {
    let _ = send_message(
        websocket,
        &ServerMessage::error(
            active.map(|session| session.session_id.as_str()),
            error.code,
            error.message.clone(),
        ),
    );
}

fn send_message(
    websocket: &mut WebSocket<TcpStream>,
    message: &ServerMessage,
) -> Result<(), tungstenite::Error> {
    let text = serde_json::to_string(message).unwrap_or_else(|_| {
        r#"{"version":1,"type":"error","session_id":null,"code":"recognition_failed","message":"response serialization failed","fatal":true}"#.to_string()
    });
    websocket.send(Message::Text(text.into()))
}

fn pcm_s16le_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0)
        .collect()
}
