use super::{StreamingRecognitionServerConfig, session::run_session};
use crate::backend::RecognitionBackend;
use std::{net::TcpStream, sync::atomic::AtomicBool, time::Duration};
use tungstenite::{
    Message, WebSocket,
    handshake::server::{ErrorResponse, Request, Response},
    http::StatusCode,
};

const READ_POLL_INTERVAL: Duration = Duration::from_millis(20);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(2);
const WRITE_TIMEOUT: Duration = Duration::from_secs(2);
const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_millis(250);

#[allow(
    clippy::result_large_err,
    reason = "tungstenite fixes the handshake callback error response type"
)]
pub(super) fn handle_connection(
    stream: TcpStream,
    config: &StreamingRecognitionServerConfig,
    backend: &dyn RecognitionBackend,
    shutdown: &AtomicBool,
) {
    if stream.set_nonblocking(false).is_err()
        || stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT)).is_err()
        || stream.set_write_timeout(Some(WRITE_TIMEOUT)).is_err()
    {
        return;
    }
    let peer = stream.peer_addr().ok();
    let api_key = config.api_key.clone();
    let mut websocket = match tungstenite::accept_hdr(stream, move |request: &Request, response| {
        validate_upgrade(request, response, api_key.as_deref())
    }) {
        Ok(websocket) => websocket,
        Err(error) => {
            log::debug!("Streaming recognition upgrade rejected: {error}");
            return;
        }
    };
    if websocket
        .get_ref()
        .set_read_timeout(Some(READ_POLL_INTERVAL))
        .is_err()
    {
        return;
    }
    log::info!("Streaming recognition client connected: {peer:?}");
    run_session(&mut websocket, backend, config.backend_config, shutdown);
    finish_close_handshake(&mut websocket);
    log::info!("Streaming recognition client disconnected: {peer:?}");
}

fn finish_close_handshake(websocket: &mut WebSocket<TcpStream>) {
    let _ = websocket.close(None);
    let _ = websocket
        .get_ref()
        .set_read_timeout(Some(CLOSE_DRAIN_TIMEOUT));
    loop {
        match websocket.read() {
            Ok(Message::Close(_))
            | Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => {
                break;
            }
            Err(tungstenite::Error::Io(error))
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                break;
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
}

#[allow(
    clippy::result_large_err,
    reason = "tungstenite requires ErrorResponse in the handshake callback"
)]
fn validate_upgrade(
    request: &Request,
    response: Response,
    api_key: Option<&str>,
) -> Result<Response, ErrorResponse> {
    if request.uri().path() != "/ws/recognition" {
        return Err(http_error(
            StatusCode::NOT_FOUND,
            "WebSocket endpoint not found",
        ));
    }
    if let Some(api_key) = api_key {
        let authorized = request
            .headers()
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
            == Some(api_key);
        if !authorized {
            return Err(http_error(
                StatusCode::UNAUTHORIZED,
                "Invalid or missing API key",
            ));
        }
    }
    Ok(response)
}

fn http_error(status: StatusCode, message: &str) -> ErrorResponse {
    let mut response = ErrorResponse::new(Some(message.to_string()));
    *response.status_mut() = status;
    response
}
