use super::{
    listener::LocalTranslationServerState,
    neo::neo_json_response,
    openai::{chat_completion_response, openai_error_response},
};
use anyhow::Result;
use serde::Serialize;
use tiny_http::{Header, Method, Request, Response, StatusCode};

pub(super) const YNC_PATH: &str = "/";
const OPENAI_PATH: &str = "/v1/chat/completions";

pub(super) fn handle_http_request(mut request: Request, state: &LocalTranslationServerState) {
    let method = request.method().clone();
    let path = request.url().to_string();
    let remote = request
        .remote_addr()
        .map_or_else(|| "unknown".to_string(), std::string::ToString::to_string);
    let response = if accepts_local_translation_request(&method, &path) {
        let mut body = String::new();
        match request.as_reader().read_to_string(&mut body) {
            Ok(_) => translation_response_for_path(&path, &body, state, &remote),
            Err(err) => {
                log::warn!(
                    "Local translation server failed to read request body remote={} method={} path={} error={}",
                    remote,
                    method.as_str(),
                    path,
                    err
                );
                openai_error_response(
                    StatusCode(400),
                    format!("failed to read request body: {err}"),
                )
            }
        }
    } else {
        log::warn!(
            "Local translation server rejected request remote={} method={} path={}",
            remote,
            method.as_str(),
            path
        );
        openai_error_response(
            StatusCode(404),
            "local translation server only accepts POST / or POST /v1/chat/completions".to_string(),
        )
    };
    if let Err(err) = request.respond(response) {
        log::warn!("Failed to send local translation server response: {err}");
    }
}

pub(super) fn accepts_local_translation_request(method: &Method, path: &str) -> bool {
    accepts_ync_request(method, path) || accepts_openai_request(method, path)
}

pub(super) fn accepts_ync_request(method: &Method, path: &str) -> bool {
    method == &Method::Post && path == YNC_PATH
}

pub(super) fn accepts_openai_request(method: &Method, path: &str) -> bool {
    method == &Method::Post && path == OPENAI_PATH
}

fn translation_response_for_path(
    path: &str,
    body: &str,
    state: &LocalTranslationServerState,
    remote: &str,
) -> Response<std::io::Cursor<Vec<u8>>> {
    match path {
        OPENAI_PATH => chat_completion_response(body, state, remote, path),
        YNC_PATH => neo_json_response(body, state, remote, path),
        _ => unreachable!("request path is validated before dispatch"),
    }
}

pub(super) fn non_empty_text(text: &str) -> Result<&str, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("text must not be empty".to_string());
    }
    Ok(text)
}

pub(super) fn contains_japanese_text(text: &str) -> bool {
    text.chars().any(|ch| {
        matches!(
            ch as u32,
            0x3040..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff
        )
    })
}

pub(super) fn json_response<T>(status: StatusCode, body: &T) -> Response<std::io::Cursor<Vec<u8>>>
where
    T: Serialize,
{
    let body = serde_json::to_string(body).expect("local translation response should serialize");
    Response::from_string(body)
        .with_status_code(status)
        .with_header(
            Header::from_bytes("Content-Type", "application/json; charset=utf-8")
                .expect("static content-type header is valid"),
        )
}
