use super::super::{
    listener::LocalTranslationServerState,
    request::{contains_japanese_text, json_response, non_empty_text},
};
use crate::config::TranslationLanguage;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Instant;
use tiny_http::{Response, StatusCode};

#[derive(Debug, Deserialize)]
struct NeoJsonTranslationRequest {
    text: String,
    target_language: String,
    source_language: Option<String>,
}

#[derive(Debug, Serialize)]
struct NeoJsonTranslationResponse {
    #[serde(rename = "translatedText")]
    translated_text: String,
}

#[derive(Debug, Serialize)]
struct NeoJsonErrorResponse {
    error: String,
}

#[derive(Debug)]
pub(super) struct NeoJsonTranslationError {
    status: StatusCode,
    message: String,
}

impl NeoJsonTranslationError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode(400),
            message: message.into(),
        }
    }

    fn translation(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode(500),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for NeoJsonTranslationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

pub(in crate::translation::http_server) fn neo_json_response(
    body: &str,
    state: &LocalTranslationServerState,
    remote: &str,
    path: &str,
) -> Response<std::io::Cursor<Vec<u8>>> {
    let started = Instant::now();
    log::info!(
        "Local translation server request received remote={} path={} body_bytes={} {}",
        remote,
        path,
        body.len(),
        neo_json_request_log(body)
    );
    match handle_neo_json_body(body, state) {
        Ok(translated) => {
            log::info!(
                "Local translation server request success remote={} path={} elapsed_ms={} operation=neo_json status=success text_chars={} error=-",
                remote,
                path,
                started.elapsed().as_millis(),
                translated.chars().count()
            );
            json_response(
                StatusCode(200),
                &NeoJsonTranslationResponse {
                    translated_text: translated,
                },
            )
        }
        Err(err) => {
            log::warn!(
                "Local translation server request failure remote={} path={} elapsed_ms={} status={} error={}",
                remote,
                path,
                started.elapsed().as_millis(),
                err.status.0,
                err,
            );
            json_response(err.status, &NeoJsonErrorResponse { error: err.message })
        }
    }
}

pub(super) fn handle_neo_json_body(
    body: &str,
    state: &LocalTranslationServerState,
) -> Result<String, NeoJsonTranslationError> {
    let request = serde_json::from_str::<NeoJsonTranslationRequest>(body).map_err(|err| {
        NeoJsonTranslationError::bad_request(format!("invalid translation request: {err}"))
    })?;
    let source_text =
        non_empty_text(&request.text).map_err(NeoJsonTranslationError::bad_request)?;
    let target_lang =
        TranslationLanguage::from_code(&request.target_language).ok_or_else(|| {
            NeoJsonTranslationError::bad_request(format!(
                "unsupported target_language: {}",
                request.target_language
            ))
        })?;
    // NEO's source_language is unreliable (English text arrives tagged fr/de),
    // so trust it only when it maps to a supported language different from the
    // target; otherwise infer from the text itself.
    let source_lang = request
        .source_language
        .as_deref()
        .and_then(TranslationLanguage::from_code)
        .filter(|source_lang| *source_lang != target_lang)
        .unwrap_or_else(|| infer_source_lang_from_text(source_text));
    if source_lang == target_lang {
        return Ok(source_text.to_string());
    }
    state
        .translator
        .translate(state.local_model, source_lang, target_lang, source_text)
        .map_err(|err| NeoJsonTranslationError::translation(err.to_string()))
}

fn infer_source_lang_from_text(text: &str) -> TranslationLanguage {
    if contains_japanese_text(text) {
        TranslationLanguage::Ja
    } else {
        TranslationLanguage::En
    }
}

fn neo_json_request_log(body: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return "format=neo_json parse=invalid_json".to_string();
    };
    let target = value
        .get("target_language")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let source = value
        .get("source_language")
        .and_then(Value::as_str)
        .unwrap_or("-");
    let text_chars = value
        .get("text")
        .and_then(Value::as_str)
        .map(|text| text.chars().count());
    format!(
        "format=neo_json target={} source={} text_chars={}",
        target,
        source,
        text_chars.map_or_else(|| "-".to_string(), |count| count.to_string())
    )
}
