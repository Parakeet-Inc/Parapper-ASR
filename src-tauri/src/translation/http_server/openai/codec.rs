use super::super::{
    listener::LocalTranslationServerState,
    request::{contains_japanese_text, json_response, non_empty_text},
};
use crate::config::TranslationLanguage;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Response, StatusCode};

#[derive(Debug, Deserialize)]
struct OpenAiChatCompletionRequest {
    model: Option<String>,
    messages: Vec<OpenAiMessage>,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    role: String,
    content: Value,
}

#[derive(Debug, Serialize)]
pub(super) struct OpenAiChatCompletionResponse {
    id: &'static str,
    pub(super) object: &'static str,
    created: u64,
    pub(super) model: String,
    pub(super) choices: Vec<OpenAiChoice>,
    usage: OpenAiUsage,
}

#[derive(Debug, Serialize)]
pub(super) struct OpenAiChoice {
    index: u32,
    pub(super) message: OpenAiResponseMessage,
    finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
pub(super) struct OpenAiResponseMessage {
    pub(super) role: &'static str,
    pub(super) content: String,
}

#[derive(Debug, Serialize)]
#[allow(
    clippy::struct_field_names,
    reason = "field names are fixed by the OpenAI-compatible JSON contract"
)]
struct OpenAiUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Debug, Serialize)]
struct OpenAiErrorResponse {
    error: OpenAiError,
}

#[derive(Debug, Serialize)]
pub(super) struct OpenAiError {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

// Observed YukaCone NEO custom-JSON translation request (POST /):
// {"text":"...","target_language":"ja","source_language":"en"}
// NEO renders the `translatedText` field of the response.

pub(in crate::translation::http_server) fn chat_completion_response(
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
        openai_request_log(body)
    );
    match handle_openai_chat_completion_body(body, state) {
        Ok(body) => {
            log::info!(
                "Local translation server request success remote={} path={} elapsed_ms={} {}",
                remote,
                path,
                started.elapsed().as_millis(),
                openai_response_log(&body)
            );
            json_response(StatusCode(200), &body)
        }
        Err(err) => {
            log::warn!(
                "Local translation server request failure remote={} path={} elapsed_ms={} error={}",
                remote,
                path,
                started.elapsed().as_millis(),
                err
            );
            openai_error_response(StatusCode(400), err)
        }
    }
}

pub(super) fn handle_openai_chat_completion_body(
    body: &str,
    state: &LocalTranslationServerState,
) -> Result<OpenAiChatCompletionResponse, String> {
    let request = serde_json::from_str::<OpenAiChatCompletionRequest>(body)
        .map_err(|err| format!("invalid OpenAI chat completions request: {err}"))?;
    let source_text = openai_source_text(&request)
        .and_then(|text| non_empty_text(&text).ok().map(str::to_string))
        .ok_or_else(|| "user message text must not be empty".to_string())?;
    let target_lang = infer_target_lang_from_messages(&request.messages).unwrap_or_else(|| {
        if contains_japanese_text(&source_text) {
            TranslationLanguage::En
        } else {
            TranslationLanguage::Ja
        }
    });
    let translated = state
        .translator
        .translate(
            state.local_model,
            target_lang.other(),
            target_lang,
            &source_text,
        )
        .map_err(|err| err.to_string())?;
    Ok(OpenAiChatCompletionResponse {
        id: "chatcmpl-parapper-local-translation",
        object: "chat.completion",
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_secs()),
        model: request
            .model
            .unwrap_or_else(|| "parapper-local-translation".to_string()),
        choices: vec![OpenAiChoice {
            index: 0,
            message: OpenAiResponseMessage {
                role: "assistant",
                content: translated,
            },
            finish_reason: "stop",
        }],
        usage: OpenAiUsage {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
        },
    })
}

fn openai_source_text(request: &OpenAiChatCompletionRequest) -> Option<String> {
    request
        .messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .or_else(|| request.messages.last())
        .map(|message| message_content_text(&message.content))
        .map(|text| strip_translation_prompt_text(&text).to_string())
}

fn infer_target_lang_from_messages(messages: &[OpenAiMessage]) -> Option<TranslationLanguage> {
    messages
        .iter()
        .rev()
        .filter(|message| matches!(message.role.as_str(), "system" | "developer"))
        .map(|message| message_content_text(&message.content))
        .find_map(|text| infer_target_lang_from_instruction(&text))
        .or_else(|| {
            messages
                .iter()
                .rev()
                .find(|message| message.role == "user")
                .map(|message| message_content_text(&message.content))
                .and_then(|text| translation_prompt_instruction(&text).map(str::to_string))
                .and_then(|instruction| infer_target_lang_from_instruction(&instruction))
        })
}

fn infer_target_lang_from_instruction(text: &str) -> Option<TranslationLanguage> {
    let lower = text.to_ascii_lowercase();
    if ["into english", "to english", "target language: english"]
        .iter()
        .any(|pattern| lower.contains(pattern))
        || ["英語に翻訳", "英語へ翻訳", "英訳"]
            .iter()
            .any(|pattern| text.contains(pattern))
    {
        return Some(TranslationLanguage::En);
    }
    if ["into japanese", "to japanese", "target language: japanese"]
        .iter()
        .any(|pattern| lower.contains(pattern))
        || ["日本語に翻訳", "日本語へ翻訳", "和訳"]
            .iter()
            .any(|pattern| text.contains(pattern))
    {
        return Some(TranslationLanguage::Ja);
    }

    let language = lower.trim().trim_matches(['.', ':']);
    match language {
        "english" | "en" => Some(TranslationLanguage::En),
        "japanese" | "ja" => Some(TranslationLanguage::Ja),
        _ => None,
    }
}

fn translation_prompt_instruction(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    for separator in ["\n\n", "```"] {
        if let Some((instruction, candidate)) = trimmed.rsplit_once(separator)
            && !instruction.trim().is_empty()
            && !strip_code_fence(candidate.trim()).is_empty()
        {
            return Some(instruction.trim());
        }
    }
    None
}

fn message_content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn strip_translation_prompt_text(text: &str) -> &str {
    let trimmed = text.trim();
    for separator in ["\n\n", "```"] {
        if let Some((_, candidate)) = trimmed.rsplit_once(separator) {
            let candidate = strip_code_fence(candidate.trim());
            if !candidate.is_empty() {
                return candidate;
            }
        }
    }
    strip_code_fence(trimmed)
}

fn strip_code_fence(text: &str) -> &str {
    text.strip_prefix("```")
        .and_then(|text| text.strip_suffix("```"))
        .map_or(text, str::trim)
}

fn openai_request_log(body: &str) -> String {
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return "format=openai_chat_completion operation=chat.completions parse=invalid_json"
            .to_string();
    };
    let model = value.get("model").and_then(Value::as_str).unwrap_or("-");
    let stream = value
        .get("stream")
        .and_then(Value::as_bool)
        .map_or_else(|| "-".to_string(), |stream| stream.to_string());
    let text_chars = value
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| messages.last())
        .and_then(|message| message.get("content"))
        .map(message_content_text)
        .map(|text| text.chars().count());
    format!(
        "format=openai_chat_completion operation=chat.completions model={} stream={} text_chars={}",
        model,
        stream,
        text_chars.map_or_else(|| "-".to_string(), |count| count.to_string())
    )
}

fn openai_response_log(response: &OpenAiChatCompletionResponse) -> String {
    let text_chars = response
        .choices
        .first()
        .map_or(0, |choice| choice.message.content.chars().count());
    format!(
        "operation=openai_chat_completion status=success id={} text_chars={} error=-",
        response.id, text_chars
    )
}

pub(in crate::translation::http_server) fn openai_error_response(
    status: StatusCode,
    message: String,
) -> Response<std::io::Cursor<Vec<u8>>> {
    json_response(
        status,
        &OpenAiErrorResponse {
            error: OpenAiError {
                message,
                kind: "invalid_request_error",
            },
        },
    )
}
