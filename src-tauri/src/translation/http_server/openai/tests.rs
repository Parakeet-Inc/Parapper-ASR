use super::codec::{OpenAiChatCompletionResponse, handle_openai_chat_completion_body};
use crate::translation::http_server::listener::LocalTranslationServerState;
use crate::translation::http_server::tests::{FakeTranslator, test_state};
use std::sync::Arc;

fn response_value(body: &str, state: &LocalTranslationServerState) -> OpenAiChatCompletionResponse {
    handle_openai_chat_completion_body(body, state).expect("request should succeed")
}

fn failure_message(body: &str, state: &LocalTranslationServerState) -> String {
    handle_openai_chat_completion_body(body, state).expect_err("request should fail")
}

#[test]
fn local_server_openai_chat_completion_translates_last_user_message() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let response = response_value(
        r#"{"model":"LFM2-350M-ENJP-MT-ONNX","messages":[{"role":"system","content":"Translate into English."},{"role":"user","content":"こんにちは"}]}"#,
        &state,
    );

    assert_eq!(response.object, "chat.completion");
    assert_eq!(response.model, "LFM2-350M-ENJP-MT-ONNX");
    assert_eq!(response.choices[0].message.role, "assistant");
    assert_eq!(response.choices[0].message.content, "en:こんにちは");
    assert_eq!(
        translator.calls(),
        vec!["Lfm2Q4:ja:en:こんにちは".to_string()]
    );
}

#[test]
fn local_server_openai_chat_completion_strips_prompt_wrapper() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let response = response_value(
        r#"{"messages":[{"role":"user","content":"Translate into English.\n\n```こんにちは```"}]}"#,
        &state,
    );

    assert_eq!(response.choices[0].message.content, "en:こんにちは");
    assert_eq!(
        translator.calls(),
        vec!["Lfm2Q4:ja:en:こんにちは".to_string()]
    );
}

#[test]
fn local_server_openai_source_text_language_name_does_not_override_inferred_target() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let response = response_value(
        r#"{"messages":[{"role":"user","content":"私は日本語を勉強しています。"}]}"#,
        &state,
    );

    assert_eq!(
        response.choices[0].message.content,
        "en:私は日本語を勉強しています。"
    );
    assert_eq!(
        translator.calls(),
        vec!["Lfm2Q4:ja:en:私は日本語を勉強しています。".to_string()]
    );
}

#[test]
fn local_server_openai_directional_instruction_uses_language_after_to_as_target() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let response = response_value(
        r#"{"messages":[{"role":"system","content":"Translate English to Japanese."},{"role":"user","content":"Good morning."}]}"#,
        &state,
    );

    assert_eq!(response.choices[0].message.content, "ja:Good morning.");
    assert_eq!(
        translator.calls(),
        vec!["Lfm2Q4:en:ja:Good morning.".to_string()]
    );
}

#[test]
fn local_server_openai_chat_completion_empty_text_fails_without_translating() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let error = failure_message(
        r#"{"model":"LFM2-350M-ENJP-MT-ONNX","messages":[{"role":"user","content":"   "} ]}"#,
        &state,
    );

    assert!(error.clone().contains("empty"));
    assert!(translator.calls().is_empty());
}
