use super::codec::handle_neo_json_body;
use crate::config::LocalTranslationModel;
use crate::translation::http_server::{
    listener::LocalTranslationServerState,
    request::{YNC_PATH, handle_http_request},
    tests::{FailingTranslator, FakeTranslator, test_state},
};
use serde_json::Value;
use std::{sync::Arc, thread, time::Duration};
use tiny_http::Server;

fn neo_translated_text(body: &str, state: &LocalTranslationServerState) -> String {
    handle_neo_json_body(body, state).expect("NEO JSON request should succeed")
}

fn post_json(path: &str, body: &str, state: LocalTranslationServerState) -> (u16, Value) {
    let server = Server::http(("127.0.0.1", 0)).expect("test server should bind");
    let address = server
        .server_addr()
        .to_ip()
        .expect("test server should use an IP address");
    let server_thread = thread::spawn(move || {
        let request = server.recv().expect("test server should receive request");
        handle_http_request(request, &state);
    });
    let response = reqwest::blocking::Client::builder()
        .no_proxy()
        .build()
        .expect("test client should build")
        .post(format!("http://{address}{path}"))
        .header("Content-Type", "application/json; charset=utf-8")
        .body(body.to_string())
        .send()
        .expect("test request should complete");
    let status = response.status().as_u16();
    let response_body = response.json().expect("response should be JSON");
    server_thread.join().expect("test server should stop");
    (status, response_body)
}

#[test]
fn local_server_root_path_does_not_fallback_to_openai_format() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let (status, response) = post_json(
        "/",
        r#"{"model":"m","messages":[{"role":"user","content":"Hello."}]}"#,
        state,
    );

    assert_eq!(status, 400);
    assert!(response.get("translatedText").is_none());
    assert!(translator.calls().is_empty());
}

#[test]
fn local_server_neo_json_translates_with_observed_request_shape() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let translated = neo_translated_text(
        r#"{"text":"こんにちは","target_language":"en","source_language":"ja"}"#,
        &state,
    );

    assert_eq!(translated, "en:こんにちは");
    assert_eq!(
        translator.calls(),
        vec!["Lfm2Q4:ja:en:こんにちは".to_string()]
    );
}

#[test]
fn local_server_neo_json_ignores_misdetected_source_language() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    // Observed: NEO tags English text as fr/de. The text itself decides.
    let translated = neo_translated_text(
        r#"{"text":"Why don't you join us?","target_language":"ja","source_language":"fr"}"#,
        &state,
    );

    assert_eq!(translated, "ja:Why don't you join us?");
    assert_eq!(
        translator.calls(),
        vec!["Lfm2Q4:en:ja:Why don't you join us?".to_string()]
    );
}

#[test]
fn local_server_neo_json_unsupported_target_language_returns_http_error() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let (status, response) = post_json(
        "/",
        r#"{"text":"Okay.","target_language":"fr","source_language":"en"}"#,
        state,
    );

    assert_eq!(status, 400);
    assert!(response.get("translatedText").is_none());
    assert!(translator.calls().is_empty());
}

#[test]
fn local_server_neo_json_missing_target_language_returns_http_error() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let (status, response) = post_json("/", r#"{"text":"Okay.","source_language":"en"}"#, state);

    assert_eq!(status, 400);
    assert!(response.get("translatedText").is_none());
    assert!(translator.calls().is_empty());
}

#[test]
fn local_server_neo_json_translation_failure_returns_server_error() {
    let state = LocalTranslationServerState {
        local_model: LocalTranslationModel::Lfm2Q4,
        translator: Arc::new(FailingTranslator),
    };

    let (status, response) = post_json(
        "/",
        r#"{"text":"Hello.","target_language":"ja","source_language":"en"}"#,
        state,
    );

    assert_eq!(status, 500);
    assert!(response.get("translatedText").is_none());
}

#[test]
fn local_server_neo_json_same_source_and_target_passes_text_through() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let translated = neo_translated_text(
        r#"{"text":"Why don't you join us?","target_language":"en","source_language":"fr"}"#,
        &state,
    );

    assert_eq!(translated, "Why don't you join us?");
    assert!(translator.calls().is_empty());
}

#[test]
fn local_server_neo_json_empty_text_fails_without_translating() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let error = handle_neo_json_body(
        r#"{"text":"   ","target_language":"ja","source_language":"en"}"#,
        &state,
    )
    .expect_err("empty text should fail");

    assert!(error.to_string().contains("empty"));
    assert!(translator.calls().is_empty());
}

#[test]
fn local_server_neo_json_http_contract_uses_observed_request_and_response_fields() {
    let translator = Arc::new(FakeTranslator::new());
    let state = test_state(Arc::clone(&translator));

    let (status, response) = post_json(
        "/",
        r#"{"text":"Hello.","target_language":"ja","source_language":"en"}"#,
        state,
    );

    assert_eq!(status, 200);
    assert_eq!(response, serde_json::json!({"translatedText":"ja:Hello."}));
    assert_eq!(translator.calls(), vec!["Lfm2Q4:en:ja:Hello.".to_string()]);
}
