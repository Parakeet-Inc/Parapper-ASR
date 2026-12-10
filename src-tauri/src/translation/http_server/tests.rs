use super::{
    TranslationHttpListener,
    listener::{LocalServerTranslator, LocalTranslationServerState},
    request::{accepts_local_translation_request, accepts_openai_request, accepts_ync_request},
};
use crate::config::{LocalTranslationModel, TranslationLanguage};
use anyhow::{Result, anyhow};
use std::{
    net::TcpListener,
    sync::{Arc, Mutex},
};
use tiny_http::Method;

pub(super) struct FakeTranslator {
    calls: Mutex<Vec<String>>,
}

impl FakeTranslator {
    pub(super) fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn calls(&self) -> Vec<String> {
        self.calls.lock().expect("calls lock poisoned").clone()
    }
}

impl LocalServerTranslator for FakeTranslator {
    fn translate(
        &self,
        local_model: LocalTranslationModel,
        source_lang: TranslationLanguage,
        target_lang: TranslationLanguage,
        source_text: &str,
    ) -> Result<String> {
        self.calls
            .lock()
            .expect("calls lock poisoned")
            .push(format!(
                "{local_model:?}:{}:{}:{source_text}",
                source_lang.as_code(),
                target_lang.as_code()
            ));
        Ok(format!("{}:{source_text}", target_lang.as_code()))
    }
}

fn listener_state() -> LocalTranslationServerState {
    LocalTranslationServerState {
        local_model: LocalTranslationModel::Lfm2Q4,
        translator: Arc::new(FakeTranslator::new()),
    }
}

#[test]
fn explicit_listener_stop_allows_rebinding_the_same_port() {
    let listener = TranslationHttpListener::start_with_state(0, listener_state())
        .expect("first listener should bind");
    let port = listener.local_addr().port();
    listener
        .stop()
        .expect("first listener should stop and join");

    let rebound = TranslationHttpListener::start_with_state(port, listener_state())
        .expect("stopped listener port should be reusable");
    assert_eq!(rebound.local_addr().port(), port);
    rebound.stop().expect("rebound listener should stop");
}

#[test]
fn occupied_listener_port_returns_bind_error_without_fallback() {
    let occupied = TcpListener::bind(("127.0.0.1", 0)).expect("test port should bind");
    let port = occupied.local_addr().expect("test address").port();

    let error = TranslationHttpListener::start_with_state(port, listener_state())
        .expect_err("listener must not fall back to another port");

    assert!(error.to_string().contains(&port.to_string()));
}

pub(super) struct FailingTranslator;

impl LocalServerTranslator for FailingTranslator {
    fn translate(
        &self,
        _local_model: LocalTranslationModel,
        _source_lang: TranslationLanguage,
        _target_lang: TranslationLanguage,
        _source_text: &str,
    ) -> Result<String> {
        Err(anyhow!("model execution failed"))
    }
}

pub(super) fn test_state(translator: Arc<FakeTranslator>) -> LocalTranslationServerState {
    LocalTranslationServerState {
        local_model: LocalTranslationModel::Lfm2Q4,
        translator,
    }
}

#[test]
fn local_server_accepts_openai_chat_completion_endpoints_only() {
    assert!(accepts_local_translation_request(
        &Method::Post,
        "/v1/chat/completions"
    ));
    assert!(accepts_local_translation_request(&Method::Post, "/"));
    assert!(!accepts_local_translation_request(
        &Method::Post,
        "/api/input"
    ));
    assert!(!accepts_local_translation_request(
        &Method::Get,
        "/v1/chat/completions"
    ));
}

#[test]
fn ync_adapter_accepts_only_plugin_root_post() {
    assert!(accepts_ync_request(&Method::Post, "/"));
    assert!(!accepts_ync_request(&Method::Post, "/api/input"));
    assert!(!accepts_ync_request(&Method::Post, "/v1/chat/completions"));
    assert!(!accepts_ync_request(&Method::Get, "/"));
}

#[test]
fn openai_adapter_accepts_only_chat_completions_post() {
    assert!(accepts_openai_request(
        &Method::Post,
        "/v1/chat/completions"
    ));
    assert!(!accepts_openai_request(&Method::Post, "/"));
    assert!(!accepts_openai_request(&Method::Post, "/api/input"));
    assert!(!accepts_openai_request(
        &Method::Get,
        "/v1/chat/completions"
    ));
}
