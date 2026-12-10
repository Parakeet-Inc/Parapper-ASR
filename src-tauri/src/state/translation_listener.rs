use super::AppState;
use crate::config::ParapperConfig;
use crate::translation::TranslationHttpListener;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use tauri::AppHandle;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TranslationHttpListenerState {
    Stopped,
    Starting,
    Running,
    Stopping,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TranslationHttpListenerStatus {
    pub state: TranslationHttpListenerState,
    pub port: Option<u16>,
    pub error: Option<String>,
}

impl Default for TranslationHttpListenerStatus {
    fn default() -> Self {
        Self {
            state: TranslationHttpListenerState::Stopped,
            port: None,
            error: None,
        }
    }
}

impl AppState {
    pub fn translation_http_listener_status(&self) -> TranslationHttpListenerStatus {
        self.translation_http_listener_status
            .lock()
            .expect("translation HTTP listener status lock poisoned")
            .clone()
    }

    pub fn start_translation_http_listener(
        &self,
        handle: AppHandle,
        port: u16,
        local_model: crate::config::LocalTranslationModel,
    ) -> Result<TranslationHttpListenerStatus> {
        anyhow::ensure!(
            ParapperConfig::external_http_supported(),
            "The translation HTTP listener is unavailable on Android"
        );
        let mut listener = self
            .translation_http_listener
            .lock()
            .expect("translation HTTP listener lock poisoned");
        if listener.is_some() {
            anyhow::bail!("translation HTTP listener is already running");
        }
        self.set_translation_http_listener_status(TranslationHttpListenerStatus {
            state: TranslationHttpListenerState::Starting,
            port: Some(port),
            error: None,
        });
        match TranslationHttpListener::start(handle, port, local_model) {
            Ok(started) => {
                let bound_port = started.local_addr().port();
                *listener = Some(started);
                Ok(
                    self.set_translation_http_listener_status(TranslationHttpListenerStatus {
                        state: TranslationHttpListenerState::Running,
                        port: Some(bound_port),
                        error: None,
                    }),
                )
            }
            Err(err) => {
                self.set_translation_http_listener_status(TranslationHttpListenerStatus {
                    state: TranslationHttpListenerState::Error,
                    port: Some(port),
                    error: Some(err.to_string()),
                });
                Err(err)
            }
        }
    }

    pub async fn stop_translation_http_listener(&self) -> Result<TranslationHttpListenerStatus> {
        let listener = self
            .translation_http_listener
            .lock()
            .expect("translation HTTP listener lock poisoned")
            .take();
        let Some(listener) = listener else {
            return Ok(
                self.set_translation_http_listener_status(TranslationHttpListenerStatus::default())
            );
        };
        let port = listener.local_addr().port();
        self.set_translation_http_listener_status(TranslationHttpListenerStatus {
            state: TranslationHttpListenerState::Stopping,
            port: Some(port),
            error: None,
        });
        match tauri::async_runtime::spawn_blocking(move || listener.stop()).await {
            Ok(Ok(())) => {
                Ok(self
                    .set_translation_http_listener_status(TranslationHttpListenerStatus::default()))
            }
            Ok(Err(err)) => {
                self.set_translation_http_listener_status(TranslationHttpListenerStatus {
                    state: TranslationHttpListenerState::Error,
                    port: Some(port),
                    error: Some(err.to_string()),
                });
                Err(err)
            }
            Err(err) => {
                let error = anyhow::anyhow!("translation HTTP listener stop task failed: {err}");
                self.set_translation_http_listener_status(TranslationHttpListenerStatus {
                    state: TranslationHttpListenerState::Error,
                    port: Some(port),
                    error: Some(error.to_string()),
                });
                Err(error)
            }
        }
    }

    fn set_translation_http_listener_status(
        &self,
        status: TranslationHttpListenerStatus,
    ) -> TranslationHttpListenerStatus {
        *self
            .translation_http_listener_status
            .lock()
            .expect("translation HTTP listener status lock poisoned") = status.clone();
        status
    }
}
