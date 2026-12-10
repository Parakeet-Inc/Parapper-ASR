use super::AppState;
use crate::{
    config::{
        DeveloperConnectionMode, InputSourceKind, ParapperConfig, StreamingRecognitionOutputMode,
    },
    recognition::{
        NetworkOutputMode, RecognitionShutdownResult, RecognitionStartError, RecognitionStatus,
        RecognitionStreamEvent, RunningInputSource, RunningRecognitionInput,
        StreamingRecognitionServer, StreamingRecognitionServerConfig, TurnOutputSink,
    },
    synthesis::prewarm_local_tts_engines,
};
use anyhow::{Context, Result};
use std::sync::mpsc::Sender;
#[cfg(not(any(target_os = "android", target_os = "ios")))]
use tauri::Manager;
use tauri::{AppHandle, Emitter};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RecognitionSessionOwner {
    Desktop,
    WebSocket { session_id: String },
}

struct RunningRecognitionSession<T> {
    owner: RecognitionSessionOwner,
    input: T,
}

pub(super) struct RecognitionSessionSlot<T> {
    active: Option<RunningRecognitionSession<T>>,
}

impl<T> Default for RecognitionSessionSlot<T> {
    fn default() -> Self {
        Self { active: None }
    }
}

impl<T> RecognitionSessionSlot<T> {
    pub(super) fn insert(
        &mut self,
        owner: RecognitionSessionOwner,
        input: T,
    ) -> Result<(), RecognitionSessionOwner> {
        if let Some(active) = &self.active {
            return Err(active.owner.clone());
        }
        self.active = Some(RunningRecognitionSession { owner, input });
        Ok(())
    }

    pub(super) fn owner(&self) -> Option<&RecognitionSessionOwner> {
        self.active.as_ref().map(|active| &active.owner)
    }

    pub(super) fn take(&mut self, owner: &RecognitionSessionOwner) -> Option<T> {
        if self.owner() != Some(owner) {
            return None;
        }
        self.active.take().map(|active| active.input)
    }
}

impl AppState {
    pub async fn get_recognition_status(&self) -> RecognitionStatus {
        *self.recognition_status.lock().await
    }

    pub async fn set_recognition_status(&self, status: RecognitionStatus) -> RecognitionStatus {
        *self.recognition_status.lock().await = status;
        status
    }

    pub async fn start_audio_input(
        &self,
        handle: AppHandle,
    ) -> Result<RecognitionStatus, RecognitionStartError> {
        let config = self.get_config().await;
        config
            .validate()
            .context("recognition input config is invalid")
            .map_err(RecognitionStartError::AudioInput)?;
        if config.input.source_kind == InputSourceKind::WebSocket {
            return self.start_streaming_recognition(handle, &config).await;
        }

        #[cfg(not(any(target_os = "android", target_os = "ios")))]
        let receiver = handle.state::<crate::lan_captions::ReceiverSlot>();
        #[cfg(not(any(target_os = "android", target_os = "ios")))]
        let _control = receiver.recognition_control.lock().await;

        // Keep the listener slot locked through desktop session acquisition so a
        // concurrent WebSocket start cannot pass its reciprocal ownership check.
        let streaming_server = self.streaming_recognition_server.lock().await;
        if streaming_server.is_some() {
            return Err(RecognitionStartError::Busy);
        }
        let mut recognition_session = self.recognition_session.lock().await;
        if let Some(owner) = recognition_session.owner() {
            if *owner == RecognitionSessionOwner::Desktop {
                return Ok(self
                    .set_recognition_status(RecognitionStatus::Listening)
                    .await);
            }
            return Err(RecognitionStartError::Busy);
        }

        prewarm_local_tts_engines(&handle, &config);
        let running_recognition_input = match RunningRecognitionInput::start(
            handle.clone(),
            &config,
            self.runtime_config.clone(),
        ) {
            Ok(input) => input,
            Err(err) => {
                self.set_recognition_status(RecognitionStatus::Error).await;
                return Err(err);
            }
        };
        recognition_session
            .insert(RecognitionSessionOwner::Desktop, running_recognition_input)
            .map_err(|_| RecognitionStartError::Busy)?;
        drop(recognition_session);
        drop(streaming_server);

        let status = self
            .set_recognition_status(RecognitionStatus::Listening)
            .await;
        #[cfg(not(any(target_os = "android", target_os = "ios")))]
        receiver.resume_reception();
        Ok(status)
    }

    pub async fn stop_audio_input(&self, handle: &AppHandle) -> RecognitionStatus {
        #[cfg(not(any(target_os = "android", target_os = "ios")))]
        let receiver = handle.state::<crate::lan_captions::ReceiverSlot>();
        #[cfg(not(any(target_os = "android", target_os = "ios")))]
        let _control = receiver.recognition_control.lock().await;
        #[cfg(not(any(target_os = "android", target_os = "ios")))]
        receiver.pause_reception();

        if matches!(
            self.get_recognition_status().await,
            RecognitionStatus::WaitingForClient | RecognitionStatus::Listening
        ) {
            let draining = self
                .set_recognition_status(RecognitionStatus::Draining)
                .await;
            if let Err(error) = handle.emit("parapper://status", draining) {
                log::warn!("Could not publish draining status: {error}");
            }
        }

        let streaming_server = self.streaming_recognition_server.lock().await.take();
        if let Some(server) = streaming_server {
            self.set_recognition_status(RecognitionStatus::Draining)
                .await;
            if let Err(err) = tauri::async_runtime::spawn_blocking(move || server.stop()).await {
                log::warn!("Streaming recognition server stop task failed: {err}");
            }
            return self
                .set_recognition_status(RecognitionStatus::Stopped)
                .await;
        }

        let (running_recognition_input, another_owner_is_active) = {
            let mut recognition_session = self.recognition_session.lock().await;
            let another_owner_is_active = recognition_session
                .owner()
                .is_some_and(|owner| *owner != RecognitionSessionOwner::Desktop);
            (
                recognition_session.take(&RecognitionSessionOwner::Desktop),
                another_owner_is_active,
            )
        };

        if another_owner_is_active {
            return self.get_recognition_status().await;
        }

        if let Some(running_recognition_input) = running_recognition_input {
            match tauri::async_runtime::spawn_blocking(move || running_recognition_input.stop())
                .await
            {
                Ok(RecognitionShutdownResult::TimedOut) => {
                    return self.set_recognition_status(RecognitionStatus::Error).await;
                }
                Ok(RecognitionShutdownResult::Completed | RecognitionShutdownResult::Cancelled) => {
                }
                Err(err) => {
                    log::warn!("Recognition input stop task failed: {err}");
                    return self.set_recognition_status(RecognitionStatus::Error).await;
                }
            }
        }

        self.set_recognition_status(RecognitionStatus::Stopped)
            .await
    }

    pub(crate) async fn start_network_input(
        &self,
        handle: AppHandle,
        session_id: String,
        source: RunningInputSource,
        output_sink: Box<dyn TurnOutputSink>,
        activity_sender: Sender<RecognitionStreamEvent>,
    ) -> Result<(), RecognitionStartError> {
        let owner = RecognitionSessionOwner::WebSocket { session_id };
        let mut recognition_session = self.recognition_session.lock().await;
        if recognition_session.owner().is_some() {
            return Err(RecognitionStartError::Busy);
        }

        let config = self.get_config().await;
        config
            .validate()
            .context("recognition input config is invalid")
            .map_err(RecognitionStartError::AudioInput)?;
        let running = RunningRecognitionInput::start_with_source_and_sink(
            handle,
            &config,
            self.runtime_config.clone(),
            source,
            output_sink,
            Some(activity_sender),
        )?;
        recognition_session
            .insert(owner, running)
            .map_err(|_| RecognitionStartError::Busy)?;
        drop(recognition_session);
        self.set_recognition_status(RecognitionStatus::Listening)
            .await;
        Ok(())
    }

    pub(crate) async fn stop_network_input(
        &self,
        session_id: &str,
        cancel: bool,
    ) -> (RecognitionStatus, RecognitionShutdownResult) {
        let owner = RecognitionSessionOwner::WebSocket {
            session_id: session_id.to_string(),
        };
        let running = self.recognition_session.lock().await.take(&owner);
        if let Some(running) = running {
            let stop = tauri::async_runtime::spawn_blocking(move || {
                if cancel {
                    running.cancel()
                } else {
                    running.stop()
                }
            });
            let shutdown_result = match stop.await {
                Ok(result) => result,
                Err(err) => {
                    log::warn!("Network recognition stop task failed: {err}");
                    RecognitionShutdownResult::Cancelled
                }
            };
            let next = if self.streaming_recognition_server.lock().await.is_some() {
                RecognitionStatus::WaitingForClient
            } else {
                RecognitionStatus::Stopped
            };
            return (self.set_recognition_status(next).await, shutdown_result);
        }
        (
            self.get_recognition_status().await,
            RecognitionShutdownResult::Cancelled,
        )
    }

    async fn start_streaming_recognition(
        &self,
        handle: AppHandle,
        config: &ParapperConfig,
    ) -> Result<RecognitionStatus, RecognitionStartError> {
        if !ParapperConfig::external_http_supported()
            || !config.streaming_recognition.enabled
            || config.streaming_recognition.mode != DeveloperConnectionMode::WebSocket
        {
            return Err(RecognitionStartError::AudioInput(anyhow::anyhow!(
                "WebSocket input is selected but external recognition input is disabled"
            )));
        }
        let mut server_slot = self.streaming_recognition_server.lock().await;
        if server_slot.is_some() {
            return Ok(self.get_recognition_status().await);
        }
        if self.recognition_session.lock().await.owner().is_some() {
            return Err(RecognitionStartError::Busy);
        }
        let bind_addr = config
            .streaming_recognition
            .validated_bind_addr()
            .map_err(RecognitionStartError::AudioInput)?;
        let output_mode = match config.streaming_recognition.output_mode {
            StreamingRecognitionOutputMode::WebSocketOnly => NetworkOutputMode::WebSocketOnly,
            StreamingRecognitionOutputMode::WebSocketAndDesktop => {
                NetworkOutputMode::WebSocketAndDesktop
            }
        };
        let server = StreamingRecognitionServer::start(
            handle,
            StreamingRecognitionServerConfig {
                bind_addr,
                api_key: config.streaming_recognition.api_key.clone(),
                output_mode,
            },
        )
        .map_err(RecognitionStartError::AudioInput)?;
        log::info!("Streaming recognition listening on {}", server.local_addr());
        *server_slot = Some(server);
        Ok(self
            .set_recognition_status(RecognitionStatus::WaitingForClient)
            .await)
    }
}
