use super::{
    AsrRuntimePoolHandle, AsrWorkerStartupSender,
    worker::{AsrWorkerCommand, run_engine_asr_request_worker},
};
use crate::config::ParapperConfig;
use parapper_stt_engine::{
    SourceSessionKey,
    transcription::task::{AsrRequest, AsrResult},
};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tauri::AppHandle;

pub(super) const ASR_WORKER_JOIN_TIMEOUT: Duration = Duration::from_secs(5);

#[cfg(test)]
pub(crate) struct NoopAsrRequestRunner;

#[cfg(test)]
impl parapper_stt_engine::ports::AsrRequestRunner for NoopAsrRequestRunner {
    fn submit(&mut self, _request: AsrRequest) -> bool {
        true
    }

    fn try_recv_result(&mut self) -> Option<AsrResult> {
        None
    }
}

pub(crate) struct EngineAsrRequestRunner {
    pub(super) request_sender: Option<Sender<AsrWorkerCommand>>,
    pub(super) result_receiver: Receiver<AsrResult>,
    pub(super) stop_requested: Arc<AtomicBool>,
    pub(super) join_handle: Option<JoinHandle<()>>,
    pub(super) routed_result: bool,
    pub(super) result_sender: Option<Sender<AsrResult>>,
    pub(super) normalize_state: Option<Arc<Mutex<Option<bool>>>>,
}

impl EngineAsrRequestRunner {
    pub(crate) fn new(
        handle: AppHandle,
        config: &ParapperConfig,
        startup_sender: Option<AsrWorkerStartupSender>,
    ) -> Self {
        let (request_sender, request_receiver) = std::sync::mpsc::channel();
        let (result_sender, result_receiver) = std::sync::mpsc::channel();
        let stop_requested = Arc::new(AtomicBool::new(false));
        let worker_config = config.clone();
        let worker_stop = stop_requested.clone();
        let startup_sender_for_spawn_error = startup_sender.clone();
        let join_handle = match thread::Builder::new()
            .name("parapper-next-asr-runner".to_string())
            .spawn(move || {
                run_engine_asr_request_worker(
                    &handle,
                    &worker_config,
                    &request_receiver,
                    &result_sender,
                    &worker_stop,
                    startup_sender,
                );
            }) {
            Ok(join_handle) => Some(join_handle),
            Err(err) => {
                let reason = format!("Failed to spawn ASR request worker: {err}");
                log::warn!("{reason}");
                if let Some(sender) = startup_sender_for_spawn_error {
                    let _ = sender.send(Err(vec![reason]));
                }
                None
            }
        };

        Self {
            request_sender: Some(request_sender),
            result_receiver,
            stop_requested,
            join_handle,
            routed_result: false,
            result_sender: None,
            normalize_state: None,
        }
    }

    pub(crate) fn from_pool(pool: &AsrRuntimePoolHandle) -> Self {
        let (result_sender, result_receiver) = std::sync::mpsc::channel();
        Self {
            request_sender: Some(pool.command_sender.clone()),
            result_receiver,
            stop_requested: Arc::new(AtomicBool::new(false)),
            join_handle: None,
            routed_result: true,
            result_sender: Some(result_sender),
            normalize_state: Some(pool.normalize_state.clone()),
        }
    }
}

impl parapper_stt_engine::ports::AsrRequestRunner for EngineAsrRequestRunner {
    fn set_normalize_input_audio(&mut self, enabled: bool) {
        let Some(sender) = self.request_sender.as_ref() else {
            log::warn!(
                "Failed to update ASR input normalization because the request sender is closed"
            );
            return;
        };
        if let Some(state) = &self.normalize_state {
            let mut state = state.lock().expect("ASR normalize state lock");
            if *state == Some(enabled) {
                return;
            }
            *state = Some(enabled);
        }
        if let Err(err) = sender.send(AsrWorkerCommand::SetNormalizeInputAudio(enabled)) {
            log::warn!("Failed to update ASR input normalization: {err}");
        }
    }

    fn reset_streaming_sessions(&mut self) {
        let Some(sender) = self.request_sender.as_ref() else {
            log::warn!(
                "Failed to reset ASR streaming sessions because the request sender is closed"
            );
            return;
        };
        if let Err(err) = sender.send(AsrWorkerCommand::ResetStreamingSessions) {
            log::warn!(
                "Failed to submit ASR streaming session reset to next runtime runner: {err}"
            );
        }
    }

    fn reset_streaming_sessions_for_source(&mut self, source: &SourceSessionKey) {
        let Some(sender) = self.request_sender.as_ref() else {
            log::warn!(
                "Failed to reset source-scoped ASR streaming sessions because the request sender is closed"
            );
            return;
        };
        if let Err(err) = sender.send(AsrWorkerCommand::ResetStreamingSessionsForSource(
            source.clone(),
        )) {
            log::warn!("Failed to submit source-scoped ASR streaming reset: {err}");
        }
    }

    fn submit(&mut self, request: AsrRequest) -> bool {
        let Some(sender) = self.request_sender.as_ref() else {
            log::warn!("Failed to submit ASR request because the request sender is closed");
            return false;
        };
        let command = if self.routed_result {
            AsrWorkerCommand::RequestFor(
                Box::new(request),
                self.result_sender
                    .as_ref()
                    .expect("pooled runner result sender")
                    .clone(),
            )
        } else {
            AsrWorkerCommand::Request(Box::new(request))
        };
        if let Err(err) = sender.send(command) {
            log::warn!("Failed to submit ASR request to next runtime runner: {err}");
            return false;
        }
        true
    }

    fn try_recv_result(&mut self) -> Option<AsrResult> {
        self.result_receiver.try_recv().ok()
    }

    fn shutdown(&mut self) {
        self.stop_requested.store(true, Ordering::Release);
        self.request_sender.take();
        if let Some(join_handle) = self.join_handle.take() {
            let started_at = Instant::now();
            while !join_handle.is_finished() && started_at.elapsed() < ASR_WORKER_JOIN_TIMEOUT {
                thread::sleep(Duration::from_millis(1));
            }
            if join_handle.is_finished() {
                if let Err(err) = join_handle.join() {
                    log::warn!("RecognitionSession ASR runner thread panicked: {err:?}");
                }
            } else {
                log::warn!(
                    "Timed out waiting for recognition ASR runner shutdown; detaching worker"
                );
            }
        }
    }
}

impl Drop for EngineAsrRequestRunner {
    fn drop(&mut self) {
        parapper_stt_engine::ports::AsrRequestRunner::shutdown(self);
    }
}
