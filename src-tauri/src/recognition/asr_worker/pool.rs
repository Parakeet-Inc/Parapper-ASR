use super::{
    runner::ASR_WORKER_JOIN_TIMEOUT,
    worker::{AsrWorkerCommand, run_engine_asr_request_worker_with_pool_startup},
};
use crate::config::ParapperConfig;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::Sender,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tauri::AppHandle;

/// A single model registry/runtime shared by all explicit capture lanes.
/// Handles only own their request and result channels; dropping a handle does
/// not stop the pool or reset another source's stream.
pub(crate) struct AsrRuntimePool {
    command_sender: Option<Sender<AsrWorkerCommand>>,
    stop_requested: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

#[derive(Clone)]
pub(crate) struct AsrRuntimePoolHandle {
    pub(super) command_sender: Sender<AsrWorkerCommand>,
    pub(super) normalize_state: Arc<Mutex<Option<bool>>>,
}

impl AsrRuntimePool {
    /// Loads the union of models once, then exposes a cheap source-lane handle.
    /// The returned pool is ready before this method returns, which lets the
    /// capture startup transaction keep `capture.play()` as its final step.
    pub(crate) fn start(
        handle: AppHandle,
        config: &ParapperConfig,
    ) -> Result<(Self, AsrRuntimePoolHandle), Vec<String>> {
        let (request_sender, request_receiver) = std::sync::mpsc::channel();
        let (result_sender, _result_receiver) = std::sync::mpsc::channel();
        let (startup_sender, startup_receiver) = std::sync::mpsc::channel();
        let stop_requested = Arc::new(AtomicBool::new(false));
        let worker_stop = stop_requested.clone();
        let worker_config = config.clone();
        let join_handle = thread::Builder::new()
            .name("parapper-asr-runtime-pool".to_owned())
            .spawn(move || {
                run_engine_asr_request_worker_with_pool_startup(
                    &handle,
                    &worker_config,
                    &request_receiver,
                    &result_sender,
                    &worker_stop,
                    None,
                    Some(startup_sender),
                );
            })
            .map_err(|error| vec![format!("Failed to spawn ASR runtime pool: {error}")])?;
        let startup = startup_receiver.recv().unwrap_or_else(|_| {
            Err(vec![
                "ASR runtime pool stopped during model preload".to_owned(),
            ])
        });
        if let Err(errors) = startup {
            stop_requested.store(true, Ordering::Release);
            drop(request_sender);
            let _ = join_handle.join();
            return Err(errors);
        }
        let normalize_state = Arc::new(Mutex::new(Some(config.asr.normalize_input_audio)));
        let pool = Self {
            command_sender: Some(request_sender.clone()),
            stop_requested,
            join_handle: Some(join_handle),
        };
        Ok((
            pool,
            AsrRuntimePoolHandle {
                command_sender: request_sender,
                normalize_state,
            },
        ))
    }

    pub(crate) fn shutdown(&mut self) {
        self.stop_requested.store(true, Ordering::Release);
        self.command_sender.take();
        if let Some(join_handle) = self.join_handle.take() {
            let started_at = Instant::now();
            while !join_handle.is_finished() && started_at.elapsed() < ASR_WORKER_JOIN_TIMEOUT {
                thread::sleep(Duration::from_millis(1));
            }
            if join_handle.is_finished() {
                let _ = join_handle.join();
            } else {
                log::warn!("Timed out waiting for ASR runtime pool shutdown; detaching worker");
            }
        }
    }
}

impl Drop for AsrRuntimePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}
