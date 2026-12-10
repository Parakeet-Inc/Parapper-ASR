use super::request::handle_http_request;
use crate::translation::provider::translate_local_text;
use crate::{
    config::{LocalTranslationModel, TranslationLanguage},
    model::local_translation_model_is_installed,
};
use anyhow::{Context, Result, anyhow};
use std::{
    net::{SocketAddr, TcpListener},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tauri::AppHandle;
use tiny_http::Server;

pub(super) trait LocalServerTranslator: Send + Sync {
    fn translate(
        &self,
        local_model: LocalTranslationModel,
        source_lang: TranslationLanguage,
        target_lang: TranslationLanguage,
        source_text: &str,
    ) -> Result<String>;
}

struct AppLocalServerTranslator {
    handle: AppHandle,
}

impl LocalServerTranslator for AppLocalServerTranslator {
    fn translate(
        &self,
        local_model: LocalTranslationModel,
        source_lang: TranslationLanguage,
        target_lang: TranslationLanguage,
        source_text: &str,
    ) -> Result<String> {
        translate_local_text(
            &self.handle,
            local_model,
            source_lang,
            target_lang,
            source_text,
        )
    }
}

#[derive(Clone)]
pub(super) struct LocalTranslationServerState {
    pub(super) local_model: LocalTranslationModel,
    pub(super) translator: Arc<dyn LocalServerTranslator>,
}

#[derive(Debug)]
pub(crate) struct TranslationHttpListener {
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl TranslationHttpListener {
    pub(crate) fn start(
        handle: AppHandle,
        port: u16,
        local_model: LocalTranslationModel,
    ) -> Result<Self> {
        if port == 0 {
            anyhow::bail!("translation HTTP listener port must be between 1 and 65535");
        }
        if !local_model.is_available() {
            anyhow::bail!("local translation model is not available: {local_model:?}");
        }
        if !local_translation_model_is_installed(&handle, local_model)? {
            anyhow::bail!("local translation model is not installed: {local_model:?}");
        }
        Self::start_with_state(
            port,
            LocalTranslationServerState {
                local_model,
                translator: Arc::new(AppLocalServerTranslator { handle }),
            },
        )
    }

    pub(super) fn start_with_state(port: u16, state: LocalTranslationServerState) -> Result<Self> {
        let server = Server::http(("127.0.0.1", port))
            .map_err(|err| anyhow!("{err}"))
            .with_context(|| format!("Failed to bind local translation server port {port}"))?;
        let local_addr = server
            .server_addr()
            .to_ip()
            .context("translation HTTP listener did not bind an IP address")?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = Arc::clone(&shutdown);
        let worker = thread::Builder::new()
            .name("parapper-local-translation-server".to_string())
            .spawn(move || run_server(&server, &state, &worker_shutdown))
            .context("Failed to spawn local translation server thread")?;
        log::info!("Local translation server listening on {local_addr}");
        Ok(Self {
            local_addr,
            shutdown,
            worker: Some(worker),
        })
    }

    pub(crate) fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub(crate) fn stop(mut self) -> Result<()> {
        self.stop_inner()
    }

    fn stop_inner(&mut self) -> Result<()> {
        self.shutdown.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| anyhow!("translation HTTP listener thread panicked"))?;
            wait_for_listener_release(self.local_addr)?;
        }
        Ok(())
    }
}

fn wait_for_listener_release(local_addr: SocketAddr) -> Result<()> {
    const RELEASE_TIMEOUT: Duration = Duration::from_secs(2);
    const POLL_INTERVAL: Duration = Duration::from_millis(10);

    // tiny_http drops its listener on a separate accept thread. Joining our
    // request worker therefore does not guarantee that Windows has released
    // the port yet.
    let deadline = Instant::now() + RELEASE_TIMEOUT;
    loop {
        match TcpListener::bind(local_addr) {
            Ok(probe) => {
                drop(probe);
                return Ok(());
            }
            Err(_) if Instant::now() < deadline => thread::sleep(POLL_INTERVAL),
            Err(error) => {
                return Err(anyhow!(error)).with_context(|| {
                    format!("Timed out waiting for translation HTTP listener {local_addr} to stop")
                });
            }
        }
    }
}

impl Drop for TranslationHttpListener {
    fn drop(&mut self) {
        if let Err(err) = self.stop_inner() {
            log::warn!("Failed to stop translation HTTP listener: {err:#}");
        }
    }
}

fn run_server(server: &Server, state: &LocalTranslationServerState, shutdown: &AtomicBool) {
    while !shutdown.load(Ordering::Acquire) {
        match server.recv_timeout(Duration::from_millis(50)) {
            Ok(Some(request)) => handle_http_request(request, state),
            Ok(None) => {}
            Err(err) => {
                log::warn!("Translation HTTP listener receive failed: {err}");
                break;
            }
        }
    }
}
