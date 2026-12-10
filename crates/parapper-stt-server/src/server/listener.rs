use super::connection::handle_connection;
#[cfg(feature = "smoke-server")]
use super::fake_backend::FakeBackend;
use crate::backend::{RecognitionBackend, RecognitionBackendConfig};
use anyhow::{Context, Result};
use std::{
    net::{SocketAddr, TcpListener},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(10);
#[derive(Debug, Clone)]
pub struct StreamingRecognitionServerConfig {
    pub bind_addr: SocketAddr,
    pub api_key: Option<String>,
    /// Fixed host settings forwarded to every backend session.
    pub backend_config: RecognitionBackendConfig,
}

pub struct StreamingRecognitionServer {
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl StreamingRecognitionServer {
    /// Binds and starts the streaming recognition server with a host backend.
    ///
    /// # Errors
    ///
    /// Returns an error when the listener cannot bind/configure or its worker thread cannot start.
    pub fn start_with_backend(
        config: StreamingRecognitionServerConfig,
        backend: Arc<dyn RecognitionBackend>,
    ) -> Result<Self> {
        let listener = TcpListener::bind(config.bind_addr)
            .with_context(|| format!("failed to bind {}", config.bind_addr))?;
        listener
            .set_nonblocking(true)
            .context("failed to configure nonblocking recognition listener")?;
        let local_addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = shutdown.clone();
        let join_handle = thread::Builder::new()
            .name("parapper-streaming-recognition-server".to_string())
            .spawn(move || run_accept_loop(listener, config, backend, worker_shutdown))
            .context("failed to spawn streaming recognition listener")?;
        Ok(Self {
            local_addr,
            shutdown,
            join_handle: Some(join_handle),
        })
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(join_handle) = self.join_handle.take()
            && let Err(error) = join_handle.join()
        {
            log::warn!("Streaming recognition server thread panicked: {error:?}");
        }
    }
}

impl Drop for StreamingRecognitionServer {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "the listener thread intentionally owns all accept-loop resources"
)]
fn run_accept_loop(
    listener: TcpListener,
    config: StreamingRecognitionServerConfig,
    backend: Arc<dyn RecognitionBackend>,
    shutdown: Arc<AtomicBool>,
) {
    let mut connections = Vec::new();
    while !shutdown.load(Ordering::Acquire) {
        reap_finished_connections(&mut connections);
        match listener.accept() {
            Ok((stream, _)) => {
                let connection_config = config.clone();
                let connection_backend = backend.clone();
                let connection_shutdown = shutdown.clone();
                match thread::Builder::new()
                    .name("parapper-streaming-recognition-connection".to_string())
                    .spawn(move || {
                        handle_connection(
                            stream,
                            &connection_config,
                            connection_backend.as_ref(),
                            &connection_shutdown,
                        );
                    }) {
                    Ok(handle) => connections.push(handle),
                    Err(error) => log::warn!("Failed to spawn recognition connection: {error}"),
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(error) => {
                log::warn!("Streaming recognition accept failed: {error}");
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
        }
    }
    for connection in connections {
        join_connection(connection);
    }
}

fn reap_finished_connections(connections: &mut Vec<JoinHandle<()>>) {
    let mut index = 0;
    while index < connections.len() {
        if connections[index].is_finished() {
            join_connection(connections.swap_remove(index));
        } else {
            index += 1;
        }
    }
}

fn join_connection(connection: JoinHandle<()>) {
    if let Err(error) = connection.join() {
        log::warn!("Streaming recognition connection thread panicked: {error:?}");
    }
}

/// Starts a `/ws/recognition` listener backed by [`FakeBackend`]. Only
/// compiled with the `smoke-server` feature (off by default); never part of
/// the shipped application. See [`crate::smoke_server`].
#[cfg(feature = "smoke-server")]
impl StreamingRecognitionServer {
    /// Starts a smoke-test server backed by [`FakeBackend`].
    ///
    /// # Errors
    ///
    /// Returns an error when the listener cannot bind or its worker thread cannot start.
    pub fn start_smoke(bind_addr: SocketAddr, api_key: Option<String>) -> Result<Self> {
        Self::start_with_backend(
            StreamingRecognitionServerConfig {
                bind_addr,
                api_key,
                backend_config: RecognitionBackendConfig::default(),
            },
            FakeBackend::new(true),
        )
    }
}
