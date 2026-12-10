use crate::backend::{
    BackendStartError, InputSendError, RecognitionBackend, RecognitionBackendConfig,
    RecognitionStreamEvent, StartedRecognitionSession,
};
use anyhow::Result;
use parapper_stt_engine::{AsrLanguage, RecognitionShutdownResult, RecognizedTextOutput};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

/// Deterministic recognition double used by unit tests and by the
/// `smoke-server` feature's standalone diagnostics process
/// (`cargo run -p parapper-diagnostics --features smoke-server --bin streaming_recognition_smoke_server`,
/// driven by the Python `parapper_client` end-to-end test). No ASR model is
/// loaded: the first audio chunk in a session produces `speech.started` plus
/// one fixed `turn.partial`, and a graceful stop produces one fixed
/// `turn.final`; cancel produces neither.
pub(crate) struct FakeBackend {
    active: Arc<AtomicBool>,
    pub(super) starts: AtomicUsize,
    last_backend_config: std::sync::Mutex<RecognitionBackendConfig>,
    drain_input: bool,
    stop_delay: Duration,
    stop_result: RecognitionShutdownResult,
}

impl FakeBackend {
    pub(crate) fn new(drain_input: bool) -> Arc<Self> {
        Arc::new(Self {
            active: Arc::new(AtomicBool::new(false)),
            starts: AtomicUsize::new(0),
            last_backend_config: std::sync::Mutex::new(RecognitionBackendConfig::default()),
            drain_input,
            stop_delay: Duration::ZERO,
            stop_result: RecognitionShutdownResult::Completed,
        })
    }

    #[cfg(test)]
    pub(super) fn with_stop(
        drain_input: bool,
        stop_delay: Duration,
        stop_result: RecognitionShutdownResult,
    ) -> Arc<Self> {
        Arc::new(Self {
            active: Arc::new(AtomicBool::new(false)),
            starts: AtomicUsize::new(0),
            last_backend_config: std::sync::Mutex::new(RecognitionBackendConfig::default()),
            drain_input,
            stop_delay,
            stop_result,
        })
    }

    #[cfg(test)]
    pub(super) fn last_backend_config(&self) -> RecognitionBackendConfig {
        *self.last_backend_config.lock().unwrap()
    }
}

impl RecognitionBackend for FakeBackend {
    fn start(
        &self,
        _session_id: &str,
        audio: &crate::protocol::AudioFormat,
        config: RecognitionBackendConfig,
    ) -> Result<StartedRecognitionSession, BackendStartError> {
        if self.active.swap(true, Ordering::AcqRel) {
            return Err(BackendStartError::Busy);
        }
        *self.last_backend_config.lock().unwrap() = config;
        self.starts.fetch_add(1, Ordering::AcqRel);
        let (input, input_receiver) = fake_audio_input(audio.sample_rate as usize * 2);
        let (event_sender, event_receiver) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let worker_cancel = cancel.clone();
        let active = self.active.clone();
        let drain_input = self.drain_input;
        let join = thread::spawn(move || {
            let mut voiced = false;
            while !worker_stop.load(Ordering::Acquire) {
                if !drain_input {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                }
                match input_receiver.recv_timeout(Duration::from_millis(2)) {
                    Ok(_chunk) if !voiced => {
                        voiced = true;
                        let _ = event_sender.send(RecognitionStreamEvent::SpeechStarted);
                        let _ = event_sender.send(RecognitionStreamEvent::Output(Box::new(
                            recognized_output(false),
                        )));
                    }
                    Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            if !worker_cancel.load(Ordering::Acquire) {
                let _ = event_sender.send(RecognitionStreamEvent::Output(Box::new(
                    recognized_output(true),
                )));
            }
            active.store(false, Ordering::Release);
        });
        Ok(StartedRecognitionSession::new(
            Box::new(input),
            Box::new(FakeActiveSession {
                stop,
                cancel,
                join: std::sync::Mutex::new(Some(join)),
                stop_delay: self.stop_delay,
                stop_result: self.stop_result,
            }),
            event_receiver,
        ))
    }
}

struct FakeAudioInput {
    sender: mpsc::Sender<FakeAudioChunk>,
    queued_samples: Arc<AtomicUsize>,
    max_queued_samples: usize,
}

struct FakeAudioChunk {
    _samples: Vec<f32>,
    queued_samples: Arc<AtomicUsize>,
    sample_count: usize,
}

impl Drop for FakeAudioChunk {
    fn drop(&mut self) {
        self.queued_samples
            .fetch_sub(self.sample_count, Ordering::AcqRel);
    }
}

fn fake_audio_input(max_queued_samples: usize) -> (FakeAudioInput, Receiver<FakeAudioChunk>) {
    let (sender, receiver) = mpsc::channel();
    let queued_samples = Arc::new(AtomicUsize::new(0));
    (
        FakeAudioInput {
            sender,
            queued_samples,
            max_queued_samples,
        },
        receiver,
    )
}

impl crate::backend::AudioInput for FakeAudioInput {
    fn try_send(&self, samples: Vec<f32>) -> Result<(), InputSendError> {
        let sample_count = samples.len();
        if self
            .queued_samples
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |queued| {
                queued
                    .checked_add(sample_count)
                    .filter(|next| *next <= self.max_queued_samples)
            })
            .is_err()
        {
            return Err(InputSendError::Overrun);
        }
        let chunk = FakeAudioChunk {
            _samples: samples,
            queued_samples: self.queued_samples.clone(),
            sample_count,
        };
        self.sender
            .send(chunk)
            .map_err(|_| InputSendError::Disconnected)
    }
}

struct FakeActiveSession {
    stop: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    join: std::sync::Mutex<Option<JoinHandle<()>>>,
    stop_delay: Duration,
    stop_result: RecognitionShutdownResult,
}

impl FakeActiveSession {
    fn finish(&self, cancel: bool) {
        self.cancel.store(cancel, Ordering::Release);
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.lock().unwrap().take() {
            let _ = join.join();
        }
    }
}

impl crate::backend::ActiveRecognitionSession for FakeActiveSession {
    fn stop(&mut self) -> RecognitionShutdownResult {
        thread::sleep(self.stop_delay);
        self.finish(false);
        self.stop_result
    }

    fn cancel(&mut self) {
        thread::sleep(self.stop_delay);
        self.finish(true);
    }
}

pub(super) fn recognized_output(is_final: bool) -> RecognizedTextOutput {
    use parapper_stt_engine::{AsrModel, RecognitionSourceMeta, RecognizedTextMeta};

    RecognizedTextOutput::new(
        vec![0.0; 20_480],
        "こんにちは。".to_string(),
        parapper_stt_engine::AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
        AsrLanguage::Japanese,
        None,
        RecognizedTextMeta::replace_turn_output(
            "turn-3".to_string(),
            RecognitionSourceMeta {
                identity: parapper_stt_engine::SourceIdentitySnapshot::legacy_single_source(),
                turn_session_id: 7,
                turn_id: 3,
                turn_revision: 2,
                output_sequence: 1,
                segment_id: 8,
                previous_segment_id: Some(7),
            },
            is_final,
        ),
        96,
    )
}
