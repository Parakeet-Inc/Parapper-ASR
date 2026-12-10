use super::{
    RecognitionStreamEvent, RuntimeConfigState,
    scheduler::RecognitionSourceSchedulerLoop,
    source_loop::RecognitionOuterLoop,
    startup::{
        RecognitionStartup, RecognitionWorkerStartup, build_explicit_worker_specs,
        build_profile_worker_specs, build_recognition_startup, prepare_profile_captures,
        start_profile_asr_pools,
    },
};
use crate::{
    audio::RunningAudioInput,
    config::ParapperConfig,
    recognition::{
        AsrRuntimePool, AsrWorkerStartupReport, AsrWorkerStartupSender, DeliveryTurnOutputSink,
        RecognitionShutdownResult, TurnOutputSink,
        input_source::{
            InputDisconnectPolicy, InputSourceConfig, InputSourceLifetime, RunningInputSource,
        },
    },
};
use anyhow::{Context, Result, anyhow};
use parapper_stt_engine::{SourceId, SourceIdentitySnapshot};
use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
        mpsc::{Receiver, Sender},
    },
    thread::{self, JoinHandle},
};
use tauri::AppHandle;

pub struct RunningRecognitionInput {
    pub(super) stop_control: Arc<RecognitionStopControl>,
    pub(super) source_lifetime: Option<InputSourceLifetime>,
    /// One prepared CPAL capture per distinct physical endpoint. Explicit
    /// profile mode keeps all captures alive until its shared scheduler drains.
    pub(super) captures: Vec<RunningAudioInput>,
    pub(super) worker_joins: Vec<Box<dyn RecognitionWorkerJoinHandle>>,
    /// Pools are grouped by an exactly matching ASR execution configuration;
    /// profiles with different decoder/hotword settings must never share one.
    pub(super) asr_pools: Vec<AsrRuntimePool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum RecognitionStopMode {
    Running = 0,
    Graceful = 1,
    Cancel = 2,
}

#[derive(Default)]
pub(super) struct RecognitionStopControl {
    mode: AtomicU8,
}

impl RecognitionStopControl {
    pub(super) fn request(&self, mode: RecognitionStopMode) {
        self.mode.fetch_max(mode as u8, Ordering::AcqRel);
    }

    pub(super) fn mode(&self) -> RecognitionStopMode {
        match self.mode.load(Ordering::Acquire) {
            0 => RecognitionStopMode::Running,
            1 => RecognitionStopMode::Graceful,
            _ => RecognitionStopMode::Cancel,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RecognitionInputMode {
    Legacy,
    Explicit,
    Profile,
}

pub(super) fn recognition_input_mode(config: &ParapperConfig) -> RecognitionInputMode {
    if !config.stt_profiles.is_empty() {
        RecognitionInputMode::Profile
    } else if config.input.capture_endpoint.is_some() {
        RecognitionInputMode::Explicit
    } else {
        RecognitionInputMode::Legacy
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum WorkerStartupCollectionError {
    ChannelClosed {
        source_ids: Vec<SourceId>,
    },
    UnexpectedSource {
        source_id: SourceId,
    },
    Asr {
        source_id: SourceId,
        errors: Vec<String>,
    },
}

impl std::fmt::Display for WorkerStartupCollectionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ChannelClosed { source_ids } => write!(
                formatter,
                "recognition sources [{}] closed before reporting ASR startup readiness",
                source_ids
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::UnexpectedSource { source_id } => {
                write!(
                    formatter,
                    "unexpected or duplicate ASR startup report from source {source_id}"
                )
            }
            Self::Asr { source_id, errors } => write!(
                formatter,
                "recognition source {source_id} failed to preload required ASR models: {}",
                errors.join("; ")
            ),
        }
    }
}

impl std::error::Error for WorkerStartupCollectionError {}

pub(super) fn collect_worker_startup_results(
    expected_source_ids: &[SourceId],
    receiver: &Receiver<AsrWorkerStartupReport>,
) -> std::result::Result<(), WorkerStartupCollectionError> {
    let mut pending = expected_source_ids.iter().cloned().collect::<HashSet<_>>();
    while !pending.is_empty() {
        match receiver.recv() {
            Ok(report) if !pending.remove(&report.source_id) => {
                return Err(WorkerStartupCollectionError::UnexpectedSource {
                    source_id: report.source_id,
                });
            }
            Ok(AsrWorkerStartupReport {
                source_id: _,
                result: Ok(()),
            }) => {}
            Ok(AsrWorkerStartupReport {
                source_id,
                result: Err(errors),
            }) => {
                return Err(WorkerStartupCollectionError::Asr { source_id, errors });
            }
            Err(_) => {
                return Err(WorkerStartupCollectionError::ChannelClosed {
                    source_ids: expected_source_ids
                        .iter()
                        .filter(|source_id| pending.contains(*source_id))
                        .cloned()
                        .collect(),
                });
            }
        }
    }
    Ok(())
}

pub(super) trait RecognitionWorkerJoinHandle: Send {
    fn source_id(&self) -> &SourceId;
    fn join(self: Box<Self>) -> RecognitionShutdownResult;
}

struct ThreadRecognitionWorkerJoinHandle {
    source_id: SourceId,
    join_handle: JoinHandle<RecognitionShutdownResult>,
}

impl RecognitionWorkerJoinHandle for ThreadRecognitionWorkerJoinHandle {
    fn source_id(&self) -> &SourceId {
        &self.source_id
    }

    fn join(self: Box<Self>) -> RecognitionShutdownResult {
        match self.join_handle.join() {
            Ok(result) => result,
            Err(error) => {
                log::warn!(
                    "Recognition input worker for source {} panicked: {error:?}",
                    self.source_id
                );
                RecognitionShutdownResult::Cancelled
            }
        }
    }
}

pub(super) fn join_all_workers(
    workers: Vec<Box<dyn RecognitionWorkerJoinHandle>>,
) -> RecognitionShutdownResult {
    if workers.is_empty() {
        return RecognitionShutdownResult::Cancelled;
    }

    let mut aggregate = RecognitionShutdownResult::Completed;
    for worker in workers {
        let source_id = worker.source_id().clone();
        let result = worker.join();
        log::debug!("Recognition input worker for source {source_id} stopped: {result:?}");
        aggregate = aggregate_shutdown_result(aggregate, result);
    }
    aggregate
}

pub(super) fn aggregate_shutdown_result(
    current: RecognitionShutdownResult,
    next: RecognitionShutdownResult,
) -> RecognitionShutdownResult {
    use RecognitionShutdownResult::{Cancelled, Completed, TimedOut};
    match (current, next) {
        (TimedOut, _) | (_, TimedOut) => TimedOut,
        (Cancelled, _) | (_, Cancelled) => Cancelled,
        (Completed, Completed) => Completed,
    }
}

#[derive(Debug)]
pub enum RecognitionStartError {
    AudioInput(anyhow::Error),
    Asr(anyhow::Error),
    Busy,
}

impl std::fmt::Display for RecognitionStartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AudioInput(err) | Self::Asr(err) => std::fmt::Display::fmt(err, f),
            Self::Busy => write!(f, "another recognition session is active"),
        }
    }
}

impl std::error::Error for RecognitionStartError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AudioInput(err) | Self::Asr(err) => err.source(),
            Self::Busy => None,
        }
    }
}

impl RunningRecognitionInput {
    pub fn start(
        handle: AppHandle,
        config: &ParapperConfig,
        runtime_config: Arc<RuntimeConfigState>,
    ) -> Result<Self, RecognitionStartError> {
        config
            .validate()
            .context("recognition input config is invalid")
            .map_err(RecognitionStartError::AudioInput)?;
        match recognition_input_mode(config) {
            RecognitionInputMode::Profile => {
                if !config.has_local_audio_recognition() {
                    #[cfg(not(any(target_os = "android", target_os = "ios")))]
                    if config.stt_profiles.iter().any(|profile| {
                        profile.enabled
                            && profile.input.kind == crate::config::SttProfileInputKind::LanCaption
                    }) {
                        // ReceiverSlot owns the LAN streams. Nothing needs to
                        // be opened or drained on the local audio side.
                        return Ok(Self {
                            stop_control: Arc::new(RecognitionStopControl::default()),
                            source_lifetime: None,
                            captures: Vec::new(),
                            worker_joins: Vec::new(),
                            asr_pools: Vec::new(),
                        });
                    }
                    return Err(RecognitionStartError::AudioInput(anyhow!(
                        "No enabled STT profile captures local audio"
                    )));
                }
                return Self::start_profiles(&handle, config, &runtime_config);
            }
            RecognitionInputMode::Explicit => {
                return Self::start_explicit(&handle, config, &runtime_config);
            }
            RecognitionInputMode::Legacy => {}
        }

        let source = InputSourceConfig::from_config(config)
            .start(config)
            .map_err(RecognitionStartError::AudioInput)?;
        let output_sink = Box::new(DeliveryTurnOutputSink::new(handle.clone(), config));
        Self::start_with_source_and_sink(handle, config, runtime_config, source, output_sink, None)
    }

    pub(crate) fn start_with_source_and_sink(
        handle: AppHandle,
        config: &ParapperConfig,
        runtime_config: Arc<RuntimeConfigState>,
        source: RunningInputSource,
        output_sink: Box<dyn TurnOutputSink>,
        activity_sender: Option<Sender<RecognitionStreamEvent>>,
    ) -> Result<Self, RecognitionStartError> {
        config
            .validate()
            .context("recognition input config is invalid")
            .map_err(RecognitionStartError::AudioInput)?;
        let source = source.into_parts();
        let source_lifetime = source.lifetime;
        let receiver = source.receiver;
        let source_sample_rate = source.source_sample_rate;
        let disconnect_policy = source.disconnect_policy;
        let startup =
            build_recognition_startup(&handle, config, source_sample_rate, activity_sender, None)
                .map_err(RecognitionStartError::AudioInput)?;
        let stop_control = Arc::new(RecognitionStopControl::default());
        let source_identity = SourceIdentitySnapshot::legacy_single_source();
        let source_id = source_identity.source_id.clone();
        let (startup_report_sender, startup_report_receiver) =
            std::sync::mpsc::channel::<AsrWorkerStartupReport>();
        let asr_startup_sender =
            AsrWorkerStartupSender::new(source_id.clone(), startup_report_sender);
        let RecognitionStartup {
            audio_processor,
            vad_stage,
        } = startup;
        let worker_startup = RecognitionWorkerStartup {
            config: config.clone(),
            source_identity,
            receiver,
            audio_processor,
            vad_stage,
            asr_startup_sender,
            output_sink,
            queue_overrun: None,
            asr_pool: None,
            profile_mode: false,
        };
        let worker_join = spawn_recognition_worker(
            handle,
            config.clone(),
            runtime_config,
            worker_startup,
            stop_control.clone(),
            disconnect_policy,
        )
        .with_context(|| format!("failed to spawn recognition source {source_id}"))
        .map_err(RecognitionStartError::AudioInput)?;

        let mut running = Self {
            stop_control,
            source_lifetime: Some(source_lifetime),
            captures: Vec::new(),
            worker_joins: vec![worker_join],
            asr_pools: Vec::new(),
        };
        let readiness = collect_worker_startup_results(&[source_id], &startup_report_receiver);
        if let Err(error) = readiness {
            let _ = running.stop_inner(RecognitionStopMode::Cancel);
            return Err(RecognitionStartError::Asr(anyhow!(error)));
        }
        Ok(running)
    }

    fn start_explicit(
        handle: &AppHandle,
        config: &ParapperConfig,
        runtime_config: &Arc<RuntimeConfigState>,
    ) -> Result<Self, RecognitionStartError> {
        let prepared = RunningAudioInput::prepare_explicit(config)
            .map_err(RecognitionStartError::AudioInput)?;
        let mut capture = prepared.input;
        let stop_control = Arc::new(RecognitionStopControl::default());
        let (asr_pool, asr_pool_handle) = match AsrRuntimePool::start(handle.clone(), config) {
            Ok(pool) => pool,
            Err(errors) => {
                capture.cancel();
                return Err(RecognitionStartError::Asr(anyhow!(errors.join("; "))));
            }
        };
        let (startup_report_sender, startup_report_receiver) =
            std::sync::mpsc::channel::<AsrWorkerStartupReport>();
        let (worker_specs, expected_source_ids) = build_explicit_worker_specs(
            handle,
            config,
            prepared.lanes,
            &asr_pool_handle,
            &startup_report_sender,
        )
        .inspect_err(|_| {
            capture.cancel();
        })?;
        drop(startup_report_sender);

        let mut running = Self {
            stop_control,
            source_lifetime: None,
            captures: vec![capture],
            worker_joins: Vec::with_capacity(1),
            asr_pools: vec![asr_pool],
        };
        match spawn_recognition_scheduler(
            handle.clone(),
            config.clone(),
            runtime_config.clone(),
            worker_specs,
            running.stop_control.clone(),
        ) {
            Ok(worker_join) => running.worker_joins.push(worker_join),
            Err(error) => {
                let _ = running.stop_inner(RecognitionStopMode::Cancel);
                return Err(RecognitionStartError::AudioInput(anyhow!(
                    "failed to spawn explicit recognition scheduler: {error}"
                )));
            }
        }

        if let Err(error) =
            collect_worker_startup_results(&expected_source_ids, &startup_report_receiver)
        {
            let _ = running.stop_inner(RecognitionStopMode::Cancel);
            return Err(RecognitionStartError::Asr(anyhow!(error)));
        }

        if let Err(error) = running.play_all_captures() {
            let source_ids = config
                .input
                .recognition_sources
                .iter()
                .map(|source| source.source_id.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let _ = running.stop_inner(RecognitionStopMode::Cancel);
            return Err(RecognitionStartError::AudioInput(anyhow!(
                "failed to play explicit capture for recognition sources [{source_ids}]: {error}"
            )));
        }

        Ok(running)
    }

    fn start_profiles(
        handle: &AppHandle,
        config: &ParapperConfig,
        runtime_config: &Arc<RuntimeConfigState>,
    ) -> Result<Self, RecognitionStartError> {
        let stop_control = Arc::new(RecognitionStopControl::default());
        let (mut captures, lanes) = prepare_profile_captures(config)?;

        let (mut asr_pools, pool_handles) =
            start_profile_asr_pools(handle, config).inspect_err(|_| {
                for capture in &mut captures {
                    capture.cancel();
                }
            })?;
        let (startup_report_sender, startup_report_receiver) =
            std::sync::mpsc::channel::<AsrWorkerStartupReport>();
        let (worker_specs, expected_source_ids) = build_profile_worker_specs(
            handle,
            config,
            lanes,
            &pool_handles,
            &startup_report_sender,
        )
        .inspect_err(|_| {
            for capture in &mut captures {
                capture.cancel();
            }
            for pool in &mut asr_pools {
                pool.shutdown();
            }
        })?;
        drop(startup_report_sender);

        let mut running = Self {
            stop_control,
            source_lifetime: None,
            captures,
            worker_joins: Vec::with_capacity(1),
            asr_pools,
        };
        match spawn_recognition_scheduler(
            handle.clone(),
            config.clone(),
            runtime_config.clone(),
            worker_specs,
            running.stop_control.clone(),
        ) {
            Ok(worker_join) => running.worker_joins.push(worker_join),
            Err(error) => {
                let _ = running.stop_inner(RecognitionStopMode::Cancel);
                return Err(RecognitionStartError::AudioInput(anyhow!(
                    "failed to spawn STT profile recognition scheduler: {error}"
                )));
            }
        }

        if let Err(error) =
            collect_worker_startup_results(&expected_source_ids, &startup_report_receiver)
        {
            let _ = running.stop_inner(RecognitionStopMode::Cancel);
            return Err(RecognitionStartError::Asr(anyhow!(error)));
        }

        if let Err(error) = running.play_all_captures() {
            let source_ids = expected_source_ids
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let _ = running.stop_inner(RecognitionStopMode::Cancel);
            return Err(RecognitionStartError::AudioInput(anyhow!(
                "failed to play STT profile captures for [{source_ids}]: {error}"
            )));
        }

        Ok(running)
    }

    pub fn stop(mut self) -> RecognitionShutdownResult {
        self.stop_inner(RecognitionStopMode::Graceful)
    }

    pub(crate) fn cancel(mut self) -> RecognitionShutdownResult {
        self.stop_inner(RecognitionStopMode::Cancel)
    }

    pub(super) fn stop_inner(&mut self, mode: RecognitionStopMode) -> RecognitionShutdownResult {
        self.stop_control.request(mode);
        // Stop the producer before waiting for a graceful worker drain. This closes
        // desktop input channels; network senders are closed by their session owner.
        self.source_lifetime.take();
        for mut capture in std::mem::take(&mut self.captures) {
            if mode == RecognitionStopMode::Cancel {
                capture.cancel();
            }
            drop(capture);
        }
        let result = join_all_workers(std::mem::take(&mut self.worker_joins));
        // Lane runners only release their handles during the join above. The
        // shared model/runtime must outlive every lane and is joined last.
        for mut pool in std::mem::take(&mut self.asr_pools) {
            pool.shutdown();
        }
        result
    }

    fn play_all_captures(&self) -> Result<()> {
        for capture in &self.captures {
            capture.play()?;
        }
        Ok(())
    }
}

impl Drop for RunningRecognitionInput {
    fn drop(&mut self) {
        let _ = self.stop_inner(RecognitionStopMode::Graceful);
    }
}

fn spawn_recognition_worker(
    handle: AppHandle,
    config: ParapperConfig,
    runtime_config: Arc<RuntimeConfigState>,
    startup: RecognitionWorkerStartup,
    stop_control: Arc<RecognitionStopControl>,
    disconnect_policy: InputDisconnectPolicy,
) -> std::io::Result<Box<dyn RecognitionWorkerJoinHandle>> {
    let source_id = startup.source_identity.source_id.clone();
    let worker_source_id = source_id.clone();
    let join_handle = thread::Builder::new()
        .name("parapper-recognition-input".to_owned())
        .spawn(move || {
            run_recognition_input_worker(
                &handle,
                &config,
                runtime_config,
                startup,
                &stop_control,
                disconnect_policy,
            )
        })?;
    Ok(Box::new(ThreadRecognitionWorkerJoinHandle {
        source_id: worker_source_id,
        join_handle,
    }))
}

/// Starts the single shared scheduler used by explicit multi-source capture.
/// Legacy and WebSocket input intentionally keep `spawn_recognition_worker` so
/// their existing one-source lifecycle and wire contracts are unchanged.
fn spawn_recognition_scheduler(
    handle: AppHandle,
    config: ParapperConfig,
    runtime_config: Arc<RuntimeConfigState>,
    startups: Vec<RecognitionWorkerStartup>,
    stop_control: Arc<RecognitionStopControl>,
) -> std::io::Result<Box<dyn RecognitionWorkerJoinHandle>> {
    let join_handle = thread::Builder::new()
        .name("parapper-recognition-scheduler".to_owned())
        .spawn(move || {
            let mut scheduler =
                RecognitionSourceSchedulerLoop::new(&handle, &config, &runtime_config, startups);
            drive_recognition_input_loop(
                &mut scheduler,
                &stop_control,
                InputDisconnectPolicy::Cancel,
            )
        })?;
    Ok(Box::new(ThreadRecognitionWorkerJoinHandle {
        source_id: SourceId::from("explicit-source-scheduler"),
        join_handle,
    }))
}

fn run_recognition_input_worker(
    handle: &AppHandle,
    config: &ParapperConfig,
    runtime_config: Arc<RuntimeConfigState>,
    startup: RecognitionWorkerStartup,
    stop_control: &RecognitionStopControl,
    disconnect_policy: InputDisconnectPolicy,
) -> RecognitionShutdownResult {
    let mut outer_loop = RecognitionOuterLoop::new(handle, config, runtime_config, startup);
    drive_recognition_input_loop(&mut outer_loop, stop_control, disconnect_policy)
}

pub(super) trait RecognitionInputLoop {
    fn step(&mut self) -> RecognitionLoopStep;
    fn stop(&mut self) -> RecognitionShutdownResult;
    fn cancel(&mut self);
}

pub(super) fn drive_recognition_input_loop(
    outer_loop: &mut impl RecognitionInputLoop,
    stop_control: &RecognitionStopControl,
    disconnect_policy: InputDisconnectPolicy,
) -> RecognitionShutdownResult {
    loop {
        if stop_control.mode() == RecognitionStopMode::Cancel {
            outer_loop.cancel();
            return RecognitionShutdownResult::Cancelled;
        }
        match outer_loop.step() {
            RecognitionLoopStep::Progressed | RecognitionLoopStep::Idle => {}
            RecognitionLoopStep::InputDisconnected => {
                if stop_control.mode() == RecognitionStopMode::Running
                    && disconnect_policy == InputDisconnectPolicy::Cancel
                {
                    outer_loop.cancel();
                    return RecognitionShutdownResult::Cancelled;
                }
                return outer_loop.stop();
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RecognitionLoopStep {
    Progressed,
    Idle,
    InputDisconnected,
}
