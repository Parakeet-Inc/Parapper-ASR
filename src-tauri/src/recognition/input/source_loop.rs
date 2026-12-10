use super::{
    RecognitionStreamEvent, RuntimeConfigState,
    lifecycle::{RecognitionInputLoop, RecognitionLoopStep},
    runtime_config::{RuntimeConfigCursor, RuntimeConfigDirty, resolve_runtime_config_for_source},
    scheduler::ScheduledRecognitionSource,
    startup::RecognitionWorkerStartup,
};
use crate::{
    audio::{AudioInputProcessor, InputChunk, ProcessedAudioChunk, SourceQueueOverrun},
    config::ParapperConfig,
    error_event::{ErrorSeverity, ParapperErrorType, emit_parapper_error},
    model::vad_model_path,
    recognition::{
        RecognitionDriver, RecognitionDriverHandle, RecognitionShutdownResult,
        config::stt_runtime_parameters,
        events::{VadState, VadStateEvent},
    },
};
use anyhow::Result;
use parapper_models::vad::{OnnxRuntimeSileroVadEngine, VadEngine, VadResult};
use parapper_stt_engine::{SourceId, SourceIdentitySnapshot};
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError},
    },
    time::Duration,
};
use tauri::{AppHandle, Emitter};

pub(super) struct RecognitionOuterLoop<'a> {
    pub(super) handle: &'a AppHandle,
    pub(super) source_id: SourceId,
    pub(super) queue_overrun: Option<Arc<SourceQueueOverrun>>,
    pub(super) observed_overrun_epoch: u64,
    pub(super) runtime_config: Arc<RuntimeConfigState>,
    pub(super) runtime_config_cursor: RuntimeConfigCursor,
    pub(super) applied_config: Arc<ParapperConfig>,
    // A profile may be removed while its shared capture endpoint remains
    // active for other sources.  Keep this lane fail-closed without stopping
    // those unrelated sources.
    pub(super) profile_mode: bool,
    pub(super) profile_disabled: bool,
    pub(super) receiver: Receiver<InputChunk>,
    pub(super) pending_input: PendingInputChunks,
    pub(super) pending_vad_frames: PendingVadFrames,
    pub(super) audio_processor: AudioInputProcessor,
    pub(super) vad_stage: Option<RecognitionVadStage>,
    pub(super) driver: Option<Box<dyn RecognitionDriverHandle>>,
}

/// A gap in one source's audio timeline.  It is intentionally source-scoped:
/// a discontinuity never authorizes clearing another source's VAD, Segment,
/// Turn or ASR state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SourceDiscontinuity {
    QueueOverrun { epoch: u64, dropped_samples: u64 },
}

#[derive(Default)]
pub(super) struct PendingInputChunks {
    pub(super) chunks: VecDeque<InputChunk>,
}

#[derive(Default)]
pub(super) struct PendingVadFrames {
    pub(super) frames: VecDeque<ProcessedAudioChunk>,
}

pub(super) struct VadFrame {
    pub(super) asr_samples: Vec<f32>,
    pub(super) result: VadResult,
}

pub(super) struct RecognitionVadStage {
    pub(super) handle: AppHandle,
    pub(super) source_id: Option<SourceId>,
    pub(super) vad: Box<dyn VadEngine>,
    pub(super) activity_sender: Option<Sender<RecognitionStreamEvent>>,
    pub(super) was_speech: bool,
}

impl PendingInputChunks {
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.chunks.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub(super) fn pop_front(&mut self) -> Option<InputChunk> {
        self.chunks.pop_front()
    }

    pub(super) fn collect_from(
        &mut self,
        receiver: &Receiver<InputChunk>,
        wait_timeout: Duration,
    ) -> RecognitionLoopStep {
        if self.chunks.is_empty() {
            match receiver.recv_timeout(wait_timeout) {
                Ok(chunk) => self.chunks.push_back(chunk),
                Err(RecvTimeoutError::Timeout) => return RecognitionLoopStep::Idle,
                Err(RecvTimeoutError::Disconnected) => {
                    return RecognitionLoopStep::InputDisconnected;
                }
            }
        }

        loop {
            match receiver.try_recv() {
                Ok(chunk) => self.chunks.push_back(chunk),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if self.chunks.is_empty() {
                        return RecognitionLoopStep::InputDisconnected;
                    }
                    break;
                }
            }
        }

        RecognitionLoopStep::Progressed
    }

    fn collect_available_from(&mut self, receiver: &Receiver<InputChunk>) -> RecognitionLoopStep {
        loop {
            match receiver.try_recv() {
                Ok(chunk) => self.chunks.push_back(chunk),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return if self.chunks.is_empty() {
                        RecognitionLoopStep::InputDisconnected
                    } else {
                        RecognitionLoopStep::Progressed
                    };
                }
            }
        }
        if self.chunks.is_empty() {
            RecognitionLoopStep::Idle
        } else {
            RecognitionLoopStep::Progressed
        }
    }
}

impl PendingVadFrames {
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.frames.len()
    }

    pub(super) fn push(&mut self, samples: ProcessedAudioChunk) {
        self.frames.push_back(samples);
    }

    pub(super) fn pop_front(&mut self) -> Option<ProcessedAudioChunk> {
        self.frames.pop_front()
    }
}

impl RecognitionVadStage {
    pub(super) fn new(
        handle: AppHandle,
        config: &ParapperConfig,
        activity_sender: Option<Sender<RecognitionStreamEvent>>,
        source_id: Option<SourceId>,
    ) -> Result<Self> {
        let vad_path = vad_model_path(&handle)?;
        let vad = OnnxRuntimeSileroVadEngine::new(&vad_path, config.segmentation.vad_threshold)?;
        Ok(Self {
            handle,
            source_id,
            vad: Box::new(vad),
            activity_sender,
            was_speech: false,
        })
    }

    fn emit_state(&self, state: VadState, probability: f32) {
        let _ = self.handle.emit(
            "parapper://vad-state",
            VadStateEvent {
                source_id: self.source_id.clone(),
                state,
                probability,
            },
        );
    }

    fn update_config(&mut self, config: &ParapperConfig) {
        self.vad.set_threshold(config.segmentation.vad_threshold);
    }

    pub(super) fn process(&mut self, samples: ProcessedAudioChunk) -> Result<VadFrame> {
        let result = self.vad.process(samples.vad_samples())?;
        let state = if result.is_speech {
            VadState::Speech
        } else {
            VadState::Silence
        };
        if result.is_speech
            && !self.was_speech
            && let Some(sender) = &self.activity_sender
        {
            let _ = sender.send(RecognitionStreamEvent::SpeechStarted);
        }
        self.was_speech = result.is_speech;
        self.emit_state(state, result.probability);

        Ok(VadFrame {
            asr_samples: samples.into_asr_samples(),
            result,
        })
    }
}

impl Drop for RecognitionVadStage {
    fn drop(&mut self) {
        // Disabled or disconnected profiles must not leave the shared badge active.
        self.emit_state(VadState::Silence, 0.0);
    }
}

impl<'a> RecognitionOuterLoop<'a> {
    pub(super) fn new(
        handle: &'a AppHandle,
        _config: &'a ParapperConfig,
        runtime_config: Arc<RuntimeConfigState>,
        startup: RecognitionWorkerStartup,
    ) -> Self {
        let RecognitionWorkerStartup {
            config: source_config,
            source_identity,
            receiver,
            audio_processor,
            vad_stage,
            asr_startup_sender,
            output_sink,
            queue_overrun,
            asr_pool,
            profile_mode,
        } = startup;
        let source_id = source_identity.source_id.clone();
        let pooled = asr_pool.is_some();
        let driver = if let Some(pool) = asr_pool {
            RecognitionDriver::new_for_production_with_pool_and_output_sink_and_source_identity(
                handle,
                &source_config,
                &pool,
                source_identity.clone(),
                output_sink,
            )
        } else if source_identity == SourceIdentitySnapshot::legacy_single_source() {
            RecognitionDriver::new_for_production_with_output_sink(
                handle,
                &source_config,
                Some(asr_startup_sender.clone()),
                output_sink,
            )
        } else {
            RecognitionDriver::new_for_production_with_output_sink_and_source_identity(
                handle,
                &source_config,
                Some(asr_startup_sender.clone()),
                source_identity,
                output_sink,
            )
        };
        if pooled {
            // Pool preload completed before the scheduler was spawned; this
            // report marks this lane's scheduler construction as ready.
            let _ = asr_startup_sender.send(Ok(()));
        }
        Self {
            handle,
            source_id,
            observed_overrun_epoch: queue_overrun
                .as_ref()
                .map_or(0, |overrun| overrun.snapshot().0),
            queue_overrun,
            runtime_config,
            runtime_config_cursor: RuntimeConfigCursor::default(),
            applied_config: Arc::new(source_config),
            profile_mode,
            profile_disabled: false,
            receiver,
            pending_input: PendingInputChunks::default(),
            pending_vad_frames: PendingVadFrames::default(),
            audio_processor,
            vad_stage: Some(vad_stage),
            driver: Some(Box::new(driver)),
        }
    }

    pub(super) fn step_inner(&mut self) -> RecognitionLoopStep {
        self.apply_runtime_config_update();
        let current_config = self.applied_config.clone();
        let input_status = self.collect_input(&current_config);
        if matches!(input_status, RecognitionLoopStep::InputDisconnected) {
            return RecognitionLoopStep::InputDisconnected;
        }

        let audio_progressed = self.process_pending_input(&current_config);
        let vad_progressed = self.process_pending_vad_frames();
        if let Some(driver) = self.driver.as_mut() {
            driver.step();
        }

        if audio_progressed || vad_progressed {
            RecognitionLoopStep::Progressed
        } else {
            input_status
        }
    }

    fn collect_available_input(&mut self) -> RecognitionLoopStep {
        self.apply_runtime_config_update();
        self.pending_input.collect_available_from(&self.receiver)
    }

    /// Services one input chunk and every VAD frame produced from that chunk.
    /// It intentionally does not drain `pending_input`: the source scheduler is
    /// responsible for returning a still-ready source to the round-robin tail.
    fn process_one_pending_input(&mut self) -> bool {
        let Some(chunk) = self.pending_input.pop_front() else {
            return false;
        };
        if self.profile_disabled {
            drop(chunk);
            return true;
        }
        let current_config = self.applied_config.clone();
        let vad_enabled = self.vad_stage.is_some();
        let pending_vad_frames = &mut self.pending_vad_frames;
        self.audio_processor
            .process(&chunk, &current_config, |samples| {
                if vad_enabled {
                    pending_vad_frames.push(samples);
                }
            });
        // A native device callback may be smaller than one fixed 32 ms VAD
        // frame. Consuming it still releases capture-queue capacity and must
        // keep the shared scheduler hot; otherwise each partial callback is
        // followed by an artificial idle sleep and multiple live devices
        // inevitably fall behind their clocks.
        let _ = self.process_pending_vad_frames();
        true
    }

    fn step_driver_only(&mut self) {
        if let Some(driver) = self.driver.as_mut() {
            // This only advances ASR completions/pending work. Runtime ticks and
            // source audio clocks advance exclusively in `push_vad_frame`.
            driver.step();
        }
    }

    fn flush_input_for_source_stop(&mut self) {
        if let Some(driver) = self.driver.as_mut() {
            driver.flush_input();
        }
    }

    fn finish_source_drain_if_idle(&mut self) -> bool {
        let Some(driver) = self.driver.as_mut() else {
            return true;
        };
        if driver.has_pending_work() {
            return false;
        }
        driver.finalize_open_turn_after_drain();
        !driver.has_pending_work()
    }

    fn take_queue_overrun(&mut self) -> Option<SourceDiscontinuity> {
        let overrun = self.queue_overrun.as_ref()?;
        let (epoch, dropped_samples) = overrun.snapshot();
        if epoch == self.observed_overrun_epoch {
            return None;
        }
        self.observed_overrun_epoch = epoch;
        Some(SourceDiscontinuity::QueueOverrun {
            epoch,
            dropped_samples,
        })
    }

    fn stop_inner(&mut self) -> RecognitionShutdownResult {
        self.vad_stage = None;
        if let Some(mut driver) = self.driver.take() {
            return driver.shutdown();
        }
        RecognitionShutdownResult::Cancelled
    }

    fn cancel_inner(&mut self) {
        self.vad_stage = None;
        if let Some(mut driver) = self.driver.take() {
            driver.cancel();
        }
    }

    pub(super) fn apply_runtime_config_update(&mut self) {
        let Some(update) = self
            .runtime_config
            .take_updated_config(&mut self.runtime_config_cursor)
        else {
            return;
        };
        debug_assert_eq!(update.revision, self.runtime_config_cursor.revision);
        // A source removed from the active profile plan cannot safely rebuild
        // its VAD/driver in place. It remains closed until the next global
        // recognition start, while still advancing this cursor on later edits.
        if self.profile_disabled {
            return;
        }
        let resolved_config = match resolve_runtime_config_for_source(
            &update.config,
            &self.source_id,
            self.profile_mode,
        ) {
            Ok(config) => config,
            Err(error) => {
                log::error!(
                    "stt profile source {} is no longer resolvable after runtime config update: {error}",
                    self.source_id
                );
                self.profile_disabled = true;
                self.pending_input = PendingInputChunks::default();
                self.pending_vad_frames = PendingVadFrames::default();
                self.vad_stage = None;
                self.cancel_inner();
                return;
            }
        };
        let dirty = RuntimeConfigDirty::between(&self.applied_config, &resolved_config);
        self.applied_config = Arc::new(resolved_config);
        if dirty.is_empty() {
            return;
        }
        if dirty.driver()
            && let Some(driver) = self.driver.as_mut()
        {
            driver.update_runtime_parameters(stt_runtime_parameters(&self.applied_config));
        }
        if dirty.vad()
            && let Some(vad_stage) = self.vad_stage.as_mut()
        {
            vad_stage.update_config(&self.applied_config);
        }
    }

    pub(super) fn collect_input(&mut self, current_config: &ParapperConfig) -> RecognitionLoopStep {
        self.pending_input.collect_from(
            &self.receiver,
            recognition_input_wait_timeout(current_config),
        )
    }

    pub(super) fn process_pending_input(&mut self, current_config: &ParapperConfig) -> bool {
        let mut progressed = false;
        while let Some(chunk) = self.pending_input.pop_front() {
            if self.profile_disabled {
                drop(chunk);
                progressed = true;
                continue;
            }
            let vad_enabled = self.vad_stage.is_some();
            let pending_vad_frames = &mut self.pending_vad_frames;
            self.audio_processor
                .process(&chunk, current_config, |samples| {
                    progressed = true;
                    if vad_enabled {
                        pending_vad_frames.push(samples);
                    }
                });
        }
        progressed
    }

    pub(super) fn process_pending_vad_frames(&mut self) -> bool {
        let mut progressed = false;
        while let Some(samples) = self.pending_vad_frames.pop_front() {
            let Some(vad_stage) = self.vad_stage.as_mut() else {
                continue;
            };
            match vad_stage.process(samples) {
                Ok(frame) => {
                    progressed = true;
                    if let Some(driver) = self.driver.as_mut() {
                        driver.push_vad_frame(&frame.asr_samples, frame.result);
                    }
                }
                Err(err) => {
                    emit_parapper_error(
                        self.handle,
                        ParapperErrorType::Vad,
                        ErrorSeverity::Warning,
                        Some(err.to_string()),
                    );
                }
            }
        }
        progressed
    }
}

impl ScheduledRecognitionSource for RecognitionOuterLoop<'_> {
    fn source_id(&self) -> &SourceId {
        &self.source_id
    }

    fn take_queue_overrun(&mut self) -> Option<SourceDiscontinuity> {
        Self::take_queue_overrun(self)
    }

    fn collect_available_input(&mut self) -> RecognitionLoopStep {
        Self::collect_available_input(self)
    }

    fn has_pending_input(&self) -> bool {
        !self.pending_input.is_empty()
    }

    fn process_one_pending_input(&mut self) -> bool {
        Self::process_one_pending_input(self)
    }

    fn step_driver_only(&mut self) {
        Self::step_driver_only(self);
    }

    fn flush_input_for_source_stop(&mut self) {
        Self::flush_input_for_source_stop(self);
    }

    fn finish_source_drain_if_idle(&mut self) -> bool {
        Self::finish_source_drain_if_idle(self)
    }

    fn shutdown_source(&mut self) -> RecognitionShutdownResult {
        Self::stop_inner(self)
    }

    fn cancel_source(&mut self) {
        Self::cancel_inner(self);
    }
}

impl RecognitionInputLoop for RecognitionOuterLoop<'_> {
    fn step(&mut self) -> RecognitionLoopStep {
        self.step_inner()
    }

    fn stop(&mut self) -> RecognitionShutdownResult {
        self.stop_inner()
    }

    fn cancel(&mut self) {
        self.cancel_inner();
    }
}

pub(super) fn recognition_input_wait_timeout(config: &ParapperConfig) -> Duration {
    let half_vad_interval_ms = u64::from(config.segmentation.vad_interval_ms.max(1)).div_ceil(2);
    Duration::from_millis(half_vad_interval_ms.max(1))
}
