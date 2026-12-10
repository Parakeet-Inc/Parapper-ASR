use super::{
    RuntimeConfigState,
    lifecycle::{RecognitionInputLoop, RecognitionLoopStep, aggregate_shutdown_result},
    source_loop::{RecognitionOuterLoop, SourceDiscontinuity, recognition_input_wait_timeout},
    startup::RecognitionWorkerStartup,
};
use crate::config::ParapperConfig;
use crate::recognition::RecognitionShutdownResult;
use parapper_stt_engine::SourceId;
use std::{collections::VecDeque, sync::Arc, thread, time::Duration};
use tauri::AppHandle;

pub(super) struct RecognitionSourceSchedulerLoop<S> {
    pub(super) sources: Vec<S>,
    ready: ReadySourceScheduler,
    input_closed: Vec<bool>,
    pub(super) stopped: Vec<bool>,
    idle_wait: Duration,
}

/// Production source-runtime seam for the shared scheduler.  Test sources use
/// this same trait and `RecognitionSourceSchedulerLoop::step_inner`; they do
/// not duplicate the round-robin or lifecycle decisions.
pub(super) trait ScheduledRecognitionSource {
    fn source_id(&self) -> &SourceId;
    fn take_queue_overrun(&mut self) -> Option<SourceDiscontinuity>;
    fn collect_available_input(&mut self) -> RecognitionLoopStep;
    fn has_pending_input(&self) -> bool;
    fn process_one_pending_input(&mut self) -> bool;
    fn step_driver_only(&mut self);
    fn flush_input_for_source_stop(&mut self);
    fn finish_source_drain_if_idle(&mut self) -> bool;
    fn shutdown_source(&mut self) -> RecognitionShutdownResult;
    fn cancel_source(&mut self);
}

/// The shared deterministic scheduling policy used by explicit source runtimes.
/// A source can occur in the ready queue at most once until it has received its
/// fixed one-chunk quota and is requeued at the tail.
#[derive(Default)]
struct ReadySourceScheduler {
    ready: VecDeque<usize>,
}

impl ReadySourceScheduler {
    fn mark_ready(&mut self, source_index: usize) {
        if !self.ready.contains(&source_index) {
            self.ready.push_back(source_index);
        }
    }

    fn next_ready(&mut self) -> Option<usize> {
        self.ready.pop_front()
    }

    fn requeue_after_quota(&mut self, source_index: usize, still_ready: bool) {
        if still_ready {
            self.mark_ready(source_index);
        }
    }
}

impl<'a> RecognitionSourceSchedulerLoop<RecognitionOuterLoop<'a>> {
    pub(super) fn new(
        handle: &'a AppHandle,
        config: &'a ParapperConfig,
        runtime_config: &Arc<RuntimeConfigState>,
        startups: Vec<RecognitionWorkerStartup>,
    ) -> Self {
        let idle_wait = recognition_input_wait_timeout(config);
        RecognitionSourceSchedulerLoop::from_sources(
            startups
                .into_iter()
                .map(|startup| {
                    RecognitionOuterLoop::new(handle, config, runtime_config.clone(), startup)
                })
                .collect(),
            idle_wait,
        )
    }
}

impl<S: ScheduledRecognitionSource> RecognitionSourceSchedulerLoop<S> {
    pub(super) fn from_sources(sources: Vec<S>, idle_wait: Duration) -> Self {
        let source_count = sources.len();
        Self {
            sources,
            ready: ReadySourceScheduler::default(),
            input_closed: vec![false; source_count],
            stopped: vec![false; source_count],
            idle_wait,
        }
    }

    fn all_sources_stopped(&self) -> bool {
        self.stopped.iter().all(|stopped| *stopped)
    }

    fn collect_ready_sources(&mut self) {
        for index in 0..self.sources.len() {
            if self.stopped[index] || self.input_closed[index] {
                continue;
            }
            let source = &mut self.sources[index];
            if let Some(discontinuity) = source.take_queue_overrun() {
                log::warn!(
                    "recognition source {} discontinuity={discontinuity:?}; continuing this source",
                    source.source_id(),
                );
            }
            if matches!(
                source.collect_available_input(),
                RecognitionLoopStep::InputDisconnected
            ) && !source.has_pending_input()
            {
                self.input_closed[index] = true;
                source.flush_input_for_source_stop();
                log::info!(
                    "recognition source {} input closed; flushing and draining only this source",
                    source.source_id()
                );
                continue;
            }
            if source.has_pending_input() {
                self.ready.mark_ready(index);
            }
        }
    }

    pub(super) fn step_inner(&mut self) -> RecognitionLoopStep {
        self.step_inner_with_sleeper(thread::sleep)
    }

    /// Executes one shared scheduling turn. The injected sleeper is a narrow
    /// test seam: a real scheduler sleeps only when it consumed no source
    /// input, so tests can assert that partial native-rate packets never add
    /// artificial latency before they form a VAD frame.
    pub(super) fn step_inner_with_sleeper(
        &mut self,
        sleep: impl FnOnce(Duration),
    ) -> RecognitionLoopStep {
        self.collect_ready_sources();
        let mut progressed = false;
        if let Some(index) = self.ready.next_ready() {
            let source = &mut self.sources[index];
            progressed = source.process_one_pending_input();
            self.ready.requeue_after_quota(
                index,
                source.has_pending_input() && !self.input_closed[index] && !self.stopped[index],
            );
        }

        // Results and pending finalization remain source-local.  Stepping an
        // idle source does not advance its audio clock because no VAD frame is
        // pushed here.
        for (index, source) in self.sources.iter_mut().enumerate() {
            if !self.stopped[index] {
                source.step_driver_only();
            }
        }

        for index in 0..self.sources.len() {
            if self.input_closed[index]
                && !self.stopped[index]
                && self.sources[index].finish_source_drain_if_idle()
            {
                let result = self.sources[index].shutdown_source();
                log::debug!(
                    "recognition source {} drained after input close: {result:?}",
                    self.sources[index].source_id()
                );
                self.stopped[index] = true;
            }
        }

        if self.all_sources_stopped() {
            RecognitionLoopStep::InputDisconnected
        } else if progressed {
            RecognitionLoopStep::Progressed
        } else {
            sleep(self.idle_wait);
            RecognitionLoopStep::Idle
        }
    }

    fn stop_inner(&mut self) -> RecognitionShutdownResult {
        self.sources.iter_mut().enumerate().fold(
            RecognitionShutdownResult::Completed,
            |result, (index, source)| {
                if self.stopped[index] {
                    result
                } else {
                    aggregate_shutdown_result(result, source.shutdown_source())
                }
            },
        )
    }

    fn cancel_inner(&mut self) {
        for (index, source) in self.sources.iter_mut().enumerate() {
            if !self.stopped[index] {
                source.cancel_source();
            }
        }
    }
}

impl<S: ScheduledRecognitionSource> RecognitionInputLoop for RecognitionSourceSchedulerLoop<S> {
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
