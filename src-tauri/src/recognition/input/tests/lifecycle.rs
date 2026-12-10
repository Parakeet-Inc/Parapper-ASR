use super::super::lifecycle::{
    RecognitionInputLoop, RecognitionLoopStep, RecognitionStopControl, RecognitionStopMode,
    RecognitionWorkerJoinHandle, RunningRecognitionInput, drive_recognition_input_loop,
    join_all_workers,
};
use crate::recognition::RecognitionShutdownResult;
use crate::recognition::input_source::InputDisconnectPolicy;
use parapper_stt_engine::SourceId;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

struct ScriptedInputLoop {
    steps: VecDeque<RecognitionLoopStep>,
    observed_steps: usize,
    stopped: bool,
    cancelled: bool,
}

struct FakeWorkerJoin {
    source_id: SourceId,
    result: RecognitionShutdownResult,
    joined: Arc<Mutex<Vec<SourceId>>>,
}

impl RecognitionWorkerJoinHandle for FakeWorkerJoin {
    fn source_id(&self) -> &SourceId {
        &self.source_id
    }

    fn join(self: Box<Self>) -> RecognitionShutdownResult {
        self.joined.lock().unwrap().push(self.source_id.clone());
        self.result
    }
}

struct FakeStopWorkerJoin {
    source_id: SourceId,
    stop_control: Arc<RecognitionStopControl>,
    observed: Arc<Mutex<Vec<(SourceId, RecognitionStopMode)>>>,
}

impl RecognitionWorkerJoinHandle for FakeStopWorkerJoin {
    fn source_id(&self) -> &SourceId {
        &self.source_id
    }

    fn join(self: Box<Self>) -> RecognitionShutdownResult {
        self.observed
            .lock()
            .unwrap()
            .push((self.source_id.clone(), self.stop_control.mode()));
        RecognitionShutdownResult::Cancelled
    }
}

#[test]
fn worker_join_collector_joins_every_lane_and_uses_timeout_cancel_complete_priority() {
    // This seam bypasses production thread::JoinHandle only; it exercises the same
    // production collector and aggregation used after real recognition workers exit.
    let joined = Arc::new(Mutex::new(Vec::new()));
    let workers: Vec<Box<dyn RecognitionWorkerJoinHandle>> = vec![
        Box::new(FakeWorkerJoin {
            source_id: SourceId::from("completed"),
            result: RecognitionShutdownResult::Completed,
            joined: joined.clone(),
        }),
        Box::new(FakeWorkerJoin {
            source_id: SourceId::from("timed-out"),
            result: RecognitionShutdownResult::TimedOut,
            joined: joined.clone(),
        }),
        Box::new(FakeWorkerJoin {
            source_id: SourceId::from("cancelled"),
            result: RecognitionShutdownResult::Cancelled,
            joined: joined.clone(),
        }),
    ];

    assert_eq!(
        join_all_workers(workers),
        RecognitionShutdownResult::TimedOut
    );
    assert_eq!(
        *joined.lock().unwrap(),
        vec![
            SourceId::from("completed"),
            SourceId::from("timed-out"),
            SourceId::from("cancelled"),
        ],
        "a higher-priority result must not short-circuit the remaining joins"
    );
}

#[test]
fn running_input_cancel_requests_every_lane_and_joins_them_all() {
    let stop_control = Arc::new(RecognitionStopControl::default());
    let observed = Arc::new(Mutex::new(Vec::new()));
    let worker_joins: Vec<Box<dyn RecognitionWorkerJoinHandle>> =
        ["speaker-a", "speaker-b", "speaker-c"]
            .into_iter()
            .map(|source_id| {
                Box::new(FakeStopWorkerJoin {
                    source_id: SourceId::from(source_id),
                    stop_control: stop_control.clone(),
                    observed: observed.clone(),
                }) as Box<dyn RecognitionWorkerJoinHandle>
            })
            .collect();
    let mut running = RunningRecognitionInput {
        stop_control,
        source_lifetime: None,
        captures: Vec::new(),
        worker_joins,
        asr_pools: Vec::new(),
    };

    assert_eq!(
        running.stop_inner(RecognitionStopMode::Cancel),
        RecognitionShutdownResult::Cancelled
    );
    assert_eq!(
        *observed.lock().unwrap(),
        vec![
            (SourceId::from("speaker-a"), RecognitionStopMode::Cancel),
            (SourceId::from("speaker-b"), RecognitionStopMode::Cancel),
            (SourceId::from("speaker-c"), RecognitionStopMode::Cancel),
        ],
        "stop_inner must publish Cancel before collecting every worker"
    );
}

impl RecognitionInputLoop for ScriptedInputLoop {
    fn step(&mut self) -> RecognitionLoopStep {
        self.observed_steps += 1;
        self.steps.pop_front().expect("scripted step")
    }

    fn stop(&mut self) -> RecognitionShutdownResult {
        self.stopped = true;
        RecognitionShutdownResult::Completed
    }

    fn cancel(&mut self) {
        self.cancelled = true;
    }
}

#[test]
fn graceful_stop_processes_accepted_input_until_the_source_disconnects() {
    let control = RecognitionStopControl::default();
    control.request(RecognitionStopMode::Graceful);
    let mut input_loop = ScriptedInputLoop {
        steps: VecDeque::from([
            RecognitionLoopStep::Progressed,
            RecognitionLoopStep::Progressed,
            RecognitionLoopStep::InputDisconnected,
        ]),
        observed_steps: 0,
        stopped: false,
        cancelled: false,
    };

    drive_recognition_input_loop(&mut input_loop, &control, InputDisconnectPolicy::Cancel);

    assert_eq!(input_loop.observed_steps, 3);
    assert!(input_loop.stopped);
    assert!(!input_loop.cancelled);
}

#[test]
fn unexpected_network_disconnect_cancels_incomplete_work() {
    let control = RecognitionStopControl::default();
    let mut input_loop = ScriptedInputLoop {
        steps: VecDeque::from([RecognitionLoopStep::InputDisconnected]),
        observed_steps: 0,
        stopped: false,
        cancelled: false,
    };

    drive_recognition_input_loop(&mut input_loop, &control, InputDisconnectPolicy::Cancel);

    assert!(input_loop.cancelled);
    assert!(!input_loop.stopped);
}

#[test]
fn unexpected_desktop_disconnect_flushes_the_last_processed_segment() {
    let control = RecognitionStopControl::default();
    let mut input_loop = ScriptedInputLoop {
        steps: VecDeque::from([RecognitionLoopStep::InputDisconnected]),
        observed_steps: 0,
        stopped: false,
        cancelled: false,
    };

    drive_recognition_input_loop(&mut input_loop, &control, InputDisconnectPolicy::Graceful);

    assert!(input_loop.stopped);
    assert!(!input_loop.cancelled);
}

#[test]
fn cancel_control_overrides_graceful_stop_without_entering_the_audio_queue() {
    let control = RecognitionStopControl::default();

    control.request(RecognitionStopMode::Graceful);
    control.request(RecognitionStopMode::Cancel);

    assert_eq!(control.mode(), RecognitionStopMode::Cancel);
}
