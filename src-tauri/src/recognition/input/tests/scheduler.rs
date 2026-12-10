use super::super::RuntimeConfigState;
use super::super::lifecycle::RecognitionLoopStep;
use super::super::scheduler::{RecognitionSourceSchedulerLoop, ScheduledRecognitionSource};
use super::super::source_loop::SourceDiscontinuity;
use super::fixtures::{profile_outer_loop_with_48khz_input, stt_profile};
use crate::audio::{AudioInputProcessor, InputChunk};
use crate::config::ParapperConfig;
use crate::recognition::RecognitionShutdownResult;
use parapper_stt_engine::SourceId;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

struct FakeScheduledSource {
    source_id: SourceId,
    input: VecDeque<f32>,
    input_closed: bool,
    queue_overrun: Option<SourceDiscontinuity>,
    events: Arc<Mutex<Vec<String>>>,
}

impl FakeScheduledSource {
    fn new(
        source_id: &str,
        input: impl IntoIterator<Item = f32>,
        input_closed: bool,
        queue_overrun: Option<SourceDiscontinuity>,
        events: Arc<Mutex<Vec<String>>>,
    ) -> Self {
        Self {
            source_id: SourceId::from(source_id),
            input: input.into_iter().collect(),
            input_closed,
            queue_overrun,
            events,
        }
    }

    fn record(&self, event: &str) {
        self.events
            .lock()
            .unwrap()
            .push(format!("{}:{event}", self.source_id));
    }
}

impl ScheduledRecognitionSource for FakeScheduledSource {
    fn source_id(&self) -> &SourceId {
        &self.source_id
    }

    fn take_queue_overrun(&mut self) -> Option<SourceDiscontinuity> {
        self.queue_overrun.take()
    }

    fn collect_available_input(&mut self) -> RecognitionLoopStep {
        self.record(if self.input_closed {
            "input_closed"
        } else {
            "collect"
        });
        if self.input_closed && self.input.is_empty() {
            RecognitionLoopStep::InputDisconnected
        } else if self.input.is_empty() {
            RecognitionLoopStep::Idle
        } else {
            RecognitionLoopStep::Progressed
        }
    }

    fn has_pending_input(&self) -> bool {
        !self.input.is_empty()
    }

    fn process_one_pending_input(&mut self) -> bool {
        let Some(sample) = self.input.pop_front() else {
            return false;
        };
        self.record(&format!("process:{sample}"));
        true
    }

    fn step_driver_only(&mut self) {
        self.record("pending_drain");
    }

    fn flush_input_for_source_stop(&mut self) {
        self.record("flush");
    }

    fn finish_source_drain_if_idle(&mut self) -> bool {
        self.record("finalize");
        true
    }

    fn shutdown_source(&mut self) -> RecognitionShutdownResult {
        self.record("shutdown");
        RecognitionShutdownResult::Completed
    }

    fn cancel_source(&mut self) {
        self.record("cancel");
    }
}

fn queued_callback_packet(
    sender: &mpsc::Sender<InputChunk>,
    queued_samples: &Arc<AtomicUsize>,
    marker: f32,
) {
    // A 48 kHz device callback delivering 512 mono samples contains
    // 10.67 ms of audio. Keep the production queue permit on the chunk so
    // this test observes whether the shared scheduler actually releases
    // capture backlog as it consumes each callback packet.
    let samples = vec![marker; 512];
    queued_samples.fetch_add(samples.len(), Ordering::AcqRel);
    sender
        .send(InputChunk::with_queue_permit(
            samples,
            Arc::clone(queued_samples),
        ))
        .expect("test capture lane should remain connected");
}

#[test]
fn production_source_scheduler_services_one_chunk_per_source_before_returning_to_a_backlog() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut scheduler = RecognitionSourceSchedulerLoop::from_sources(
        vec![
            FakeScheduledSource::new("speaker-a", [10.0, 11.0, 12.0], false, None, events.clone()),
            FakeScheduledSource::new("speaker-b", [20.0], false, None, events.clone()),
        ],
        Duration::ZERO,
    );

    for _ in 0..4 {
        assert_eq!(scheduler.step_inner(), RecognitionLoopStep::Progressed);
    }

    let processed = events
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.contains(":process:"))
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(
        processed,
        vec![
            "speaker-a:process:10".to_owned(),
            "speaker-b:process:20".to_owned(),
            "speaker-a:process:11".to_owned(),
            "speaker-a:process:12".to_owned(),
        ],
        "the production scheduler seam must requeue a still-ready source only after its one-chunk quota"
    );
}

#[test]
fn profile_scheduler_applies_live_volume_and_zero_mute_to_each_lane_before_audio() {
    let handle = crate::recognition::tests::tauri_test_handle();
    let mut config = ParapperConfig {
        stt_profiles: vec![
            stt_profile("a", "A", None, None, 0),
            stt_profile("b", "B", None, None, 1),
        ],
        ..ParapperConfig::default()
    };
    let runtime = Arc::new(RuntimeConfigState::new(config.clone()));
    let mut senders = Vec::new();
    let mut observations = Vec::new();
    let sources = ["a", "b"]
        .into_iter()
        .map(|id| {
            let (sender, receiver) = mpsc::channel();
            let observed = Arc::new(Mutex::new(Vec::new()));
            let mut source = profile_outer_loop_with_48khz_input(
                &handle,
                id,
                receiver,
                runtime.clone(),
                observed.clone(),
            );
            source.audio_processor = AudioInputProcessor::initialize_for_source(
                handle.clone(),
                &ParapperConfig::default(),
                16_000,
                Some(SourceId::from(id)),
            )
            .unwrap();
            senders.push(sender);
            observations.push(observed);
            source
        })
        .collect();
    let mut scheduler =
        RecognitionSourceSchedulerLoop::from_sources(sources, Duration::from_millis(1));
    // Both lanes remain connected across edits, including mute and recovery.
    for (volumes, muted, expected) in [
        ([-6.0206, -12.0412], [false, false], [0.5_f32, 0.25]),
        ([-40.0, 20.0], [false, false], [0.0, 10.0]),
        (
            [-39.0, 0.0],
            [false, false],
            [10.0_f32.powf(-39.0 / 20.0), 1.0],
        ),
        ([0.0, -6.0206], [false, true], [1.0, 0.0]),
        ([0.0, 0.0], [false, false], [1.0, 1.0]),
    ] {
        for index in 0..2 {
            config.stt_profiles[index].input.volume_db = volumes[index];
            config.stt_profiles[index].input.muted = muted[index];
        }
        runtime.replace(config.clone());
        for sender in &senders {
            sender
                .send(InputChunk::with_queue_permit(
                    vec![1.0; 512],
                    Arc::new(AtomicUsize::new(512)),
                ))
                .unwrap();
        }
        for _ in 0..2 {
            scheduler.step_inner_with_sleeper(|_| panic!("queued audio must not sleep"));
        }
        for index in 0..2 {
            let frames = std::mem::take(&mut *observations[index].lock().unwrap());
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].len(), 512);
            assert!(
                frames[0]
                    .iter()
                    .all(|sample| (sample - expected[index]).abs() < 1e-5),
                "lane={index}, volumes={volumes:?}, expected={}, first={:?}",
                expected[index],
                frames[0].first()
            );
        }
    }
}

#[test]
fn two_48khz_capture_lanes_consume_each_512_sample_packet_without_sleeping_before_vad_frame() {
    let handle = crate::recognition::tests::tauri_test_handle();
    let config = ParapperConfig {
        stt_profiles: vec![
            stt_profile("motu-in", "In", None, None, 0),
            stt_profile("motu-out", "Out", None, None, 1),
        ],
        ..ParapperConfig::default()
    };
    let runtime_config = Arc::new(RuntimeConfigState::new(config));
    let (sender_a, receiver_a) = mpsc::channel();
    let (sender_b, receiver_b) = mpsc::channel();
    let queued_a = Arc::new(AtomicUsize::new(0));
    let queued_b = Arc::new(AtomicUsize::new(0));
    let observed_a = Arc::new(Mutex::new(Vec::new()));
    let observed_b = Arc::new(Mutex::new(Vec::new()));

    for marker in [1.0_f32, 2.0, 3.0] {
        queued_callback_packet(&sender_a, &queued_a, marker);
    }
    for marker in [11.0_f32, 12.0, 13.0] {
        queued_callback_packet(&sender_b, &queued_b, marker);
    }
    drop(sender_a);
    drop(sender_b);

    let mut scheduler = RecognitionSourceSchedulerLoop::from_sources(
        vec![
            profile_outer_loop_with_48khz_input(
                &handle,
                "motu-in",
                receiver_a,
                runtime_config.clone(),
                observed_a.clone(),
            ),
            profile_outer_loop_with_48khz_input(
                &handle,
                "motu-out",
                receiver_b,
                runtime_config,
                observed_b.clone(),
            ),
        ],
        Duration::from_millis(16),
    );
    let expected_queued_samples = [
        (1_024, 1_536),
        (1_024, 1_024),
        (512, 1_024),
        (512, 512),
        (0, 512),
        (0, 0),
    ];
    let mut requested_sleeps = Vec::new();

    for (step, expected) in expected_queued_samples.into_iter().enumerate() {
        let result = scheduler.step_inner_with_sleeper(|duration| requested_sleeps.push(duration));

        assert_eq!(
            result,
            RecognitionLoopStep::Progressed,
            "step {} must make capture progress even when a 32 ms VAD frame is not ready",
            step + 1
        );
        assert_eq!(
            (
                queued_a.load(Ordering::Acquire),
                queued_b.load(Ordering::Acquire)
            ),
            expected,
            "the shared scheduler must release one actual capture packet per source in A/B FIFO round-robin order"
        );
    }

    assert!(
        requested_sleeps.is_empty(),
        "a ready source that consumed a native callback packet must not enter the scheduler idle sleep before its 32 ms VAD frame exists"
    );
    assert_eq!(
        observed_a.lock().unwrap().len(),
        1,
        "three 512-sample callbacks must produce exactly one 1536-sample VAD frame for source A"
    );
    assert_eq!(
        observed_b.lock().unwrap().len(),
        1,
        "three 512-sample callbacks must produce exactly one 1536-sample VAD frame for source B"
    );
    assert!(
        scheduler
            .sources
            .iter()
            .all(|source| source.pending_input.is_empty()),
        "draining both native callback bursts must release queue permits instead of approaching the two-second source overrun budget"
    );
}

#[test]
fn production_source_scheduler_queue_overrun_warns_and_keeps_both_sources_fifo_round_robin() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut scheduler = RecognitionSourceSchedulerLoop::from_sources(
        vec![
            FakeScheduledSource::new(
                "speaker-a",
                [10.0, 11.0],
                false,
                Some(SourceDiscontinuity::QueueOverrun {
                    epoch: 3,
                    dropped_samples: 512,
                }),
                events.clone(),
            ),
            FakeScheduledSource::new("speaker-b", [20.0, 21.0], false, None, events.clone()),
        ],
        Duration::ZERO,
    );

    for _ in 0..4 {
        assert_eq!(scheduler.step_inner(), RecognitionLoopStep::Progressed);
    }

    assert_eq!(scheduler.stopped, vec![false, false]);
    let events = events.lock().unwrap().clone();
    assert_eq!(
        events,
        vec![
            "speaker-a:collect".to_owned(),
            "speaker-b:collect".to_owned(),
            "speaker-a:process:10".to_owned(),
            "speaker-a:pending_drain".to_owned(),
            "speaker-b:pending_drain".to_owned(),
            "speaker-a:collect".to_owned(),
            "speaker-b:collect".to_owned(),
            "speaker-b:process:20".to_owned(),
            "speaker-a:pending_drain".to_owned(),
            "speaker-b:pending_drain".to_owned(),
            "speaker-a:collect".to_owned(),
            "speaker-b:collect".to_owned(),
            "speaker-a:process:11".to_owned(),
            "speaker-a:pending_drain".to_owned(),
            "speaker-b:pending_drain".to_owned(),
            "speaker-a:collect".to_owned(),
            "speaker-b:collect".to_owned(),
            "speaker-b:process:21".to_owned(),
            "speaker-a:pending_drain".to_owned(),
            "speaker-b:pending_drain".to_owned(),
        ],
        "QueueOverrun is a source-local warning: the same scheduling turn must still collect/process A, and following turns must retain A/B FIFO round-robin service"
    );
    assert!(
        events.iter().all(|event| !event.ends_with(":cancel")),
        "a QueueOverrun warning alone must not permanently stop either source"
    );
}

#[test]
fn production_source_scheduler_input_close_flushes_drains_finalizes_and_stops_only_that_source() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut scheduler = RecognitionSourceSchedulerLoop::from_sources(
        vec![
            FakeScheduledSource::new("speaker-a", [], true, None, events.clone()),
            FakeScheduledSource::new("speaker-b", [20.0], false, None, events.clone()),
        ],
        Duration::ZERO,
    );

    assert_eq!(scheduler.step_inner(), RecognitionLoopStep::Progressed);

    assert_eq!(scheduler.stopped, vec![true, false]);
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            "speaker-a:input_closed".to_owned(),
            "speaker-a:flush".to_owned(),
            "speaker-b:collect".to_owned(),
            "speaker-b:process:20".to_owned(),
            "speaker-a:pending_drain".to_owned(),
            "speaker-b:pending_drain".to_owned(),
            "speaker-a:finalize".to_owned(),
            "speaker-a:shutdown".to_owned(),
        ],
        "A input close must follow flush -> pending drain -> finalize -> shutdown while B remains scheduled"
    );
}
