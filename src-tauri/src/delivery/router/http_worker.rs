use super::{HttpDeliveryMetrics, TextEvent};
use crate::{config::HttpDeliveryProfileConfig, delivery::sinks::text_event_http};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, Condvar, Mutex},
    thread,
};

pub(super) struct HttpProfileWorker {
    shared: Arc<HttpProfileWorkerShared>,
    joins: Mutex<Vec<thread::JoinHandle<()>>>,
}

struct HttpProfileWorkerShared {
    profile: HttpDeliveryProfileConfig,
    capacity: usize,
    client: reqwest::blocking::Client,
    state: Mutex<HttpQueueState>,
    ready: Condvar,
    state_changed: Condvar,
    startup: Mutex<WorkerStartup>,
    startup_changed: Condvar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkerStartup {
    Pending,
    Started,
    Cancelled,
}

#[derive(Default)]
struct HttpQueueState {
    by_source: HashMap<parapper_stt_engine::SourceSessionKey, VecDeque<TextEvent>>,
    ready_sources: VecDeque<parapper_stt_engine::SourceSessionKey>,
    ready_set: HashSet<parapper_stt_engine::SourceSessionKey>,
    in_flight: HashSet<parapper_stt_engine::SourceSessionKey>,
    // Only normal text (queued or in flight) consumes bounded capacity.
    reserved: usize,
    metrics: HttpDeliveryMetrics,
    stopped: bool,
    active_workers: usize,
}

impl HttpProfileWorker {
    pub(super) fn spawn(
        profile: HttpDeliveryProfileConfig,
        capacity: usize,
    ) -> Result<Arc<Self>, String> {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .build()
            .map_err(|error| format!("building HTTP client: {error}"))?;
        let shared = Arc::new(HttpProfileWorkerShared {
            profile,
            capacity,
            client,
            state: Mutex::new(HttpQueueState::default()),
            ready: Condvar::new(),
            state_changed: Condvar::new(),
            startup: Mutex::new(WorkerStartup::Pending),
            startup_changed: Condvar::new(),
        });
        let mut joins: Vec<thread::JoinHandle<()>> = Vec::with_capacity(2);
        for worker_index in 0..2 {
            let running = Arc::clone(&shared);
            let join = match spawn_http_profile_thread(
                thread::Builder::new().name(format!(
                    "parapper-text-event-http-{}-{worker_index}",
                    shared.profile.id
                )),
                move || running.run(),
            ) {
                Ok(join) => join,
                Err(error) => {
                    shared.cancel_startup();
                    for join in joins {
                        let _ = join.join();
                    }
                    return Err(format!("spawning HTTP profile worker: {error}"));
                }
            };
            joins.push(join);
        }
        shared.start();
        Ok(Arc::new(Self {
            shared,
            joins: Mutex::new(joins),
        }))
    }

    pub(super) fn discard_queued_turn(
        &self,
        source: &parapper_stt_engine::SourceSessionKey,
        turn_id: u64,
    ) {
        let mut state = self
            .shared
            .state
            .lock()
            .expect("HTTP profile queue lock poisoned");
        if let Some(queue) = state.by_source.get_mut(source) {
            let before = queue.len();
            queue.retain(|queued| queued.source.turn_id != turn_id);
            let removed = before - queue.len();
            state.reserved = state.reserved.saturating_sub(removed);
        }
    }

    #[cfg(test)]
    pub(super) fn profile_id(&self) -> &str {
        &self.shared.profile.id
    }

    pub(super) fn try_enqueue(&self, event: TextEvent) -> Result<(), ()> {
        self.shared.try_enqueue(event)
    }

    #[cfg(test)]
    pub(super) fn metrics(&self) -> HttpDeliveryMetrics {
        self.shared.metrics()
    }

    #[cfg(test)]
    pub(super) fn wait_for_in_flight(&self, source: &parapper_stt_engine::SourceSessionKey) {
        self.shared.wait_for_in_flight(source);
    }

    #[cfg(test)]
    pub(super) fn wait_for_completed(&self, expected_total: u64) {
        self.shared.wait_for_completed(expected_total);
    }

    #[cfg(test)]
    pub(super) fn wait_for_active_workers(&self, expected_workers: usize) {
        self.shared.wait_for_active_workers(expected_workers);
    }
}

impl Drop for HttpProfileWorker {
    fn drop(&mut self) {
        self.shared.shutdown();
        let joins = self
            .joins
            .get_mut()
            .expect("HTTP profile joins lock poisoned");
        for join in joins.drain(..) {
            let _ = join.join();
        }
    }
}

impl HttpProfileWorkerShared {
    fn start(&self) {
        *self
            .startup
            .lock()
            .expect("HTTP profile startup lock poisoned") = WorkerStartup::Started;
        self.startup_changed.notify_all();
    }

    fn cancel_startup(&self) {
        *self
            .startup
            .lock()
            .expect("HTTP profile startup lock poisoned") = WorkerStartup::Cancelled;
        self.startup_changed.notify_all();
    }

    fn await_start(&self) -> bool {
        let mut startup = self
            .startup
            .lock()
            .expect("HTTP profile startup lock poisoned");
        while *startup == WorkerStartup::Pending {
            startup = self
                .startup_changed
                .wait(startup)
                .expect("HTTP profile startup lock poisoned");
        }
        *startup == WorkerStartup::Started
    }

    fn shutdown(&self) {
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        state.stopped = true;
        self.ready.notify_all();
        self.state_changed.notify_all();
    }

    fn try_enqueue(&self, event: TextEvent) -> Result<(), ()> {
        let source = event.source_session_key();
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        let empty_final = event.closes_without_text();
        if state.stopped || (!empty_final && state.reserved >= self.capacity) {
            state.metrics.queue_full = state.metrics.queue_full.saturating_add(1);
            return Err(());
        }
        // Empty final is deduplicated at ingress and never rejected for text capacity.
        // Keep it in the same source FIFO so receivers observe ingress order.
        state
            .by_source
            .entry(source.clone())
            .or_default()
            .push_back(event);
        if !empty_final {
            state.reserved += 1;
        }
        state.metrics.enqueued = state.metrics.enqueued.saturating_add(1);
        if !state.in_flight.contains(&source) && state.ready_set.insert(source.clone()) {
            state.ready_sources.push_back(source);
            self.ready.notify_one();
        }
        Ok(())
    }

    fn run(self: Arc<Self>) {
        if !self.await_start() {
            return;
        }
        self.mark_worker_started();
        let _active_worker = ActiveWorkerGuard { worker: &self };
        #[cfg(test)]
        let _live_worker = LiveHttpProfileWorkerGuard::enter();
        loop {
            let Some((source, event)) = self.take_next() else {
                return;
            };
            let result =
                text_event_http::send_text_event_v1(&self.client, &self.profile.url, &event);
            let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
            state.in_flight.remove(&source);
            if !event.closes_without_text() {
                state.reserved = state.reserved.saturating_sub(1);
            }
            match result {
                Ok(()) => state.metrics.sent = state.metrics.sent.saturating_add(1),
                Err(error) => {
                    state.metrics.failed = state.metrics.failed.saturating_add(1);
                    log::warn!(
                        "text_event_v1 profile {} failed for source {}: {error}",
                        self.profile.id,
                        source.source_id
                    );
                }
            }
            self.state_changed.notify_all();
            if state
                .by_source
                .get(&source)
                .is_some_and(|queue| !queue.is_empty())
                && state.ready_set.insert(source.clone())
            {
                state.ready_sources.push_back(source);
                self.ready.notify_one();
            }
        }
    }

    fn mark_worker_started(&self) {
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        state.active_workers += 1;
        self.state_changed.notify_all();
    }

    fn mark_worker_stopped(&self) {
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        state.active_workers = state.active_workers.saturating_sub(1);
        self.state_changed.notify_all();
    }

    fn take_next(&self) -> Option<(parapper_stt_engine::SourceSessionKey, TextEvent)> {
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        loop {
            if state.stopped {
                return None;
            }
            while let Some(source) = state.ready_sources.pop_front() {
                state.ready_set.remove(&source);
                if state.in_flight.contains(&source) {
                    continue;
                }
                let Some(queue) = state.by_source.get_mut(&source) else {
                    continue;
                };
                let Some(event) = queue.pop_front() else {
                    continue;
                };
                if queue.is_empty() {
                    state.by_source.remove(&source);
                }
                state.in_flight.insert(source.clone());
                self.state_changed.notify_all();
                return Some((source, event));
            }
            state = self
                .ready
                .wait(state)
                .expect("HTTP profile queue lock poisoned");
        }
    }

    #[cfg(test)]
    fn metrics(&self) -> HttpDeliveryMetrics {
        self.state
            .lock()
            .expect("HTTP profile queue lock poisoned")
            .metrics
    }

    #[cfg(test)]
    fn wait_for_in_flight(&self, source: &parapper_stt_engine::SourceSessionKey) {
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        while !state.in_flight.contains(source) {
            let (next, timeout) = self
                .state_changed
                .wait_timeout(state, std::time::Duration::from_secs(1))
                .expect("HTTP profile queue lock poisoned");
            assert!(
                !timeout.timed_out(),
                "HTTP profile worker never started source {source:?}"
            );
            state = next;
        }
    }

    #[cfg(test)]
    fn wait_for_completed(&self, expected_total: u64) {
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        while state.metrics.sent + state.metrics.failed < expected_total {
            let completed = state.metrics.sent + state.metrics.failed;
            let (next, timeout) = self
                .state_changed
                .wait_timeout(state, std::time::Duration::from_secs(1))
                .expect("HTTP profile queue lock poisoned");
            assert!(
                !timeout.timed_out(),
                "HTTP profile worker completed only {completed} of {expected_total} events",
            );
            state = next;
        }
    }

    #[cfg(test)]
    fn wait_for_active_workers(&self, expected_workers: usize) {
        let mut state = self.state.lock().expect("HTTP profile queue lock poisoned");
        while state.active_workers < expected_workers {
            let active = state.active_workers;
            let (next, timeout) = self
                .state_changed
                .wait_timeout(state, std::time::Duration::from_secs(1))
                .expect("HTTP profile queue lock poisoned");
            assert!(
                !timeout.timed_out(),
                "HTTP profile worker started only {active} of {expected_workers} threads"
            );
            state = next;
        }
    }
}

struct ActiveWorkerGuard<'a> {
    worker: &'a HttpProfileWorkerShared,
}

impl Drop for ActiveWorkerGuard<'_> {
    fn drop(&mut self) {
        self.worker.mark_worker_stopped();
    }
}

fn spawn_http_profile_thread(
    builder: thread::Builder,
    run: impl FnOnce() + Send + 'static,
) -> std::io::Result<thread::JoinHandle<()>> {
    #[cfg(test)]
    if FAIL_HTTP_PROFILE_THREAD_SPAWN_AFTER.with(|after| {
        let Some(remaining) = after.get() else {
            return false;
        };
        if remaining == 0 {
            after.set(None);
            true
        } else {
            after.set(Some(remaining - 1));
            false
        }
    }) {
        return Err(std::io::Error::other(
            "injected HTTP profile worker spawn failure",
        ));
    }
    builder.spawn(run)
}

#[cfg(test)]
thread_local! {
    static FAIL_HTTP_PROFILE_THREAD_SPAWN_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
static LIVE_HTTP_PROFILE_WORKERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(super) struct LiveHttpProfileWorkerGuard;

#[cfg(test)]
impl LiveHttpProfileWorkerGuard {
    fn enter() -> Self {
        LIVE_HTTP_PROFILE_WORKERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self
    }

    pub(super) fn count() -> usize {
        LIVE_HTTP_PROFILE_WORKERS.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[cfg(test)]
impl Drop for LiveHttpProfileWorkerGuard {
    fn drop(&mut self) {
        LIVE_HTTP_PROFILE_WORKERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
pub(super) fn fail_http_profile_thread_spawn_after(successful_spawns: usize) {
    FAIL_HTTP_PROFILE_THREAD_SPAWN_AFTER.with(|after| after.set(Some(successful_spawns)));
}
