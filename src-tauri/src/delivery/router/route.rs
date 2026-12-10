use super::{http_worker::HttpProfileWorker, text_event::TextEvent};
use crate::config::{HttpArtifactKind, HttpDeliveryProfileConfig, NeoSendTiming};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DeliveryRouteFailure {
    QueueFull {
        profile_id: String,
        source: parapper_stt_engine::SourceSessionKey,
    },
    WorkerUnavailable {
        profile_id: String,
        message: String,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HttpDeliveryMetrics {
    pub(crate) enqueued: u64,
    pub(crate) queue_full: u64,
    pub(crate) sent: u64,
    pub(crate) failed: u64,
}

pub(crate) struct TextEventDeliveryRouter {
    capacity_per_profile: usize,
    cancelled_turns: Mutex<HashSet<(parapper_stt_engine::SourceSessionKey, u64)>>,
    profiles: Mutex<HashMap<HttpProfileWorkerKey, Arc<HttpProfileWorker>>>,
}

/// The definition, rather than the profile ID, identifies a live worker. A
/// source-start snapshot can therefore drain through its original URL after a
/// later config save reuses the same profile ID for a different endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct HttpProfileWorkerKey {
    id: String,
    url: String,
    payload_format: String,
    artifact_kinds: Vec<HttpArtifactKind>,
    send_timing: String,
}

impl From<&HttpDeliveryProfileConfig> for HttpProfileWorkerKey {
    fn from(profile: &HttpDeliveryProfileConfig) -> Self {
        Self {
            id: profile.id.clone(),
            url: profile.url.clone(),
            payload_format: format!("{:?}", profile.payload_format),
            artifact_kinds: profile.artifact_kinds.clone(),
            send_timing: format!("{:?}", profile.send_timing),
        }
    }
}

impl TextEventDeliveryRouter {
    #[must_use]
    pub(crate) fn new(capacity_per_profile: usize) -> Self {
        Self {
            capacity_per_profile: capacity_per_profile.max(1),
            cancelled_turns: Mutex::new(HashSet::new()),
            profiles: Mutex::new(HashMap::new()),
        }
    }

    /// Enqueues matching HTTP consumers without doing network I/O. Each
    /// profile bounds normal text reservations independently of cancellation control.
    /// Both retain source FIFO order; a failure cannot trigger a fallback to another profile.
    #[must_use]
    pub(crate) fn try_enqueue(&self, event: &TextEvent) -> Vec<DeliveryRouteFailure> {
        // Serialize control messages with ingress so no late translation can
        // slip back into a queue between its removal and the tombstone update.
        let mut cancelled = self
            .cancelled_turns
            .lock()
            .expect("HTTP cancellation lock poisoned");
        let key = (event.source_session_key(), event.source.turn_id);
        if cancelled.contains(&key) {
            return Vec::new();
        }
        if event.closes_without_text() {
            cancelled.insert(key.clone());
            for worker in self
                .profiles
                .lock()
                .expect("HTTP profile workers lock poisoned")
                .values()
            {
                worker.discard_queued_turn(&key.0, key.1);
            }
        }
        let mut failures = Vec::new();
        for profile in event.route.http_profiles.clone() {
            if !profile_matches(&profile, event) {
                continue;
            }
            let worker_key = HttpProfileWorkerKey::from(&profile);
            let worker = {
                let mut workers = self
                    .profiles
                    .lock()
                    .expect("HTTP profile workers lock poisoned");
                if let Some(worker) = workers.get(&worker_key) {
                    Arc::clone(worker)
                } else {
                    let worker = match HttpProfileWorker::spawn(
                        profile.clone(),
                        self.capacity_per_profile,
                    ) {
                        Ok(worker) => worker,
                        Err(message) => {
                            failures.push(DeliveryRouteFailure::WorkerUnavailable {
                                profile_id: profile.id.clone(),
                                message,
                            });
                            continue;
                        }
                    };
                    workers.insert(worker_key, Arc::clone(&worker));
                    worker
                }
            };
            if worker.try_enqueue(event.clone()).is_err() {
                failures.push(DeliveryRouteFailure::QueueFull {
                    profile_id: profile.id,
                    source: event.source_session_key(),
                });
            }
        }
        failures
    }

    #[cfg(test)]
    pub(crate) fn metrics(&self, profile_id: &str) -> Option<HttpDeliveryMetrics> {
        self.profiles
            .lock()
            .expect("HTTP profile workers lock poisoned")
            .values()
            .find(|worker| worker.profile_id() == profile_id)
            .map(|worker| worker.metrics())
    }

    #[cfg(test)]
    pub(super) fn wait_for_profile_in_flight(
        &self,
        profile: &HttpDeliveryProfileConfig,
        source: &parapper_stt_engine::SourceSessionKey,
    ) {
        let worker = self
            .profiles
            .lock()
            .expect("HTTP profile workers lock poisoned")
            .get(&HttpProfileWorkerKey::from(profile))
            .cloned()
            .expect("matching HTTP profile worker");
        worker.wait_for_in_flight(source);
    }

    #[cfg(test)]
    pub(super) fn wait_for_profile_completed(
        &self,
        profile: &HttpDeliveryProfileConfig,
        expected_total: u64,
    ) {
        let worker = self
            .profiles
            .lock()
            .expect("HTTP profile workers lock poisoned")
            .get(&HttpProfileWorkerKey::from(profile))
            .cloned()
            .expect("matching HTTP profile worker");
        worker.wait_for_completed(expected_total);
    }

    #[cfg(test)]
    pub(super) fn wait_for_profile_workers(
        &self,
        profile: &HttpDeliveryProfileConfig,
        expected_workers: usize,
    ) {
        let worker = self
            .profiles
            .lock()
            .expect("HTTP profile workers lock poisoned")
            .get(&HttpProfileWorkerKey::from(profile))
            .cloned()
            .expect("matching HTTP profile worker");
        worker.wait_for_active_workers(expected_workers);
    }
}

pub(crate) fn enqueue_text_event(event: &TextEvent) -> Vec<super::DeliveryRouteFailure> {
    static ROUTER: OnceLock<super::TextEventDeliveryRouter> = OnceLock::new();
    ROUTER
        .get_or_init(|| TextEventDeliveryRouter::new(64))
        .try_enqueue(event)
}

fn profile_matches(profile: &HttpDeliveryProfileConfig, event: &TextEvent) -> bool {
    matches!(
        profile.payload_format,
        crate::config::HttpPayloadFormat::TextEventV1
    ) && profile.artifact_kinds.contains(&event.artifact_kind())
        && (matches!(profile.send_timing, NeoSendTiming::Interim) || event.is_final())
}
