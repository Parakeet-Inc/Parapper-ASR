use parapper_stt_engine::{
    SourceSessionKey,
    transcription::task::{AsrRequest, AsrResult},
};
use std::{
    collections::{HashMap, VecDeque},
    sync::mpsc::Sender,
    time::{Duration, Instant},
};

pub(super) struct PendingAsrRequest {
    pub(super) request: Box<AsrRequest>,
    pub(super) destination: Option<Sender<AsrResult>>,
    pub(super) cancelled: bool,
    enqueue_sequence: u64,
    pub(super) started_at: Option<Instant>,
    pub(super) processing_time: Duration,
}

/// Prioritize cancellation acknowledgements, then completion work in occurrence
/// order across all sources/models. Interim work rotates models and sources.
/// Completion requests remain separate; the source planner owns audio coalescing.
#[derive(Default)]
pub(super) struct PendingAsrRequests {
    next_sequence: u64,
    queues: HashMap<
        (parapper_stt_engine::AsrModelConfig, SourceSessionKey),
        VecDeque<PendingAsrRequest>,
    >,
    ready_models: VecDeque<parapper_stt_engine::AsrModelConfig>,
    ready_sources: HashMap<parapper_stt_engine::AsrModelConfig, VecDeque<SourceSessionKey>>,
}

impl PendingAsrRequests {
    pub(super) fn is_empty(&self) -> bool {
        self.ready_models.is_empty()
    }

    pub(super) fn push(
        &mut self,
        request: Box<AsrRequest>,
        destination: Option<Sender<AsrResult>>,
    ) {
        let pending = PendingAsrRequest {
            request,
            destination,
            cancelled: false,
            enqueue_sequence: self.next_sequence,
            started_at: None,
            processing_time: Duration::ZERO,
        };
        self.next_sequence = self
            .next_sequence
            .checked_add(1)
            .expect("ASR queue sequence exhausted");
        self.enqueue(pending, false);
    }

    pub(super) fn enqueue(&mut self, pending: PendingAsrRequest, resuming: bool) {
        let model = pending.request.route.model_config();
        let source = pending.request.target.source_session.clone();
        let key = (model, source.clone());
        let queue = self.queues.entry(key).or_default();
        let was_empty = queue.is_empty();
        // A yielded request keeps ownership of its stream until it finishes.
        if resuming {
            queue.push_front(pending);
        } else {
            queue.push_back(pending);
        }
        if was_empty {
            let sources = self.ready_sources.entry(model).or_default();
            if sources.is_empty() {
                self.ready_models.push_back(model);
            }
            sources.push_back(source);
        }
    }

    pub(super) fn pop(&mut self) -> Option<PendingAsrRequest> {
        let priority = self
            .queues
            .iter()
            .flat_map(|(key, queue)| {
                queue
                    .iter()
                    .enumerate()
                    .filter_map(move |(index, pending)| {
                        let completion = pending.request.kind !=
                    parapper_stt_engine::transcription::task::AsrTaskKind::InterimDisplay;
                        let order = (
                            !pending.cancelled,
                            pending.request.queued_at,
                            pending.enqueue_sequence,
                        );
                        (pending.cancelled || completion).then_some((key.clone(), index, order))
                    })
            })
            .min_by_key(|(_, _, order)| *order);
        if let Some((key, index, _)) = priority {
            let request = self.queues.get_mut(&key)?.remove(index)?;
            if self.queues.get(&key).is_some_and(VecDeque::is_empty) {
                self.queues.remove(&key);
                if let Some(sources) = self.ready_sources.get_mut(&key.0) {
                    sources.retain(|source| source != &key.1);
                    if sources.is_empty() {
                        self.ready_sources.remove(&key.0);
                        self.ready_models.retain(|model| model != &key.0);
                    }
                }
            }
            return Some(request);
        }
        let model = self.ready_models.pop_front()?;
        let source = self.ready_sources.get_mut(&model)?.pop_front()?;
        let key = (model, source.clone());
        let request = self.queues.get_mut(&key)?.pop_front()?;
        let has_more = self.queues.get(&key).is_some_and(|queue| !queue.is_empty());
        if has_more {
            self.ready_sources.get_mut(&model)?.push_back(source);
        } else {
            self.queues.remove(&key);
        }
        if self
            .ready_sources
            .get(&model)
            .is_none_or(VecDeque::is_empty)
        {
            self.ready_sources.remove(&model);
        } else {
            self.ready_models.push_back(model);
        }
        Some(request)
    }

    pub(super) fn cancel_interim(&mut self, source: Option<&SourceSessionKey>) {
        // Keep the accepted request envelope and destination until its cancellation
        // is delivered. Dropping it would strand the driver's in-flight request.
        for ((_, queued_source), queue) in &mut self.queues {
            if source.is_some_and(|source| source != queued_source) {
                continue;
            }
            for pending in queue {
                if pending.request.kind
                    == parapper_stt_engine::transcription::task::AsrTaskKind::InterimDisplay
                {
                    pending.cancelled = true;
                }
            }
        }
    }
}
