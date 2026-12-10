use crate::{
    RecognitionSession, SegmentCloseReason, SegmentId, TurnId,
    runtime::PendingFinalization,
    take_next_output_sequence,
    transcription::{
        input::{AsrRequestEdgePadding, ensure_asr_request_edge_silence},
        route::{RecognitionRoute, configured_split_route},
        task::{
            AsrInFlight, AsrRequest, AsrRequestId, AsrTarget, AsrTaskKind, AudioRange,
            GlobalSampleIndex, TurnRevision, VadFrameIndex,
        },
    },
    turn::{RerecognitionPurpose, completion, namo, silence, timeout},
};

impl RecognitionSession {
    pub fn complete_turn_without_grammar(&mut self, turn_id: u64) {
        self.request_confirmation(PendingFinalization::new(turn_id));
    }

    fn finalize_turn_now(&mut self, turn_id: u64) {
        self.emit_turn_output_unchecked(turn_id, true);
        if self.turn_store.open_turn_id == Some(turn_id) {
            self.clear_open_turn();
        }
    }

    pub(crate) fn request_confirmation(&mut self, request: PendingFinalization) -> bool {
        if request.reason == crate::runtime::ConfirmationReason::Detector
            && self.turn_store.open_turn_id == Some(request.turn_id())
        {
            // A detector Complete closes the previous Continue boundary. Audio
            // already linked to this Turn still blocks below; independent roots do not.
            self.turn_store.open_turn_accepts_root_segment = false;
        }
        if self
            .pending
            .finalization
            .is_none_or(|pending| pending.turn_id() <= request.turn_id())
        {
            self.pending.finalization = Some(request);
        }
        self.process_pending_finalization_if_ready()
    }

    #[must_use]
    pub fn rerecognition_purpose_after_completion(&self) -> Option<RerecognitionPurpose> {
        completion::rerecognition_purpose(
            self.config.turn.detector,
            self.config.turn.rerecognize_full_on_complete,
        )
    }

    pub fn dispatch_rerecognition_for_turn_if_idle(
        &mut self,
        turn_id: u64,
        purpose: RerecognitionPurpose,
    ) -> bool {
        let queued_at = self
            .pending
            .finalization
            .filter(|pending| pending.turn_id() == turn_id)
            .map(|pending| pending.queued_at)
            .or_else(|| self.pending.turn_check.map(|pending| pending.queued_at))
            .unwrap_or_else(web_time::Instant::now);
        self.dispatch_rerecognition_for_turn_if_idle_since(turn_id, purpose, queued_at)
    }

    pub(crate) fn dispatch_rerecognition_for_turn_if_idle_since(
        &mut self,
        turn_id: u64,
        purpose: RerecognitionPurpose,
        queued_at: web_time::Instant,
    ) -> bool {
        if self.requests.in_flight_request.is_some() {
            return false;
        }
        let Some((
            draft_route,
            mut detected_language,
            mut audio,
            mut vad_results,
            first_segment_id,
            latest_segment_id,
        )) = self.turn_store.turns.get(&turn_id).and_then(|turn| {
            let draft = turn.draft();
            Some((
                draft.route?,
                draft.detected_language.clone(),
                draft.full_audio.clone(),
                draft.vad_results.clone(),
                draft.segment_ids.first().copied(),
                draft.latest_segment_id,
            ))
        })
        else {
            return false;
        };
        let route = configured_split_route(&self.config, AsrTaskKind::Rerecognition)
            .unwrap_or_else(|| {
                if draft_route.model().is_interim_only() {
                    RecognitionRoute::from_model(self.config.asr.model)
                } else {
                    draft_route
                }
            });
        if route != draft_route {
            detected_language = None;
        }
        if audio.is_empty() {
            return false;
        }
        let source_audio_len = audio.len();
        ensure_asr_request_edge_silence(
            self.config.segmentation.vad_interval_ms,
            &mut audio,
            &mut vad_results,
            AsrRequestEdgePadding::TrailingOnly,
        );
        let range = self
            .turn_store
            .frozen_timeout_ranges
            .get(&turn_id)
            .or_else(|| self.turn_store.audio_ranges.get(&turn_id))
            .copied()
            .unwrap_or_else(|| {
                AudioRange::new(
                    GlobalSampleIndex(0),
                    GlobalSampleIndex(source_audio_len as u64),
                )
            });
        let target = AsrTarget::new(
            TurnId(turn_id),
            TurnRevision(*self.turn_store.revisions.get(&turn_id).unwrap_or(&0)),
            range,
            first_segment_id.map(SegmentId),
            latest_segment_id.map(SegmentId),
        )
        .with_source_session(self.source_session().clone());
        let request = AsrRequest {
            request_id: AsrRequestId(self.take_next_request_id()),
            kind: AsrTaskKind::Rerecognition,
            target,
            route,
            detected_language,
            audio,
            vad_results,
            source_audio: Vec::new(),
            source_vad_results: Vec::new(),
            close_reason: None,
            queued_at,
            created_at_frame: VadFrameIndex(self.counters.next_vad_frame_index),
        };
        let in_flight = AsrInFlight::from(&request);
        if !self.io.asr_runner.submit(request.clone()) {
            log::warn!(
                "Dropping rerecognition ASR request after submit failure: request_id={:?} turn_id={turn_id}",
                request.request_id,
            );
            return false;
        }
        self.requests.in_flight_request = Some(request);
        self.requests.pending_rerecognition_purpose = Some(purpose);
        self.requests.last_dispatched = Some(in_flight);
        true
    }

    pub fn complete_or_continue_turn_with_namo(&mut self, turn_id: u64) {
        match namo::action(self.namo_final_decision(turn_id)) {
            namo::Action::Complete => {
                self.complete_turn_without_grammar(turn_id);
            }
            namo::Action::Continue { emit_interim } => {
                self.keep_turn_open(turn_id, emit_interim);
            }
        }
    }

    fn namo_final_decision(&mut self, turn_id: u64) -> bool {
        let Some(text) = self
            .turn_store
            .turns
            .get(&turn_id)
            .map(|turn| turn.draft().combined_text.clone())
        else {
            return false;
        };
        self.namo_final_decision_for_text(turn_id, &text)
    }

    pub fn namo_final_decision_for_text(&mut self, turn_id: u64, text: &str) -> bool {
        let text = text.trim();
        if text.is_empty() {
            return false;
        }
        let Some(route) = self
            .turn_store
            .turns
            .get(&turn_id)
            .and_then(|turn| turn.draft().route)
        else {
            return false;
        };
        self.io
            .turn_decision_runner
            .decide(route, text, self.config.turn.namo_context_max_tokens)
            .is_ok_and(|decision| {
                decision.is_end_of_turn
                    && decision.confidence >= self.config.turn.namo_confidence_threshold
            })
    }

    pub fn keep_turn_open(&mut self, turn_id: u64, emit_interim: bool) {
        if self.turn_store.frozen_timeout_ranges.contains_key(&turn_id) {
            self.complete_turn_without_grammar(turn_id);
            return;
        }
        self.turn_store.open_turn_id = Some(turn_id);
        self.turn_store.open_turn_accepts_root_segment = true;
        self.reset_open_turn_timeout_origin();
        if emit_interim && self.config.turn.interim_result_enabled {
            self.emit_turn_output(turn_id, false);
        }
    }

    pub fn finalize_timeout_turn_after_rerecognition(&mut self, turn_id: u64) {
        self.request_confirmation(PendingFinalization::new(turn_id));
    }

    pub fn clear_open_turn(&mut self) {
        self.turn_store.open_turn_id = None;
        self.turn_store.open_turn_accepts_root_segment = false;
        self.activity.open_turn_since_tick = None;
    }

    fn reset_open_turn_timeout_origin(&mut self) {
        self.activity.open_turn_activity_epoch = self.activity.segment_activity_epoch;
        self.activity.open_turn_since_tick = Some(self.counters.next_runtime_tick);
    }

    pub fn handle_turn_check_silence_reached(&mut self, previous_segment_id: u64) -> bool {
        let open_turn_id = self.turn_store.open_turn_id;
        let turn = open_turn_id.and_then(|turn_id| self.turn_store.turns.get(&turn_id));
        let open_turn = match (open_turn_id, turn) {
            (None, _) => silence::OpenTurn::None,
            (Some(_), None) => silence::OpenTurn::Missing,
            (Some(turn_id), Some(turn)) => silence::OpenTurn::Present {
                turn_id,
                latest_segment_id: turn.draft().latest_segment_id,
            },
        };
        let action = silence::action(silence::Input {
            open_turn,
            previous_segment_id,
            asr_state: silence::asr_state(self.requests.in_flight_request.is_some()),
            pending_interim: silence::pending_interim(
                self.can_promote_pending_interim_to_completion(previous_segment_id),
            ),
            completion_strategy: silence::completion_strategy(
                self.config.turn.detector,
                self.config.turn.rerecognize_full_on_complete,
            ),
        });
        match action {
            silence::Action::WaitForBusyAsr => false,
            silence::Action::Ignore => true,
            silence::Action::PromotePendingInterim => {
                self.promote_pending_interim_to_completion_for_turn_check(previous_segment_id)
            }
            silence::Action::RefreshRouteThenDispatchRerecognition { turn_id, purpose } => {
                self.refresh_turn_route_with_sli(turn_id);
                if self.dispatch_rerecognition_for_turn_if_idle(turn_id, purpose) {
                    true
                } else {
                    self.finalize_empty_turn(turn_id, crate::EmptyFinalReason::SubmissionFailed);
                    true
                }
            }
            silence::Action::CompleteWithoutGrammar { turn_id } => {
                self.complete_turn_without_grammar(turn_id);
                true
            }
        }
    }

    fn can_promote_pending_interim_to_completion(&self, previous_segment_id: u64) -> bool {
        self.promotable_pending_interim_index(previous_segment_id)
            .is_some()
    }

    fn promote_pending_interim_to_completion_for_turn_check(
        &mut self,
        previous_segment_id: u64,
    ) -> bool {
        let Some(index) = self.promotable_pending_interim_index(previous_segment_id) else {
            return false;
        };
        for _ in 0..index {
            self.pending.asr_segments.pop_front();
        }

        let Some(segment) = self.pending.asr_segments.front_mut() else {
            return false;
        };
        segment.reason = SegmentCloseReason::EndSilenceReached;
        segment.queued_at = self
            .pending
            .turn_check
            .map_or_else(web_time::Instant::now, |pending| pending.queued_at);
        self.dispatch_next_asr_request_if_idle();
        self.requests.in_flight_request.is_some()
    }

    fn promotable_pending_interim_index(&self, previous_segment_id: u64) -> Option<usize> {
        let candidate_index = self.pending.asr_segments.iter().position(|segment| {
            segment.reason == SegmentCloseReason::InterimResultSilenceReached
                && segment.last_segment_id().0 == previous_segment_id
        })?;
        let candidate = self.pending.asr_segments.get(candidate_index)?;
        let preceding_segments_are_covered = self
            .pending
            .asr_segments
            .iter()
            .take(candidate_index)
            .all(|segment| {
                segment.kind() == AsrTaskKind::InterimDisplay
                    && segment.first_segment_id() == candidate.first_segment_id()
                    && candidate.range.contains(segment.range)
            });
        preceding_segments_are_covered.then_some(candidate_index)
    }

    pub fn emit_stale_turn_finals(&mut self, before_turn_id: u64) {
        let mut stale_turn_ids = self
            .turn_store
            .turns
            .keys()
            .copied()
            .filter(|turn_id| *turn_id < before_turn_id)
            .collect::<Vec<_>>();
        stale_turn_ids.extend(
            self.turn_store
                .audio_ranges
                .keys()
                .copied()
                .filter(|turn_id| {
                    *turn_id < before_turn_id && !self.turn_store.turns.contains_key(turn_id)
                }),
        );
        stale_turn_ids.sort_unstable();
        stale_turn_ids.dedup();

        for turn_id in stale_turn_ids {
            if self.turn_store.turns.contains_key(&turn_id) {
                self.emit_turn_output(turn_id, true);
            } else {
                self.finalize_turn_audio_range(turn_id);
            }
        }
    }

    pub fn emit_turn_output(&mut self, turn_id: u64, is_final: bool) {
        if is_final {
            self.complete_turn_without_grammar(turn_id);
        } else {
            self.emit_turn_output_unchecked(turn_id, false);
        }
    }

    fn emit_turn_output_unchecked(&mut self, turn_id: u64, is_final: bool) {
        let Some(turn) = self.turn_store.turns.get(&turn_id) else {
            if is_final {
                self.finalize_turn_audio_range(turn_id);
            }
            return;
        };
        let draft = turn.draft();
        if draft.combined_text.is_empty() {
            if is_final {
                self.cleanup_final_turn_state(turn_id);
            }
            return;
        }
        let route = draft
            .route
            .unwrap_or_else(|| RecognitionRoute::from_model(self.config.asr.model));
        if is_final {
            let output_sequence =
                take_next_output_sequence(&mut self.counters.next_output_sequence);
            self.finalize_turn_audio_range(turn_id);
            self.turn_store.closed_turns.insert(turn_id);
            self.turn_store.streaming_interim_ranges.remove(&turn_id);
            let Some(turn) = self.turn_store.turns.remove(&turn_id) else {
                return;
            };
            let Some(confirmed) = turn.into_draft().confirm_for_source(
                self.source_identity(),
                self.counters.turn_session_id,
                turn_id,
                output_sequence,
                route,
            ) else {
                return;
            };
            *self.turn_store.revisions.entry(turn_id).or_insert(0) += 1;
            self.io.output_sink.emit(confirmed.into_output());
            return;
        }

        // Only emit an interim when the turn text changed since the last emitted interim;
        // skip without consuming an output sequence when it is unchanged.
        if draft.last_emitted_interim_text.as_deref() == Some(draft.combined_text.as_str()) {
            return;
        }
        let combined_text = draft.combined_text.clone();
        let output_sequence = take_next_output_sequence(&mut self.counters.next_output_sequence);
        let Some(output) = draft.interim_output_for_source(
            self.source_identity(),
            self.counters.turn_session_id,
            turn_id,
            output_sequence,
            route,
        ) else {
            return;
        };
        if let Some(turn) = self.turn_store.turns.get_mut(&turn_id) {
            turn.draft_mut().last_emitted_interim_text = Some(combined_text);
        }
        self.io.output_sink.emit(output);
    }

    // Preserve the existing final contract even when authoritative ASR has no text.
    // Keep the reason in logs only; never promote the draft or invent a new Turn.
    pub(crate) fn finalize_empty_turn(&mut self, turn_id: u64, reason: crate::EmptyFinalReason) {
        if self.turn_store.closed_turns.contains(&turn_id) {
            return;
        }
        let Some(turn) = self.turn_store.turns.get(&turn_id) else {
            return;
        };
        let draft = turn.draft();
        let route = draft
            .route
            .unwrap_or_else(|| RecognitionRoute::from_model(self.config.asr.model));
        let source = draft.source_meta_for_source(
            self.source_identity(),
            self.counters.turn_session_id,
            turn_id,
            self.counters.next_output_sequence,
        );
        let meta = crate::RecognizedTextMeta::replace_turn(draft.event_id.clone(), source, true);
        let output = crate::RecognizedTextOutput::from_route(
            draft.full_audio.clone(),
            String::new(),
            route,
            draft.detected_language.clone(),
            meta,
            draft.processing_millis,
        );
        take_next_output_sequence(&mut self.counters.next_output_sequence);
        let source_session = self.source_session().clone();
        self.pending.asr_segments.retain(|segment| {
            self.turn_store
                .resolve_candidate(&source_session, Some(segment.first_segment_id()))
                != Some(TurnId(turn_id))
        });
        if self
            .pending
            .finalization
            .is_some_and(|pending| pending.turn_id() == turn_id)
        {
            self.pending.finalization = None;
        }
        if self.turn_store.open_turn_id == Some(turn_id) {
            self.pending.turn_check = None;
            self.clear_open_turn();
        }
        self.cleanup_final_turn_state(turn_id);
        *self.turn_store.revisions.entry(turn_id).or_insert(0) += 1;
        log::info!(
            "Turn finalized with empty text source={source_session:?} turn={turn_id} reason={reason:?}"
        );
        self.io.output_sink.emit(output);
    }

    fn cleanup_final_turn_state(&mut self, turn_id: u64) {
        self.turn_store.closed_turns.insert(turn_id);
        self.turn_store.streaming_interim_ranges.remove(&turn_id);
        self.finalize_turn_audio_range(turn_id);
        self.turn_store.turns.remove(&turn_id);
    }

    fn finalize_turn_audio_range(&mut self, turn_id: u64) {
        self.turn_store.frozen_timeout_ranges.remove(&turn_id);
        if let Some(range) = self.turn_store.audio_ranges.remove(&turn_id) {
            self.turn_store.confirmed_until_sample =
                self.turn_store.confirmed_until_sample.max(range.end_sample);
        }
    }

    pub fn handle_open_turn_timeout(&mut self) -> bool {
        let action = timeout::action(timeout::Input {
            open_turn_id: self.turn_store.open_turn_id,
            open_turn_activity_epoch: self.activity.open_turn_activity_epoch,
            segment_activity_epoch: self.activity.segment_activity_epoch,
            open_turn_since_tick: self.activity.open_turn_since_tick,
            next_runtime_tick: self.counters.next_runtime_tick,
            timeout_ticks: self.timeout_ticks(),
        });
        let turn_id = match action {
            timeout::Action::NoOpenTurn | timeout::Action::Waiting => return false,
            timeout::Action::ResetTimeoutOrigin => {
                self.reset_open_turn_timeout_origin();
                return false;
            }
            timeout::Action::Timeout { turn_id } => turn_id,
        };
        let mut request = PendingFinalization::new(turn_id);
        request.reason = crate::runtime::ConfirmationReason::Timeout;
        request.needs_asr = self.rerecognition_purpose_after_completion().is_some();
        // Seal membership now, including already queued audio of the continuing Turn.
        // New roots arriving while the worker is busy must not join this Turn.
        let source = self.source_session().clone();
        let accepts_roots = self.turn_store.open_turn_accepts_root_segment;
        let mut range = self.turn_store.audio_ranges.get(&turn_id).copied();
        let candidates = self
            .pending
            .asr_segments
            .iter()
            .map(|segment| {
                let segment_id = Some(segment.first_segment_id());
                (
                    segment_id,
                    segment.range,
                    self.turn_store.resolve_candidate(&source, segment_id),
                )
            })
            .chain(self.requests.in_flight_request.iter().map(|request| {
                (
                    request.target.first_segment_id,
                    request.target.range,
                    self.turn_store.resolve_target(&request.target),
                )
            }))
            .collect::<Vec<_>>();
        for (segment_id, candidate_range, owner) in candidates {
            if owner == Some(TurnId(turn_id)) || (owner.is_none() && accepts_roots) {
                self.turn_store
                    .pending_new_turns
                    .insert((source.clone(), segment_id), turn_id);
                range = Some(range.map_or(candidate_range, |range| range.merge(candidate_range)));
            }
        }
        if let Some(range) = range {
            self.turn_store.frozen_timeout_ranges.insert(turn_id, range);
            log::debug!(
                "Timeout audio boundary frozen source={source:?} turn={turn_id} range={range:?}"
            );
        }
        self.clear_open_turn();
        self.request_confirmation(request)
    }

    #[must_use]
    pub fn timeout_ticks(&self) -> u64 {
        timeout::ticks(
            self.config.segmentation.vad_interval_ms,
            self.config.turn.check_silence_ms,
        )
    }
}

impl RecognitionSession {
    pub fn process_pending_finalization_if_ready(&mut self) -> bool {
        let Some(action) = self.pending.finalization else {
            return false;
        };
        if self.finalization_is_blocked(action.turn_id()) {
            return false;
        }
        let mut ids: Vec<_> = self
            .turn_store
            .turns
            .keys()
            .copied()
            .filter(|id| *id <= action.turn_id())
            .collect();
        ids.sort_unstable();
        for turn_id in ids {
            let interim_only = self.turn_store.turns[&turn_id]
                .draft()
                .route
                .is_some_and(|route| route.model().is_interim_only());
            if interim_only || (turn_id == action.turn_id() && action.needs_asr) {
                if self.requests.in_flight_request.is_some() {
                    return false;
                }
                self.refresh_turn_route_with_sli(turn_id);
                log::debug!(
                    "Confirmation ASR requested source={:?} turn={turn_id} reason={:?}",
                    self.source_session(),
                    action.reason
                );
                if !self.dispatch_rerecognition_for_turn_if_idle(
                    turn_id,
                    RerecognitionPurpose::TimeoutFinal,
                ) {
                    self.finalize_empty_turn(turn_id, crate::EmptyFinalReason::SubmissionFailed);
                }
                return true;
            }
            self.finalize_turn_now(turn_id);
        }
        self.pending.finalization = None;
        true
    }

    fn finalization_is_blocked(&self, turn_id: u64) -> bool {
        let unresolved_blocks =
            |range: crate::transcription::task::AudioRange, mut previous: Option<u64>| {
                // Follow the actual segment chain: the continuation of an unassigned
                // next root belongs with that root, not automatically with this Turn.
                for _ in 0..=self.pending.asr_segments.len() {
                    let Some(segment_id) = previous else {
                        return (self.turn_store.open_turn_accepts_root_segment
                            && self.turn_store.open_turn_id.is_some_and(|id| id <= turn_id))
                            || self.turn_store.audio_ranges.get(&turn_id).is_none_or(
                                |turn_range| range.end_sample <= turn_range.end_sample,
                            );
                    };
                    if let Some(id) = self
                        .turn_store
                        .resolve_candidate(self.source_session(), Some(SegmentId(segment_id)))
                    {
                        return id.0 <= turn_id;
                    }
                    let Some(parent) = self
                        .pending
                        .asr_segments
                        .iter()
                        .find(|segment| segment.segment_id == segment_id)
                    else {
                        return true;
                    };
                    previous = parent.previous_segment_id;
                }
                true
            };
        self.requests
            .in_flight_request
            .as_ref()
            .is_some_and(|request| {
                self.turn_store.resolve_target(&request.target).map_or_else(
                    || unresolved_blocks(request.target.range, None),
                    |id| id.0 <= turn_id,
                )
            })
            || self.pending.asr_segments.iter().any(|segment| {
                self.turn_store
                    .resolve_candidate(self.source_session(), Some(segment.first_segment_id()))
                    .map_or_else(
                        || unresolved_blocks(segment.range, segment.previous_segment_id),
                        |id| id.0 <= turn_id,
                    )
            })
    }
}
