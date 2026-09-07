use crate::{
    RecognitionSession, SegmentCloseReason,
    transcription::task::{AsrRequest, AsrTaskKind, AudioRange, GlobalSampleIndex},
    turn::Turn,
    turn_event_id,
};
use parapper_models::{asr::AsrTranscript, vad::VadResult};

impl RecognitionSession {
    pub fn apply_segment_transcript(
        &mut self,
        request: &AsrRequest,
        transcript: AsrTranscript,
        elapsed_millis: u128,
    ) -> u64 {
        let turn_id = match self.turn_store.resolve_target(&request.target) {
            None => {
                let correlation = (
                    request.target.source_session.clone(),
                    request.target.first_segment_id,
                );
                {
                    // A request may have been built while a prior turn is still
                    // present/finalizing. Skip those source-local ids without
                    // treating the skipped values as request-time reservations.
                    let mut turn_id = self.counters.next_turn_id;
                    while self.turn_store.turns.contains_key(&turn_id)
                        || self.turn_store.closed_turns.contains(&turn_id)
                    {
                        turn_id = turn_id.saturating_add(1);
                    }
                    self.counters.next_turn_id = turn_id.saturating_add(1);
                    self.turn_store
                        .pending_new_turns
                        .insert(correlation, turn_id);
                    turn_id
                }
            }
            Some(turn_id) => {
                self.counters.next_turn_id =
                    self.counters.next_turn_id.max(turn_id.0.saturating_add(1));
                turn_id.0
            }
        };
        let completion_replaces_streaming_interim =
            self.completion_replaces_streaming_interim(turn_id, request);
        let streaming_interim_overlap_offset = (!completion_replaces_streaming_interim)
            .then(|| self.streaming_interim_completion_source_overlap_offset(turn_id, request))
            .flatten();
        let completion_is_duplicate_tail = streaming_interim_overlap_offset.is_some_and(|offset| {
            !vad_has_speech_after_sample(
                request.source_audio.len(),
                &request.source_vad_results,
                offset,
            )
        });
        self.merge_turn_audio_range(turn_id, request.target.range);
        if completion_is_duplicate_tail {
            return turn_id;
        }
        self.apply_transcript_to_turn_draft(
            turn_id,
            request,
            transcript,
            elapsed_millis,
            streaming_interim_overlap_offset,
            completion_replaces_streaming_interim,
        );
        if request.close_reason == Some(SegmentCloseReason::InterimChunkReached) {
            self.turn_store
                .streaming_interim_ranges
                .entry(turn_id)
                .and_modify(|range| *range = range.merge(request.target.range))
                .or_insert(request.target.range);
        } else if completion_replaces_streaming_interim {
            self.turn_store.streaming_interim_ranges.remove(&turn_id);
        }
        self.turn_store.last_recognition_route = Some(request.route);
        turn_id
    }

    fn apply_transcript_to_turn_draft(
        &mut self,
        turn_id: u64,
        request: &AsrRequest,
        transcript: AsrTranscript,
        elapsed_millis: u128,
        overlap_offset: Option<usize>,
        replaces_streaming_interim: bool,
    ) {
        let revision = *self.turn_store.revisions.entry(turn_id).or_insert(0);
        let turn = self.turn_store.turns.entry(turn_id).or_insert_with(|| {
            Turn::new(
                turn_event_id(self.counters.turn_session_id, turn_id, revision),
                revision,
            )
        });
        let draft = turn.draft_mut();
        draft.set_detected_language(request.detected_language.clone());
        let segment_id = request.target.last_segment_id.map_or_else(
            || request.target.first_segment_id.map_or(turn_id, |id| id.0),
            |id| id.0,
        );
        let previous_segment_id = request
            .target
            .first_segment_id
            .and_then(|id| (Some(id) != request.target.last_segment_id).then_some(id.0));
        let latest_segment_audio_is_prefix = || {
            let Some(latest_audio_len) = draft.segment_audio_lens.last().copied() else {
                return false;
            };
            if latest_audio_len > request.source_audio.len()
                || latest_audio_len > draft.full_audio.len()
            {
                return false;
            }
            let latest_start = draft.full_audio.len() - latest_audio_len;
            draft.full_audio[latest_start..]
                .iter()
                .zip(request.source_audio.iter())
                .take(latest_audio_len)
                .all(|(left, right)| left.to_bits() == right.to_bits())
        };
        let replace_latest = draft.latest_segment_id == Some(segment_id)
            && (request.close_reason == Some(SegmentCloseReason::InterimChunkReached)
                || (request.kind == AsrTaskKind::CompletionCheck
                    && latest_segment_audio_is_prefix()))
            || replaces_streaming_interim;
        if replace_latest {
            draft.replace_latest_recognized_segment(
                segment_id,
                previous_segment_id,
                &request.source_audio,
                &request.source_vad_results,
                request.route,
                transcript.text,
                elapsed_millis,
            );
            return;
        }
        let append_start = overlap_offset.unwrap_or(0);
        let append_vad = if append_start == 0 {
            request.source_vad_results.clone()
        } else {
            vad_suffix_after_sample(
                request.source_audio.len(),
                &request.source_vad_results,
                append_start,
            )
        };
        draft.append_recognized_segment(
            segment_id,
            previous_segment_id,
            &request.source_audio[append_start..],
            &append_vad,
            request.route,
            transcript.text,
            elapsed_millis,
        );
    }

    fn completion_replaces_streaming_interim(&self, turn_id: u64, request: &AsrRequest) -> bool {
        if request.kind != AsrTaskKind::CompletionCheck
            || request.close_reason != Some(SegmentCloseReason::EndSilenceReached)
        {
            return false;
        }
        let Some(streaming_range) = self
            .turn_store
            .streaming_interim_ranges
            .get(&turn_id)
            .copied()
        else {
            return false;
        };
        if request.target.range.start_sample >= streaming_range.end_sample {
            return false;
        }
        if request.target.range.start_sample > streaming_range.start_sample {
            return false;
        }
        let Some(draft) = self.turn_store.turns.get(&turn_id).map(Turn::draft) else {
            return false;
        };
        let Some(first_segment_id) = request
            .target
            .first_segment_id
            .map(|segment_id| segment_id.0)
        else {
            return false;
        };
        draft.latest_segment_id == Some(first_segment_id)
    }

    fn streaming_interim_completion_source_overlap_offset(
        &self,
        turn_id: u64,
        request: &AsrRequest,
    ) -> Option<usize> {
        if request.kind != AsrTaskKind::CompletionCheck
            || request.close_reason != Some(SegmentCloseReason::EndSilenceReached)
        {
            return None;
        }
        let streaming_range = self
            .turn_store
            .streaming_interim_ranges
            .get(&turn_id)
            .copied()?;
        if request.target.range.start_sample >= streaming_range.end_sample {
            return None;
        }
        let draft = self.turn_store.turns.get(&turn_id).map(Turn::draft)?;
        let first_segment_id = request
            .target
            .first_segment_id
            .map(|segment_id| segment_id.0)?;
        if request.target.last_segment_id == request.target.first_segment_id {
            return None;
        }
        if draft.latest_segment_id != Some(first_segment_id) {
            return None;
        }
        Some(
            samples_between(
                request.target.range.start_sample,
                streaming_range.end_sample,
            )
            .min(request.source_audio.len()),
        )
    }

    fn merge_turn_audio_range(&mut self, turn_id: u64, range: AudioRange) {
        self.turn_store
            .audio_ranges
            .entry(turn_id)
            .and_modify(|current| *current = current.merge(range))
            .or_insert(range);
    }

    /// Applies a final-pass transcript to its allocated Turn.
    ///
    /// # Panics
    /// Panics if the final-pass request has no allocated Turn.
    pub fn apply_rerecognition_transcript(
        &mut self,
        request: &AsrRequest,
        transcript: AsrTranscript,
        elapsed_millis: u128,
        refresh_boundary_candidates: bool,
    ) {
        let turn_id = self
            .turn_store
            .resolve_target(&request.target)
            .expect("rerecognition owns a Turn")
            .0;
        let candidates = refresh_boundary_candidates.then(|| {
            self.io
                .boundary_detector
                .as_ref()
                .map_or_else(Vec::new, |detector| {
                    detector.candidates_for_transcript(
                        request.route.language,
                        &transcript,
                        &request.audio,
                        &request.vad_results,
                    )
                })
        });
        if let Some(turn) = self.turn_store.turns.get_mut(&turn_id) {
            let draft = turn.draft_mut();
            draft.set_detected_language(request.detected_language.clone());
            draft.replace_text_preserving_sources(request.route, transcript.text, elapsed_millis);
            if let Some(candidates) = candidates {
                draft.boundary_candidates = candidates;
            }
            self.turn_store.last_recognition_route = Some(request.route);
        }
    }
}

fn samples_between(start: GlobalSampleIndex, end: GlobalSampleIndex) -> usize {
    usize::try_from(end.0.saturating_sub(start.0)).unwrap_or(usize::MAX)
}

fn vad_has_speech_after_sample(
    audio_len: usize,
    vad_results: &[VadResult],
    start_sample: usize,
) -> bool {
    if start_sample >= audio_len {
        return false;
    }
    let Some(ranges) = even_chunk_ranges(audio_len, vad_results.len()) else {
        return true;
    };
    ranges
        .into_iter()
        .zip(vad_results)
        .any(|(range, vad)| vad.is_speech && range.end > start_sample)
}

fn vad_suffix_after_sample(
    audio_len: usize,
    vad_results: &[VadResult],
    start_sample: usize,
) -> Vec<VadResult> {
    if start_sample == 0 {
        return vad_results.to_vec();
    }
    if start_sample >= audio_len || vad_results.is_empty() {
        return Vec::new();
    }
    let Some(ranges) = even_chunk_ranges(audio_len, vad_results.len()) else {
        return vad_results.to_vec();
    };
    ranges
        .into_iter()
        .zip(vad_results)
        .filter_map(|(range, vad)| (range.end > start_sample).then_some(*vad))
        .collect()
}

fn even_chunk_ranges(audio_len: usize, chunk_count: usize) -> Option<Vec<std::ops::Range<usize>>> {
    if chunk_count == 0 || audio_len < chunk_count {
        return None;
    }
    let base = audio_len / chunk_count;
    let remainder = audio_len % chunk_count;
    let mut start = 0;
    Some(
        (0..chunk_count)
            .map(|index| {
                let len = base + usize::from(index < remainder);
                let end = (start + len).min(audio_len);
                let range = start..end;
                start = end;
                range
            })
            .collect(),
    )
}
