use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use parapper_stt_engine::{
    AsrExecutionRuntime,
    transcription::{
        route::RecognitionRoute,
        task::{AsrRequest, AsrResult, AsrResultStatus, AsrTaskKind},
    },
};

use super::report::{audio_hash, print_asr_request_record};
use crate::{
    config::ParapperConfig,
    recognition::{
        AsrRequestRunner, SegmentCloseReason, model_factory::load_asr_models,
        run_engine_asr_request,
    },
};

#[derive(Clone, Debug)]
pub(super) struct AsrRequestRecord {
    pub(super) sequence: usize,
    pub(super) request_id: u64,
    pub(super) kind: AsrTaskKind,
    pub(super) turn_id: Option<u64>,
    pub(super) revision: u64,
    pub(super) first_segment_id: Option<u64>,
    pub(super) last_segment_id: Option<u64>,
    pub(super) route: RecognitionRoute,
    pub(super) detected_language: Option<String>,
    pub(super) close_reason: Option<SegmentCloseReason>,
    pub(super) range_start: u64,
    pub(super) range_end: u64,
    pub(super) audio_len: usize,
    pub(super) source_audio_len: usize,
    pub(super) vad_frames: usize,
    pub(super) source_vad_frames: usize,
    pub(super) audio_hash: u64,
    pub(super) elapsed_millis: u128,
    pub(super) status: String,
    pub(super) text: String,
}

pub(super) struct ReportingEngineAsrRunner {
    handle: tauri::AppHandle,
    config: ParapperConfig,
    asr: AsrExecutionRuntime,
    completed: VecDeque<AsrResult>,
    records: Arc<Mutex<Vec<AsrRequestRecord>>>,
}

impl ReportingEngineAsrRunner {
    pub(super) fn new(
        handle: tauri::AppHandle,
        config: &ParapperConfig,
        records: Arc<Mutex<Vec<AsrRequestRecord>>>,
    ) -> Self {
        let (models, errors) = load_asr_models(&handle, config);
        let asr = AsrExecutionRuntime::new(models);
        assert!(
            errors.is_empty(),
            "ASR models should preload for system test: {}",
            errors.join("; ")
        );
        Self {
            handle,
            config: config.clone(),
            asr,
            completed: VecDeque::new(),
            records,
        }
    }
}

impl AsrRequestRunner for ReportingEngineAsrRunner {
    fn set_normalize_input_audio(&mut self, enabled: bool) {
        self.config.asr.normalize_input_audio = enabled;
    }

    fn submit(&mut self, request: AsrRequest) -> bool {
        let sequence = self
            .records
            .lock()
            .expect("ASR records should be readable")
            .len()
            + 1;
        let result = run_engine_asr_request(&self.handle, &self.config, &mut self.asr, &request);
        let (status, text) = match &result.status {
            AsrResultStatus::Cancelled => ("cancelled".to_string(), String::new()),
            AsrResultStatus::Ok(transcript) => ("ok".to_string(), transcript.text.clone()),
            AsrResultStatus::Failed(reason) => ("failed".to_string(), reason.clone()),
        };
        let record = AsrRequestRecord {
            sequence,
            request_id: request.request_id.0,
            kind: request.kind,
            turn_id: request.target.allocated_turn_id().map(|id| id.0),
            revision: request.target.turn_revision.0,
            first_segment_id: request
                .target
                .first_segment_id
                .map(|segment_id| segment_id.0),
            last_segment_id: request
                .target
                .last_segment_id
                .map(|segment_id| segment_id.0),
            route: request.route,
            detected_language: request.detected_language.clone(),
            close_reason: request.close_reason,
            range_start: request.target.range.start_sample.0,
            range_end: request.target.range.end_sample.0,
            audio_len: request.audio.len(),
            source_audio_len: request.source_audio.len(),
            vad_frames: request.vad_results.len(),
            source_vad_frames: request.source_vad_results.len(),
            audio_hash: audio_hash(&request.audio),
            elapsed_millis: result.elapsed_millis,
            status,
            text,
        };
        print_asr_request_record(&record);
        self.records
            .lock()
            .expect("ASR records should be writable")
            .push(record);
        self.completed.push_back(result);
        true
    }

    fn try_recv_result(&mut self) -> Option<AsrResult> {
        self.completed.pop_front()
    }
}
