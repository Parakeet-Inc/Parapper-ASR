pub(super) use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

pub(super) use super::super::{
    QueuedSpeechRequest, RecognitionSourceMeta, RecognizedTextMeta, RecognizedTextOutput,
    SpeechTextSource, TranslationProviderId, build_speech_requests, build_translation_request,
    continuing_turn_text, finalize_turn_text, join_turn_segments, should_send_to_neo,
    spawn_speech_requests, speech_mapping_matches, translate_and_spawn_speech_for_test,
    translation_targets_for_mappings, translation_timing_allows,
};
pub(super) use crate::config::{
    AsrLanguage, AsrModel, LocalTranslationModel, LocalTtsVoice, NeoSendTiming, ParapperConfig,
    SpeechBackend, SpeechMapping, SpeechSourceKind, TranslationBackend, TranslationLanguage,
    TranslationMapping, TurnDetector,
};
pub(super) use crate::connect::test_support::{
    MockHttpServer, TimedMockHttpServer, json_response, request_id_from_plugin_request,
};

pub(super) fn source_meta(
    source_id: &str,
    turn_id: u64,
    output_sequence: u64,
) -> RecognitionSourceMeta {
    RecognitionSourceMeta {
        identity: parapper_stt_engine::SourceIdentitySnapshot::legacy_single_source(),
        turn_session_id: source_hash(source_id),
        turn_id,
        turn_revision: 0,
        output_sequence,
        segment_id: output_sequence,
        previous_segment_id: output_sequence.checked_sub(1),
    }
}

pub(super) fn turn_meta(id: &str, turn_id: u64, is_final: bool) -> RecognizedTextMeta {
    RecognizedTextMeta::replace_turn(id.to_string(), source_meta(id, turn_id, turn_id), is_final)
}

pub(super) fn recognized_output(
    id: &str,
    turn_id: u64,
    text: &str,
    is_final: bool,
) -> RecognizedTextOutput {
    RecognizedTextOutput {
        phrase: Vec::new().into(),
        text: text.to_string(),
        source_asr_model: AsrModel::ReazonSpeechK2V2,
        source_asr_latency_ms: None,
        source_language: AsrLanguage::Japanese,
        detected_language: None,
        meta: turn_meta(id, turn_id, is_final),
        elapsed_millis: 0,
    }
}

pub(super) fn translation_mapping(id: &str, target_lang: &str) -> TranslationMapping {
    TranslationMapping {
        id: id.to_string(),
        input_source: crate::config::MappingInput::All,
        backend: TranslationBackend::Ync,
        local_model: LocalTranslationModel::default(),
        source_lang: TranslationLanguage::Ja,
        target_lang: TranslationLanguage::from_code(target_lang).expect("en/ja translation target"),
    }
}

pub(super) fn speech_mapping(id: &str, source_kind: SpeechSourceKind) -> SpeechMapping {
    SpeechMapping {
        id: id.to_string(),
        source_kind,
        input_source: crate::config::MappingInput::All,
        source_lang: None,
        target_lang: None,
        backend: SpeechBackend::Ync,
        talker: "ずんだもん-ノーマル/VOICEVOX".to_string(),
        local_tts_voice: None,
        local_tts_language: None,
        local_tts_speaker_id: None,
        output_device_id: None,
        output_device_host: None,
        output_device_name: None,
        muted: false,
        volume: 1.0,
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct SpeechRequestSnapshot {
    pub(super) id: String,
    pub(super) source_event_id: String,
    pub(super) source_meta: RecognitionSourceMeta,
    pub(super) source_kind: SpeechSourceKind,
    pub(super) target_lang: Option<String>,
    pub(super) text: String,
    pub(super) backend: SpeechBackend,
    pub(super) talker: String,
    pub(super) local_tts_voice: Option<LocalTtsVoice>,
    pub(super) local_tts_language: Option<String>,
    pub(super) local_tts_speaker_id: Option<i32>,
    pub(super) output_device_host: Option<String>,
    pub(super) output_device_id: Option<String>,
}

impl From<&QueuedSpeechRequest> for SpeechRequestSnapshot {
    fn from(request: &QueuedSpeechRequest) -> Self {
        Self {
            id: request.id.clone(),
            source_event_id: request.source_event_id.clone(),
            source_meta: request.source_meta.clone(),
            source_kind: request.source_kind,
            target_lang: request.target_lang.clone(),
            text: request.text.clone(),
            backend: request.backend,
            talker: request.talker.clone(),
            local_tts_voice: request.local_tts_voice,
            local_tts_language: request.local_tts_language.clone(),
            local_tts_speaker_id: request.local_tts_speaker_id,
            output_device_host: request.output_device_host.clone(),
            output_device_id: request.output_device_id.clone(),
        }
    }
}

pub(super) fn speech_request_snapshots(
    requests: &[QueuedSpeechRequest],
) -> Vec<SpeechRequestSnapshot> {
    requests.iter().map(SpeechRequestSnapshot::from).collect()
}

fn source_hash(source_id: &str) -> u64 {
    source_id
        .bytes()
        .fold(1_469_598_103_934_665_603, |hash, byte| {
            hash.wrapping_mul(1_099_511_628_211) ^ u64::from(byte)
        })
}
