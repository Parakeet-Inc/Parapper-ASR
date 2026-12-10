use super::{
    AsrMode, ParapperConfig,
    hotwords::normalize_asr_hotwords,
    profiles::normalize_stt_profiles,
    routing::{
        normalize_asr_runtime_profiles, normalize_delivery_profiles,
        normalize_http_delivery_profiles,
    },
};
use crate::config::{
    AsrModel, LocalTranslationModel, LocalTtsVoice, SpeechBackend, SpeechMapping,
    TranslationMapping,
};
use parapper_models::{asr::AsrModelConfig, vad::SILERO};

impl ParapperConfig {
    pub fn normalized(mut self) -> Self {
        self.segmentation.vad_interval_ms = SILERO.chunk_millis();
        self.segmentation.segment_start_speech_ms = self
            .segmentation
            .segment_start_speech_ms
            .max(self.segmentation.vad_interval_ms.max(1));
        self.turn.interim_result_silence_ms = self
            .turn
            .interim_result_silence_ms
            .max(self.segmentation.vad_interval_ms.max(1));
        self.turn.check_silence_ms = self
            .turn
            .check_silence_ms
            .max(self.segmentation.vad_interval_ms.max(1));
        if self.turn.interim_result_enabled {
            self.turn.check_silence_ms = self
                .turn
                .check_silence_ms
                .max(self.turn.interim_result_silence_ms);
        } else {
            self.turn.check_silence_ms = self
                .turn
                .check_silence_ms
                .max(self.segmentation.vad_interval_ms.max(1));
        }
        self.turn.namo_confidence_threshold = self.turn.namo_confidence_threshold.clamp(0.0, 1.0);
        self.turn.namo_context_max_tokens = self.turn.namo_context_max_tokens.min(512);
        self.input.volume_db = normalize_input_volume_db(self.input.volume_db);
        self.input.normalize_capture_sources();
        self.streaming_recognition.bind_address =
            self.streaming_recognition.bind_address.trim().to_string();
        self.streaming_recognition.http_url =
            self.streaming_recognition.http_url.trim().to_string();
        self.streaming_recognition.api_key = self
            .streaming_recognition
            .api_key
            .take()
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        if !self.asr.model.supports_completion() || self.asr.model.language() != self.asr.language {
            self.asr.model = AsrModel::default_for_language(self.asr.language);
            self.asr.language = self.asr.model.language();
        }
        if !self.asr.model.supports_precision(self.asr.precision) {
            self.asr.precision = self.asr.model.default_precision();
        }
        let legacy_beam_search_enabled = self.asr.legacy_beam_search_enabled.take();
        if self.asr.mode == AsrMode::Missing {
            self.asr.mode = if legacy_beam_search_enabled == Some(true) {
                AsrMode::Accurate
            } else {
                AsrMode::Fast
            };
        }
        if !supports_accurate_asr_mode(self.asr.model) {
            self.asr.mode = AsrMode::Fast;
        }
        self.asr.interim_model =
            normalize_interim_asr_model(self.asr.model, self.asr.interim_model);
        normalize_asr_runtime_profiles(&mut self.asr.runtime_profiles);
        self.migrate_explicit_asr_routes_from_flat_config();
        normalize_enabled_asr_models(&mut self.asr.enabled_models);
        self.asr.hotwords = normalize_asr_hotwords(std::mem::take(&mut self.asr.hotwords));
        if !self.asr.enabled_models.contains(&self.asr.model) {
            self.asr.enabled_models.push(self.asr.model);
        }
        self.translation.mappings = normalize_translation_mappings(self.translation.mappings);
        if !self.translation.local_server_model.is_available() {
            self.translation.local_server_model = LocalTranslationModel::default();
        }
        self.speech.mappings = normalize_speech_mappings(self.speech.mappings);
        normalize_delivery_profiles(&mut self.delivery_profiles);
        normalize_http_delivery_profiles(&mut self.http_delivery_profiles);
        normalize_stt_profiles(&mut self.stt_profiles);
        if !self.stt_profiles.is_empty() {
            let shared = self.legacy_delivery_route();
            for profile in &mut self.delivery_profiles {
                profile
                    .translation_mapping_ids
                    .clone_from(&shared.translation_mapping_ids);
                profile
                    .speech_mapping_ids
                    .clone_from(&shared.speech_mapping_ids);
            }
        }
        self.asr.num_threads = self.asr.num_threads.max(0);
        self = self.normalized_for_platform();
        self.normalize_mapping_sources();
        self.migrate_explicit_delivery_profiles_from_legacy();
        self
    }
}

/// Only the two Japanese engines have a productized accurate preset. Hidden
/// and multilingual engines remain greedy even when a stale config requests
/// accurate mode.
#[must_use]
pub(super) fn supports_accurate_asr_mode(model: AsrModel) -> bool {
    matches!(
        model,
        AsrModel::ReazonSpeechK2V2
            | AsrModel::KanariaJaLocal
            | AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8
    )
}

fn normalize_translation_mappings(mappings: Vec<TranslationMapping>) -> Vec<TranslationMapping> {
    mappings
        .into_iter()
        .filter_map(|mut mapping| {
            mapping.id = mapping.id.trim().to_string();
            if mapping.id.is_empty() || mapping.source_lang == mapping.target_lang {
                return None;
            }
            if !mapping.local_model.is_available() {
                mapping.local_model = LocalTranslationModel::default();
            }
            Some(mapping)
        })
        .collect()
}

fn normalize_speech_mappings(mappings: Vec<SpeechMapping>) -> Vec<SpeechMapping> {
    mappings
        .into_iter()
        .filter_map(|mut mapping| {
            mapping.id = mapping.id.trim().to_string();
            mapping.talker = mapping.talker.trim().to_string();
            mapping.target_lang = mapping
                .target_lang
                .take()
                .and_then(|target_lang| non_empty_trimmed(&target_lang));
            if mapping.backend == SpeechBackend::LocalTts && mapping.local_tts_voice.is_none() {
                mapping.local_tts_voice = Some(LocalTtsVoice::default());
            }
            mapping.local_tts_language = normalize_local_tts_language(
                mapping.local_tts_voice,
                mapping.local_tts_language.as_deref(),
            );
            mapping.local_tts_speaker_id = normalize_local_tts_speaker_id(
                mapping.local_tts_voice,
                mapping.local_tts_speaker_id,
            );
            mapping.output_device_id = mapping
                .output_device_id
                .take()
                .and_then(|id| non_empty_trimmed(&id));
            mapping.output_device_host = mapping
                .output_device_host
                .take()
                .and_then(|host| non_empty_trimmed(&host));
            mapping.output_device_name = mapping
                .output_device_name
                .take()
                .and_then(|name| non_empty_trimmed(&name));
            if mapping.output_device_id.is_none() || mapping.output_device_host.is_none() {
                mapping.output_device_id = None;
                mapping.output_device_host = None;
                mapping.output_device_name = None;
            }
            mapping.volume = normalize_speech_volume(mapping.volume);
            if mapping.id.is_empty() {
                return None;
            }
            Some(mapping)
        })
        .collect()
}

fn normalize_local_tts_language(
    voice: Option<LocalTtsVoice>,
    language: Option<&str>,
) -> Option<String> {
    let voice = voice?;
    let language = language
        .map(str::trim)
        .filter(|language| !language.is_empty())
        .unwrap_or("en");
    let normalized = language.to_ascii_lowercase();
    if let Some(languages) = voice.supported_language_codes() {
        if languages.contains(&normalized.as_str()) {
            return Some(normalized);
        }
        return Some("en".to_string());
    }
    None
}

fn normalize_local_tts_speaker_id(
    voice: Option<LocalTtsVoice>,
    speaker_id: Option<i32>,
) -> Option<i32> {
    match voice {
        Some(
            LocalTtsVoice::Supertonic2Onnx
            | LocalTtsVoice::Supertonic3Onnx
            | LocalTtsVoice::Supertonic3OnnxQuantized,
        ) => Some(speaker_id.unwrap_or(0).clamp(0, 9)),
        _ => None,
    }
}

fn normalize_speech_volume(volume: f32) -> f32 {
    if volume.is_finite() {
        volume.clamp(-20.0, 20.0)
    } else {
        0.0
    }
}

pub(crate) const MIN_INPUT_VOLUME_DB: f32 = -40.0;
pub(super) const MAX_INPUT_VOLUME_DB: f32 = 20.0;

pub(crate) fn normalize_input_volume_db(volume_db: f32) -> f32 {
    if volume_db.is_finite() {
        volume_db.clamp(MIN_INPUT_VOLUME_DB, MAX_INPUT_VOLUME_DB)
    } else {
        0.0
    }
}

pub(super) fn non_empty_trimmed(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

pub(super) fn normalize_enabled_asr_models(models: &mut Vec<AsrModel>) {
    models.retain(|model| model.supports_completion());
    models.sort_by_key(|model| model.sort_key());
    models.dedup();
    if models.is_empty() {
        models.push(AsrModel::ReazonSpeechK2V2);
    }
}

pub(super) fn normalize_interim_asr_model(
    primary_model: AsrModel,
    model_config: Option<AsrModelConfig>,
) -> Option<AsrModelConfig> {
    model_config.filter(|model_config| {
        model_config.model.is_interim_only() && model_config.model != primary_model
    })
}
