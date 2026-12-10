use super::AppState;
use crate::{
    config::{
        ConfigPreset, ParapperConfig, SpeechBackend, TranslationBackend, delete_config_preset,
        load_config_presets, save_config_preset,
    },
    recognition::RecognitionStatus,
};
use anyhow::Result;

impl AppState {
    pub async fn get_config(&self) -> ParapperConfig {
        self.config.lock().await.clone()
    }

    pub async fn set_config(&self, config: ParapperConfig) -> Result<ParapperConfig> {
        // Apply the Android input contract before validating desktop presets.
        #[cfg(target_os = "android")]
        let config = config.with_platform_input_constraints();
        config.validate()?;
        let config = config.normalized();
        if matches!(
            *self.recognition_status.lock().await,
            RecognitionStatus::WaitingForClient
                | RecognitionStatus::Listening
                | RecognitionStatus::Draining
        ) {
            let previous = self.runtime_config_snapshot()?;
            validate_running_config_change(&previous, &config)?;
        }
        let mut current = self.config.lock().await;
        self.persist_config(&mut current, &config)?;
        Ok(config)
    }

    fn persist_config(&self, current: &mut ParapperConfig, next: &ParapperConfig) -> Result<()> {
        next.save(&self.config_path)?;
        self.runtime_config.replace(next.clone());
        current.clone_from(next);
        Ok(())
    }

    #[cfg(target_os = "android")]
    pub(crate) async fn switch_missing_input_to_default(
        &self,
        missing: &crate::audio::MissingInputDevice,
    ) -> Result<bool> {
        let mut current = self.config.lock().await;
        let mut next = current.clone();
        if !next.switch_missing_android_input_to_default(&missing.host, &missing.id) {
            return Ok(false);
        }
        next.validate()?;
        self.persist_config(&mut current, &next.normalized())?;
        Ok(true)
    }

    pub fn config_presets(&self) -> Result<Vec<ConfigPreset>> {
        load_config_presets(&self.config_presets_path)
    }

    pub fn save_config_preset(
        &self,
        name: String,
        config: ParapperConfig,
    ) -> Result<Vec<ConfigPreset>> {
        save_config_preset(&self.config_presets_path, name, config)
    }

    pub fn delete_config_preset(&self, name: String) -> Result<Vec<ConfigPreset>> {
        delete_config_preset(&self.config_presets_path, name)
    }
}

fn validate_running_config_change(previous: &ParapperConfig, next: &ParapperConfig) -> Result<()> {
    if running_config_with_runtime_parameters(previous, next) == *next {
        return Ok(());
    }
    anyhow::bail!(
        "recognition must be stopped before changing session, resource, or pipeline settings"
    );
}

fn running_config_with_runtime_parameters(
    previous: &ParapperConfig,
    next: &ParapperConfig,
) -> ParapperConfig {
    let mut allowed = previous.clone();
    allowed.neo.http_enabled = next.neo.http_enabled;
    allowed.neo.http_port = next.neo.http_port;
    allowed.input.volume_db = next.input.volume_db;
    allowed
        .streaming_recognition
        .http_url
        .clone_from(&next.streaming_recognition.http_url);
    allowed.asr.normalize_input_audio = next.asr.normalize_input_audio;
    allowed.translation.enabled = next.translation.enabled;
    allowed.translation.ync_plugin_port = next.translation.ync_plugin_port;
    allowed.translation.send_timing = next.translation.send_timing;
    if !translation_mapping_change_requires_restart(previous, next) {
        allowed
            .translation
            .mappings
            .clone_from(&next.translation.mappings);
    }
    if !speech_mapping_change_requires_restart(previous, next) {
        allowed.speech.mappings.clone_from(&next.speech.mappings);
    }
    if previous.stt_profiles.is_empty() && next.stt_profiles.is_empty() {
        // Legacy single-input mode keeps its existing runtime-tunable fields.
        allowed.input.volume_db = next.input.volume_db;
        allowed.input.muted = next.input.muted;
        allowed.segmentation.vad_threshold = next.segmentation.vad_threshold;
        allowed.segmentation.segment_start_speech_ms = next.segmentation.segment_start_speech_ms;
        allowed.turn.interim_result_silence_ms = next.turn.interim_result_silence_ms;
        allowed.turn.check_silence_ms = next.turn.check_silence_ms;
        allowed.turn.namo_confidence_threshold = next.turn.namo_confidence_threshold;
        allowed.turn.namo_context_max_tokens = next.turn.namo_context_max_tokens;
        allowed.turn.rerecognize_full_on_complete = next.turn.rerecognize_full_on_complete;
    } else if previous.stt_profiles.len() == next.stt_profiles.len() {
        // Each lane consumes these live parameters from its own profile.
        // Retaining all other fields from the previous snapshot rejects model,
        // device, identity and topology changes in the final equality check.
        allowed.stt_profiles = previous
            .stt_profiles
            .iter()
            .zip(&next.stt_profiles)
            .map(|(previous, next)| {
                let mut profile = previous.clone();
                profile.input.volume_db = next.input.volume_db;
                profile.input.muted = next.input.muted;
                profile.asr.normalize_input_audio = next.asr.normalize_input_audio;
                profile.segmentation.vad_threshold = next.segmentation.vad_threshold;
                profile.segmentation.segment_start_speech_ms =
                    next.segmentation.segment_start_speech_ms;
                profile.turn.interim_result_silence_ms = next.turn.interim_result_silence_ms;
                profile.turn.check_silence_ms = next.turn.check_silence_ms;
                profile.turn.namo_confidence_threshold = next.turn.namo_confidence_threshold;
                profile.turn.namo_context_max_tokens = next.turn.namo_context_max_tokens;
                profile.turn.rerecognize_full_on_complete = next.turn.rerecognize_full_on_complete;
                profile
            })
            .collect();
    }
    allowed.vrc.clone_from(&next.vrc);
    allowed.debug.clone_from(&next.debug);
    allowed
}

fn translation_mapping_change_requires_restart(
    previous: &ParapperConfig,
    next: &ParapperConfig,
) -> bool {
    next.translation.mappings.iter().any(|next_mapping| {
        let previous_mapping = previous
            .translation
            .mappings
            .iter()
            .find(|mapping| mapping.id == next_mapping.id);
        match (previous_mapping, next_mapping.backend) {
            (Some(previous_mapping), TranslationBackend::Local) => {
                previous_mapping.backend != TranslationBackend::Local
                    || previous_mapping.local_model != next_mapping.local_model
            }
            (Some(previous_mapping), TranslationBackend::Ync) => {
                previous_mapping.backend == TranslationBackend::Local
            }
            (None, TranslationBackend::Local) => true,
            (None, TranslationBackend::Ync) => false,
        }
    })
}

fn speech_mapping_change_requires_restart(
    previous: &ParapperConfig,
    next: &ParapperConfig,
) -> bool {
    next.speech.mappings.iter().any(|next_mapping| {
        let previous_mapping = previous
            .speech
            .mappings
            .iter()
            .find(|mapping| mapping.id == next_mapping.id);
        match (previous_mapping, next_mapping.backend) {
            (Some(previous_mapping), SpeechBackend::LocalTts) => {
                previous_mapping.backend != SpeechBackend::LocalTts
                    || previous_mapping.local_tts_voice != next_mapping.local_tts_voice
            }
            (Some(previous_mapping), SpeechBackend::Ync) => {
                previous_mapping.backend == SpeechBackend::LocalTts
            }
            (None, SpeechBackend::LocalTts) => true,
            (None, SpeechBackend::Ync) => false,
        }
    })
}
