use crate::config::{
    LocalTranslationModel, LocalTtsVoice, NoiseCancellationModel, ParapperConfig, SpeechBackend,
    TranslationBackend,
};
use crate::model::catalog::{ALL_LOCAL_TRANSLATION_MODELS, NamoTurnDetectorModel};

pub(super) fn stt_runtime_configs_for_model_management(
    config: &ParapperConfig,
) -> Vec<ParapperConfig> {
    if config.stt_profiles.is_empty() {
        return vec![config.clone()];
    }
    config
        .enabled_audio_stt_profiles()
        .map(|profile| {
            config
                .config_for_stt_profile(&profile.id)
                .expect("STT profile collected from this configuration must resolve")
        })
        .collect()
}

pub(super) fn noise_cancellation_models_for_stt_runtime(
    runtime_configs: &[ParapperConfig],
) -> Vec<NoiseCancellationModel> {
    let mut models = Vec::new();
    for config in runtime_configs {
        if config.noise_cancellation.enabled && !models.contains(&config.noise_cancellation.model) {
            models.push(config.noise_cancellation.model);
        }
    }
    models
}

pub(super) fn namo_turn_detector_models_for_config(
    config: &ParapperConfig,
) -> Vec<NamoTurnDetectorModel> {
    config
        .required_namo_turn_detector_languages()
        .into_iter()
        .map(NamoTurnDetectorModel::for_asr_language)
        .collect()
}

pub(super) fn local_tts_voices_for_config(config: &ParapperConfig) -> Vec<LocalTtsVoice> {
    let mut voices = config
        .speech
        .mappings
        .iter()
        .filter(|mapping| mapping.input_source.is_assigned())
        .filter(|mapping| mapping.backend == SpeechBackend::LocalTts)
        .filter_map(|mapping| mapping.local_tts_voice)
        .collect::<Vec<_>>();
    voices.sort_by_key(|voice| match voice {
        LocalTtsVoice::Supertonic2Onnx => 0,
        LocalTtsVoice::Supertonic3Onnx => 1,
        LocalTtsVoice::Supertonic3OnnxQuantized => 2,
    });
    voices.dedup();
    voices
}

pub(super) fn local_translation_models_for_config(
    config: &ParapperConfig,
) -> Vec<LocalTranslationModel> {
    if !config.translation.enabled {
        return Vec::new();
    }

    let mut models = Vec::new();
    if config.translation.enabled {
        models.extend(
            config
                .translation
                .mappings
                .iter()
                .filter(|mapping| mapping.input_source.is_assigned())
                .filter(|mapping| mapping.backend == TranslationBackend::Local)
                .filter(|mapping| ALL_LOCAL_TRANSLATION_MODELS.contains(&mapping.local_model))
                .map(|mapping| mapping.local_model),
        );
    }
    models.sort_by_key(|model| model.sort_key());
    models.dedup();
    models
}
