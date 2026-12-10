use crate::config::{
    AsrModel, LocalTranslationModel, LocalTtsVoice, NoiseCancellationModel, ParapperConfig,
};
use crate::model::catalog::{
    NamoTurnDetectorModel, asr_model_dir_name, language_id_model_dir_name,
    local_translation_model_dir_name, namo_turn_detector_dir_name,
    noise_cancellation_model_dir_name,
};
use anyhow::Result;
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Manager};

pub fn models_root(handle: &AppHandle) -> Result<PathBuf> {
    Ok(handle.path().app_data_dir()?.join("models"))
}

pub fn vad_model_path_from_root(root: &Path) -> PathBuf {
    root.join("silero_vad_v6")
        .join(parapper_models::vad::SILERO.filename)
}

pub fn vad_model_path(handle: &AppHandle) -> Result<PathBuf> {
    Ok(vad_model_path_from_root(&models_root(handle)?))
}

pub fn default_asr_model_dir_from_root(root: &Path, model: AsrModel) -> PathBuf {
    root.join(asr_model_dir_name(model))
}

pub fn asr_model_dir_for(
    handle: &AppHandle,
    config: &ParapperConfig,
    model: AsrModel,
) -> Result<PathBuf> {
    Ok(asr_model_dir_for_runtime_config(
        &models_root(handle)?,
        config,
        model,
    ))
}

pub fn asr_model_dir_from_root(root: &Path, config: &ParapperConfig) -> PathBuf {
    asr_model_dir_for_runtime_config(root, config, config.asr.model)
}

pub fn namo_turn_detector_model_dir_from_root(
    root: &Path,
    model: NamoTurnDetectorModel,
) -> PathBuf {
    root.join(namo_turn_detector_dir_name(model))
}

pub fn language_id_model_dir(handle: &AppHandle) -> Result<PathBuf> {
    Ok(language_id_model_dir_from_root(&models_root(handle)?))
}

pub(super) fn language_id_model_dir_from_root(root: &Path) -> PathBuf {
    root.join(language_id_model_dir_name())
}

pub fn local_tts_model_dir_from_root(root: &Path, voice: LocalTtsVoice) -> PathBuf {
    root.join(voice.dir_name())
}

pub fn local_tts_model_dir(handle: &AppHandle, voice: LocalTtsVoice) -> Result<PathBuf> {
    Ok(local_tts_model_dir_from_root(&models_root(handle)?, voice))
}

pub fn local_translation_model_dir_from_root(root: &Path, model: LocalTranslationModel) -> PathBuf {
    root.join(local_translation_model_dir_name(model))
}

pub fn local_translation_model_dir(
    handle: &AppHandle,
    model: LocalTranslationModel,
) -> Result<PathBuf> {
    Ok(local_translation_model_dir_from_root(
        &models_root(handle)?,
        model,
    ))
}

pub fn noise_cancellation_model_dir_from_root(
    root: &Path,
    model: NoiseCancellationModel,
) -> PathBuf {
    root.join(noise_cancellation_model_dir_name(model))
}

pub fn noise_cancellation_model_dir(
    handle: &AppHandle,
    model: NoiseCancellationModel,
) -> Result<PathBuf> {
    Ok(noise_cancellation_model_dir_from_root(
        &models_root(handle)?,
        model,
    ))
}

pub(super) fn asr_model_dir_for_runtime_config(
    root: &Path,
    config: &ParapperConfig,
    model: AsrModel,
) -> PathBuf {
    let configured = (model == config.asr.model
        && !matches!(model, AsrModel::KanariaJaLocal | AsrModel::NemotronJaLocal))
    .then_some(config.models.dir.as_deref())
    .flatten();
    configured
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map_or_else(
            || default_asr_model_dir_from_root(root, model),
            PathBuf::from,
        )
}
