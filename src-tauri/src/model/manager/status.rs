use super::{
    ModelAssetStatus, ModelStatus, asr_model_dir_from_root,
    asset_paths::{asr_model_dir_for_runtime_config, language_id_model_dir_from_root},
    default_asr_model_dir_from_root, local_translation_model_dir,
    local_translation_model_dir_from_root, local_tts_model_dir_from_root, models_root,
    namo_turn_detector_model_dir_from_root, noise_cancellation_model_dir_from_root,
    selection::{
        local_translation_models_for_config, local_tts_voices_for_config,
        namo_turn_detector_models_for_config, noise_cancellation_models_for_stt_runtime,
        stt_runtime_configs_for_model_management,
    },
    transfer::MODEL_ARCHIVE_SHA256_MARKER,
    vad_model_path_from_root,
};
use crate::config::{
    ALL_LOCAL_TTS_VOICES, AsrMode, AsrModel, AsrPrecision, LocalTranslationModel, LocalTtsVoice,
    NoiseCancellationModel, ParapperConfig,
};
use crate::model::catalog::{
    ALL_ASR_MODELS, ALL_LOCAL_TRANSLATION_MODELS, ALL_NAMO_TURN_DETECTOR_MODELS,
    ALL_NOISE_CANCELLATION_MODELS, NamoTurnDetectorModel, asr_model_archive_integrity,
    asr_model_required_file_names, language_id_model_files,
    local_translation_model_required_file_names, local_tts_model_required_dir_names,
    local_tts_model_required_file_names, namo_turn_detector_files,
    noise_cancellation_model_required_file_names,
};
use anyhow::Result;
use std::{
    fs,
    path::{Path, PathBuf},
};
use tauri::AppHandle;

const BUILT_IN_JAPANESE_MORPH_DICTIONARY: &str = "built-in:unidic-cwj-3_1_1";

pub fn local_translation_model_is_installed(
    handle: &AppHandle,
    model: LocalTranslationModel,
) -> Result<bool> {
    let model_dir = local_translation_model_dir(handle, model)?;
    Ok(local_translation_model_installed(&model_dir, model))
}

pub fn model_status(handle: &AppHandle, config: &ParapperConfig) -> Result<ModelStatus> {
    Ok(model_status_from_root(&models_root(handle)?, config))
}

pub fn model_status_from_root(root: &Path, config: &ParapperConfig) -> ModelStatus {
    let vad_path = vad_model_path_from_root(root);
    let stt_runtime_configs = stt_runtime_configs_for_model_management(config);
    let asr_path = stt_runtime_configs.first().map_or_else(
        || root.to_path_buf(),
        |runtime_config| asr_model_dir_from_root(root, runtime_config),
    );
    let asr_installed = stt_runtime_configs.iter().all(|runtime_config| {
        runtime_config
            .required_asr_models()
            .into_iter()
            .all(|model| {
                let model_dir = asr_model_dir_for_runtime_config(root, runtime_config, model);
                asr_model_installed_for(&model_dir, model, runtime_config.asr_precision_for(model))
                    && (!reazon_accuracy_assets_required(runtime_config, model)
                        || reazon_accuracy_assets_installed(&model_dir))
                    && (!parakeet_accuracy_assets_required(runtime_config, model)
                        || parakeet_accuracy_assets_installed(&model_dir))
            })
    });
    let noise_cancellation_models = noise_cancellation_models_for_stt_runtime(&stt_runtime_configs);
    ModelStatus {
        root_dir: root.display().to_string(),
        vad: ModelAssetStatus::new(
            &vad_path,
            !config.has_local_audio_recognition() || vad_path.is_file(),
        ),
        asr: ModelAssetStatus::new(&asr_path, asr_installed),
        japanese_morph: japanese_morph_required(config)
            .then(|| ModelAssetStatus::new(Path::new(BUILT_IN_JAPANESE_MORPH_DICTIONARY), true)),
        language_id: stt_runtime_configs
            .iter()
            .any(|runtime_config| runtime_config.asr.multilingual_enabled)
            .then(|| {
                let path = language_id_model_dir_from_root(root);
                ModelAssetStatus::new(&path, language_id_model_installed(&path))
            }),
        turn_detectors: if config.uses_namo_turn_detector() {
            namo_turn_detector_models_for_config(config)
                .into_iter()
                .map(|model| {
                    let path = namo_turn_detector_model_dir_from_root(root, model);
                    ModelAssetStatus::new(&path, namo_turn_detector_model_installed(&path, model))
                })
                .collect()
        } else {
            Vec::new()
        },
        tts: local_tts_voices_for_config(config)
            .into_iter()
            .map(|voice| {
                let path = local_tts_model_dir_from_root(root, voice);
                ModelAssetStatus::new(&path, local_tts_model_installed(&path, voice))
            })
            .collect(),
        local_translation: {
            let models = local_translation_models_for_config(config);
            (!models.is_empty()).then(|| {
                let path = local_translation_status_path(root, &models);
                ModelAssetStatus::new(&path, local_translation_models_installed(root, &models))
            })
        },
        noise_cancellation: (!noise_cancellation_models.is_empty()).then(|| {
            let path = noise_cancellation_model_dir_from_root(root, noise_cancellation_models[0]);
            ModelAssetStatus::new(
                &path,
                noise_cancellation_models.iter().all(|model| {
                    let path = noise_cancellation_model_dir_from_root(root, *model);
                    noise_cancellation_model_installed(&path, *model)
                }),
            )
        }),
    }
}

pub fn any_model_installed_in(root: &Path) -> bool {
    if !root.is_dir() {
        return false;
    }

    let vad_installed = vad_model_path_from_root(root).is_file();
    if vad_installed {
        return true;
    }

    for model in ALL_ASR_MODELS {
        let mut config = ParapperConfig::default();
        config.asr.language = model.language();
        config.asr.model = *model;
        config.asr.precision = model.default_precision();
        let model_dir = default_asr_model_dir_from_root(root, *model);
        if asr_model_installed(&model_dir, &config) {
            return true;
        }
    }

    let language_id_dir = language_id_model_dir_from_root(root);
    if language_id_model_installed(&language_id_dir) {
        return true;
    }

    for model in ALL_NAMO_TURN_DETECTOR_MODELS {
        let namo_path = namo_turn_detector_model_dir_from_root(root, *model);
        if namo_turn_detector_model_installed(&namo_path, *model) {
            return true;
        }
    }

    for voice in ALL_LOCAL_TTS_VOICES {
        let tts_path = local_tts_model_dir_from_root(root, *voice);
        if local_tts_model_installed(&tts_path, *voice) {
            return true;
        }
    }

    if ALL_LOCAL_TRANSLATION_MODELS.iter().any(|model| {
        let local_translation_path = local_translation_model_dir_from_root(root, *model);
        local_translation_model_installed(&local_translation_path, *model)
    }) {
        return true;
    }

    for model in ALL_NOISE_CANCELLATION_MODELS {
        let noise_cancellation_path = noise_cancellation_model_dir_from_root(root, *model);
        if noise_cancellation_model_installed(&noise_cancellation_path, *model) {
            return true;
        }
    }

    false
}

fn asr_model_installed(model_dir: &std::path::Path, config: &ParapperConfig) -> bool {
    asr_model_installed_for(model_dir, config.asr.model, config.asr.precision)
}

pub(super) fn asr_model_installed_for(
    model_dir: &std::path::Path,
    model: AsrModel,
    precision: AsrPrecision,
) -> bool {
    let required_files_present = asr_model_required_file_names(model, precision)
        .iter()
        .all(|file| model_dir.join(file).is_file());
    required_files_present && current_asr_archive_installed(model_dir, model)
}

fn current_asr_archive_installed(model_dir: &Path, model: AsrModel) -> bool {
    let Some(expected) = asr_model_archive_integrity(model) else {
        return true;
    };
    fs::read_to_string(model_dir.join(MODEL_ARCHIVE_SHA256_MARKER))
        .is_ok_and(|value| value.trim() == expected.sha256)
}

pub(super) fn reazon_accuracy_assets_required(config: &ParapperConfig, model: AsrModel) -> bool {
    config.asr.mode == AsrMode::Accurate
        && config.asr.model == AsrModel::ReazonSpeechK2V2
        && model == AsrModel::ReazonSpeechK2V2
}

fn reazon_accuracy_assets_installed(asr_model_dir: &Path) -> bool {
    let model_dir =
        asr_model_dir.join(parapper_models::asr::backend::REAZON_STATIC_EMBEDDING_DIR_NAME);
    parapper_models::asr::backend::REAZON_STATIC_EMBEDDING_REQUIRED_FILES
        .iter()
        .all(|file| model_dir.join(file).is_file())
}

pub(super) fn parakeet_accuracy_assets_required(config: &ParapperConfig, model: AsrModel) -> bool {
    config.asr.mode == AsrMode::Accurate
        && config.asr.model == AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8
        && model == AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8
}

fn parakeet_accuracy_assets_installed(asr_model_dir: &Path) -> bool {
    parapper_models::asr::backend::parakeet_ja::HYBRID_REQUIRED_FILES
        .iter()
        .all(|file| asr_model_dir.join(file).is_file())
}

fn language_id_model_installed(model_dir: &std::path::Path) -> bool {
    language_id_model_files()
        .iter()
        .all(|file| model_dir.join(file).is_file())
}

fn japanese_morph_required(config: &ParapperConfig) -> bool {
    config.requires_japanese_morph_analyzer()
}

fn namo_turn_detector_model_installed(
    model_dir: &std::path::Path,
    model: NamoTurnDetectorModel,
) -> bool {
    namo_turn_detector_files(model)
        .iter()
        .all(|file| model_dir.join(file).is_file())
}

fn local_tts_model_installed(model_dir: &Path, voice: LocalTtsVoice) -> bool {
    local_tts_model_required_file_names(voice)
        .iter()
        .all(|file| model_dir.join(file).is_file())
        && local_tts_model_required_dir_names(voice)
            .iter()
            .all(|dir| model_dir.join(dir).is_dir())
}

fn local_translation_model_installed(model_dir: &Path, model: LocalTranslationModel) -> bool {
    local_translation_model_required_file_names(model)
        .iter()
        .all(|file| model_dir.join(file).is_file())
}

fn local_translation_models_installed(root: &Path, models: &[LocalTranslationModel]) -> bool {
    models.iter().all(|model| {
        let model_dir = local_translation_model_dir_from_root(root, *model);
        local_translation_model_installed(&model_dir, *model)
    })
}

fn local_translation_status_path(root: &Path, models: &[LocalTranslationModel]) -> PathBuf {
    match models {
        [model] => local_translation_model_dir_from_root(root, *model),
        _ => root.to_path_buf(),
    }
}

fn noise_cancellation_model_installed(model_dir: &Path, model: NoiseCancellationModel) -> bool {
    noise_cancellation_model_required_file_names(model)
        .iter()
        .all(|file| model_dir.join(file).is_file())
}
