use super::install::verify_file_integrity;
use super::transfer::{DownloadTarget, DownloadTargetKind, download_file};
use super::{
    ModelStatus,
    asset_paths::{
        asr_model_dir_for_runtime_config, language_id_model_dir_from_root,
        local_translation_model_dir_from_root, local_tts_model_dir_from_root, models_root,
        namo_turn_detector_model_dir_from_root, noise_cancellation_model_dir_from_root,
        vad_model_path,
    },
    model_status,
    selection::{
        local_translation_models_for_config, local_tts_voices_for_config,
        namo_turn_detector_models_for_config, noise_cancellation_models_for_stt_runtime,
        stt_runtime_configs_for_model_management,
    },
    status::{
        asr_model_installed_for, parakeet_accuracy_assets_required, reazon_accuracy_assets_required,
    },
};
use crate::config::{AsrModel, LocalTranslationModel, LocalTtsVoice, ParapperConfig};
use crate::model::catalog::{
    VAD_MODEL_URL, asr_model_archive_integrity, asr_model_archive_name, asr_model_archive_url,
    asr_model_file_integrity, asr_model_file_url, asr_model_required_file_names,
    language_id_model_base_url, language_id_model_files, local_translation_model_base_url,
    local_translation_model_file_base_url, local_translation_model_file_integrity,
    local_translation_model_required_file_names, local_tts_model_file_integrity,
    local_tts_model_required_file_names, namo_turn_detector_base_url, namo_turn_detector_files,
    noise_cancellation_model_base_url, noise_cancellation_model_required_file_names,
    reazon_static_embedding_base_url, reazon_static_embedding_file_integrity,
    supertonic_tts_model_base_url,
};
use anyhow::{Context, Result};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tauri::AppHandle;

pub(super) fn push_vad_download_targets(
    targets: &mut Vec<DownloadTarget>,
    handle: &AppHandle,
) -> Result<()> {
    let vad_path = vad_model_path(handle)?;
    if vad_path.is_file() {
        return Ok(());
    }
    if let Some(parent) = vad_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create VAD model dir: {}", parent.display()))?;
    }
    targets.push(DownloadTarget {
        url: VAD_MODEL_URL.to_string(),
        output_path: vad_path,
        file_name: parapper_models::vad::SILERO.filename.to_string(),
        kind: DownloadTargetKind::File,
        integrity: None,
    });
    Ok(())
}

pub(super) fn push_asr_download_targets(
    targets: &mut Vec<DownloadTarget>,
    handle: &AppHandle,
    config: &ParapperConfig,
) -> Result<()> {
    push_asr_download_targets_from_root(targets, &models_root(handle)?, config)
}

pub(super) fn push_asr_download_targets_from_root(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
) -> Result<()> {
    for runtime_config in stt_runtime_configs_for_model_management(config) {
        push_asr_download_targets_for_runtime_config(targets, root, &runtime_config)?;
    }
    Ok(())
}

fn push_asr_download_targets_for_runtime_config(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
) -> Result<()> {
    for model in config.required_asr_models() {
        let asr_path = asr_model_dir_for_runtime_config(root, config, model);
        fs::create_dir_all(&asr_path)
            .with_context(|| format!("Failed to create ASR model dir: {}", asr_path.display()))?;
        let precision = config.asr_precision_for(model);
        if !asr_model_installed_for(&asr_path, model, precision) {
            if let Some(archive_name) = asr_model_archive_name(model) {
                let archive_already_scheduled = targets.iter().any(|target| {
                    target.kind == DownloadTargetKind::TarBz2Directory
                        && target.output_path == asr_path
                });
                if !archive_already_scheduled {
                    targets.push(DownloadTarget {
                        url: asr_model_archive_url(model, &archive_name),
                        output_path: asr_path.clone(),
                        file_name: archive_name,
                        kind: DownloadTargetKind::TarBz2Directory,
                        integrity: asr_model_archive_integrity(model),
                    });
                }
                continue;
            }
            push_missing_asr_file_targets(
                targets,
                &asr_path,
                model,
                asr_model_required_file_names(model, precision),
            );
        }
        push_reazon_accuracy_download_targets(targets, &asr_path, config, model);
        push_parakeet_accuracy_download_targets(targets, &asr_path, config, model);
    }
    Ok(())
}

pub(super) fn push_reazon_accuracy_download_targets(
    targets: &mut Vec<DownloadTarget>,
    asr_model_dir: &Path,
    config: &ParapperConfig,
    model: AsrModel,
) {
    if !reazon_accuracy_assets_required(config, model) {
        return;
    }
    let model_dir =
        asr_model_dir.join(parapper_models::asr::backend::REAZON_STATIC_EMBEDDING_DIR_NAME);
    for file_name in parapper_models::asr::backend::REAZON_STATIC_EMBEDDING_REQUIRED_FILES {
        let output_path = model_dir.join(file_name);
        if output_path.is_file() || target_output_already_scheduled(targets, &output_path) {
            continue;
        }
        targets.push(DownloadTarget {
            url: format!(
                "{}/{file_name}?download=true",
                reazon_static_embedding_base_url()
            ),
            output_path,
            file_name: (*file_name).to_owned(),
            kind: DownloadTargetKind::File,
            integrity: reazon_static_embedding_file_integrity(file_name),
        });
    }
}

fn push_parakeet_accuracy_download_targets(
    targets: &mut Vec<DownloadTarget>,
    asr_model_dir: &Path,
    config: &ParapperConfig,
    model: AsrModel,
) {
    if !parakeet_accuracy_assets_required(config, model) {
        return;
    }
    push_missing_asr_file_targets(
        targets,
        asr_model_dir,
        model,
        parapper_models::asr::backend::parakeet_ja::HYBRID_REQUIRED_FILES,
    );
}

pub(super) fn push_language_id_download_targets(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
) -> Result<()> {
    if !stt_runtime_configs_for_model_management(config)
        .iter()
        .any(|runtime_config| runtime_config.asr.multilingual_enabled)
    {
        return Ok(());
    }

    let language_id_path = language_id_model_dir_from_root(root);
    fs::create_dir_all(&language_id_path).with_context(|| {
        format!(
            "Failed to create language identification model dir: {}",
            language_id_path.display()
        )
    })?;
    push_missing_file_targets(
        targets,
        &language_id_path,
        language_id_model_files(),
        language_id_model_base_url(),
    );
    Ok(())
}

pub(super) fn push_namo_download_targets(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
) -> Result<()> {
    for model in namo_turn_detector_models_for_config(config) {
        let namo_path = namo_turn_detector_model_dir_from_root(root, model);
        fs::create_dir_all(&namo_path).with_context(|| {
            format!(
                "Failed to create Namo turn detector model dir: {}",
                namo_path.display()
            )
        })?;
        push_missing_file_targets(
            targets,
            &namo_path,
            namo_turn_detector_files(model),
            namo_turn_detector_base_url(model),
        );
    }
    Ok(())
}

fn push_missing_file_targets(
    targets: &mut Vec<DownloadTarget>,
    model_dir: &Path,
    file_names: &[&str],
    base_url: &str,
) {
    push_missing_file_targets_with_query(targets, model_dir, file_names, base_url, true);
}

fn push_missing_asr_file_targets(
    targets: &mut Vec<DownloadTarget>,
    model_dir: &Path,
    model: AsrModel,
    file_names: &[&str],
) {
    for file_name in file_names {
        let output_path = model_dir.join(file_name);
        if output_path.is_file() || target_output_already_scheduled(targets, &output_path) {
            continue;
        }
        targets.push(DownloadTarget {
            url: asr_model_file_url(model, file_name),
            output_path,
            file_name: (*file_name).to_owned(),
            kind: DownloadTargetKind::File,
            integrity: asr_model_file_integrity(model, file_name),
        });
    }
}

fn push_missing_file_targets_with_query(
    targets: &mut Vec<DownloadTarget>,
    model_dir: &Path,
    file_names: &[&str],
    base_url: &str,
    append_download_query: bool,
) {
    for file_name in file_names {
        let output_path = model_dir.join(file_name);
        if output_path.is_file() || target_output_already_scheduled(targets, &output_path) {
            continue;
        }
        let url = if append_download_query {
            format!("{base_url}/{file_name}?download=true")
        } else {
            format!("{base_url}/{file_name}")
        };
        targets.push(DownloadTarget {
            url,
            output_path,
            file_name: (*file_name).to_string(),
            kind: DownloadTargetKind::File,
            integrity: None,
        });
    }
}

pub(super) fn push_local_tts_download_targets(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
) -> Result<()> {
    for voice in local_tts_voices_for_config(config) {
        let model_dir = local_tts_model_dir_from_root(root, voice);
        fs::create_dir_all(root)
            .with_context(|| format!("Failed to create model root dir: {}", root.display()))?;
        let required_files = local_tts_model_required_file_names(voice);
        if voice == LocalTtsVoice::Supertonic3OnnxQuantized {
            push_missing_verified_local_tts_file_targets(
                targets,
                &model_dir,
                voice,
                &required_files,
                supertonic_tts_model_base_url(voice),
            )?;
        } else {
            push_missing_file_targets(
                targets,
                &model_dir,
                &required_files,
                supertonic_tts_model_base_url(voice),
            );
        }
    }
    Ok(())
}

fn push_missing_verified_local_tts_file_targets(
    targets: &mut Vec<DownloadTarget>,
    model_dir: &Path,
    voice: LocalTtsVoice,
    file_names: &[&str],
    base_url: &str,
) -> Result<()> {
    for file_name in file_names {
        let output_path = model_dir.join(file_name);
        let integrity = local_tts_model_file_integrity(voice, file_name);
        if output_path.is_file() {
            match integrity {
                Some(expected) => {
                    if verify_file_integrity(
                        &output_path,
                        expected,
                        "installed local TTS model file",
                    )
                    .is_ok()
                    {
                        continue;
                    }
                    log::warn!(
                        "Replacing local TTS model file that does not match the published distribution: {}",
                        output_path.display()
                    );
                    fs::remove_file(&output_path).with_context(|| {
                        format!(
                            "Failed to remove invalid local TTS model file: {}",
                            output_path.display()
                        )
                    })?;
                }
                None => continue,
            }
        }
        if target_output_already_scheduled(targets, &output_path) {
            continue;
        }
        targets.push(DownloadTarget {
            url: format!("{base_url}/{file_name}?download=true"),
            output_path,
            file_name: (*file_name).to_string(),
            kind: DownloadTargetKind::File,
            integrity,
        });
    }
    Ok(())
}

pub(super) fn push_local_translation_download_targets(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
) -> Result<()> {
    push_local_translation_download_targets_with_source_resolver(
        targets,
        root,
        config,
        local_translation_model_local_source_dir,
    )
}

pub(super) fn push_local_translation_download_targets_with_source_resolver(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
    local_source_dir: impl Fn(LocalTranslationModel) -> Option<PathBuf>,
) -> Result<()> {
    for model in local_translation_models_for_config(config) {
        push_local_translation_model_download_targets(targets, root, model, &local_source_dir)?;
    }
    Ok(())
}

fn push_local_translation_model_download_targets(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    model: LocalTranslationModel,
    local_source_dir: &impl Fn(LocalTranslationModel) -> Option<PathBuf>,
) -> Result<()> {
    let model_dir = local_translation_model_dir_from_root(root, model);
    fs::create_dir_all(&model_dir).with_context(|| {
        format!(
            "Failed to create local translation model dir: {}",
            model_dir.display()
        )
    })?;
    let required_files = local_translation_model_required_file_names(model);
    if local_translation_model_base_url(model).is_some() {
        push_missing_local_translation_file_targets(targets, &model_dir, model, required_files)?;
    } else {
        let source_dir = local_source_dir(model)
            .with_context(|| format!("Local translation model {model:?} has no download source"))?;
        push_missing_local_file_targets(targets, &model_dir, required_files, &source_dir)?;
    }
    Ok(())
}

fn push_missing_local_translation_file_targets(
    targets: &mut Vec<DownloadTarget>,
    model_dir: &Path,
    model: LocalTranslationModel,
    file_names: &[&str],
) -> Result<()> {
    for file_name in file_names {
        let output_path = model_dir.join(file_name);
        let integrity = local_translation_model_file_integrity(model, file_name);
        if output_path.is_file() {
            match integrity {
                Some(expected) => {
                    if verify_file_integrity(
                        &output_path,
                        expected,
                        "installed local translation model file",
                    )
                    .is_ok()
                    {
                        continue;
                    }
                    log::warn!(
                        "Replacing local translation model file that does not match the published distribution: {}",
                        output_path.display()
                    );
                    fs::remove_file(&output_path).with_context(|| {
                        format!(
                            "Failed to remove invalid local translation model file: {}",
                            output_path.display()
                        )
                    })?;
                }
                None => continue,
            }
        }
        if target_output_already_scheduled(targets, &output_path) {
            continue;
        }
        let file_base_url = local_translation_model_file_base_url(model, file_name)
            .expect("downloadable local translation model file must have a source URL");
        targets.push(DownloadTarget {
            url: format!("{file_base_url}/{file_name}?download=true"),
            output_path,
            file_name: (*file_name).to_string(),
            kind: DownloadTargetKind::File,
            integrity,
        });
    }
    Ok(())
}

pub async fn ensure_local_translation_model_downloaded(
    handle: &AppHandle,
    model: LocalTranslationModel,
) -> Result<()> {
    let root = models_root(handle)?;
    fs::create_dir_all(&root)
        .with_context(|| format!("Failed to create model dir: {}", root.display()))?;

    let mut targets = Vec::new();
    push_local_translation_model_download_targets(
        &mut targets,
        &root,
        model,
        &local_translation_model_local_source_dir,
    )?;

    let total_files = targets.len();
    for (index, target) in targets.into_iter().enumerate() {
        download_file(handle, &target, index, total_files).await?;
    }
    Ok(())
}

fn push_missing_local_file_targets(
    targets: &mut Vec<DownloadTarget>,
    model_dir: &Path,
    file_names: &[&str],
    source_dir: &Path,
) -> Result<()> {
    for file_name in file_names {
        let output_path = model_dir.join(file_name);
        if output_path.is_file() || target_output_already_scheduled(targets, &output_path) {
            continue;
        }
        let source_path = source_dir.join(file_name);
        if !source_path.is_file() {
            anyhow::bail!(
                "Local translation model source file is missing: {}",
                source_path.display()
            );
        }
        targets.push(DownloadTarget {
            url: source_path.display().to_string(),
            output_path,
            file_name: (*file_name).to_string(),
            kind: DownloadTargetKind::LocalFile,
            integrity: None,
        });
    }
    Ok(())
}

fn target_output_already_scheduled(targets: &[DownloadTarget], output_path: &Path) -> bool {
    targets
        .iter()
        .any(|target| target.output_path == output_path)
}

pub(super) fn local_translation_model_local_source_dir(
    model: LocalTranslationModel,
) -> Option<PathBuf> {
    match model {
        LocalTranslationModel::Lfm2Q4 | LocalTranslationModel::CatTranslate0_8BQ4KQuant => None,
    }
}

pub(super) fn push_noise_cancellation_download_targets(
    targets: &mut Vec<DownloadTarget>,
    root: &Path,
    config: &ParapperConfig,
) -> Result<()> {
    for model in
        noise_cancellation_models_for_stt_runtime(&stt_runtime_configs_for_model_management(config))
    {
        let model_dir = noise_cancellation_model_dir_from_root(root, model);
        fs::create_dir_all(&model_dir).with_context(|| {
            format!(
                "Failed to create noise cancellation model dir: {}",
                model_dir.display()
            )
        })?;
        push_missing_file_targets_with_query(
            targets,
            &model_dir,
            noise_cancellation_model_required_file_names(model),
            noise_cancellation_model_base_url(model),
            false,
        );
    }
    Ok(())
}

pub async fn ensure_models_downloaded(
    handle: &AppHandle,
    config: &ParapperConfig,
) -> Result<ModelStatus> {
    let root = models_root(handle)?;
    fs::create_dir_all(&root)
        .with_context(|| format!("Failed to create model dir: {}", root.display()))?;

    let mut targets = Vec::new();
    if config.has_local_audio_recognition() {
        push_vad_download_targets(&mut targets, handle)?;
    }
    // Japanese Morph and hotword-reading dictionaries are compiled into the application.
    push_asr_download_targets(&mut targets, handle, config)?;
    push_language_id_download_targets(&mut targets, &root, config)?;
    push_namo_download_targets(&mut targets, &root, config)?;
    push_local_tts_download_targets(&mut targets, &root, config)?;
    push_local_translation_download_targets(&mut targets, &root, config)?;
    push_noise_cancellation_download_targets(&mut targets, &root, config)?;

    let total_files = targets.len();
    for (index, target) in targets.into_iter().enumerate() {
        download_file(handle, &target, index, total_files).await?;
    }

    model_status(handle, config)
}
