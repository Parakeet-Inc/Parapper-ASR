pub(super) use super::super::{
    asset_paths::{
        default_asr_model_dir_from_root, local_translation_model_dir_from_root,
        noise_cancellation_model_dir_from_root,
    },
    download_plan::{
        local_translation_model_local_source_dir, push_asr_download_targets_from_root,
        push_local_translation_download_targets_with_source_resolver,
        push_local_tts_download_targets, push_noise_cancellation_download_targets,
        push_reazon_accuracy_download_targets,
    },
    install::contained_tar_entry_path,
    selection::{
        local_translation_models_for_config, local_tts_voices_for_config,
        namo_turn_detector_models_for_config,
    },
    status::{asr_model_installed_for, model_status_from_root},
    transfer::{DownloadTarget, DownloadTargetKind, MODEL_ARCHIVE_SHA256_MARKER},
};
pub(super) use crate::config::{
    AsrConfig, AsrMode, AsrModel, AsrPrecision, LocalTranslationModel, LocalTtsVoice,
    NoiseCancellationConfig, NoiseCancellationModel, ParapperConfig, SegmentationConfig,
    SpeechBackend, SpeechMapping, SpeechSourceKind, SttProfileConfig, SttProfileDisplayColor,
    SttProfileInputConfig, TranslationBackend, TranslationLanguage, TranslationMapping, TurnConfig,
    TurnDetector,
};
pub(super) use crate::model::catalog::{
    NamoTurnDetectorModel, asr_model_archive_integrity, asr_model_archive_name,
    asr_model_required_file_names, local_translation_model_required_file_names,
    local_tts_model_required_file_names, noise_cancellation_model_required_file_names,
};
pub(super) use std::{fs, path::Path, time::SystemTime};

pub(super) struct TestModelsRoot {
    path: std::path::PathBuf,
}

impl std::ops::Deref for TestModelsRoot {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl Drop for TestModelsRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn unique_test_models_root(name: &str) -> TestModelsRoot {
    let timestamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .expect("system clock should be after unix epoch")
        .as_nanos();
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("{name}-{}-{timestamp}", std::process::id()));
    TestModelsRoot { path }
}

pub(super) fn write_required_asr_model_files(
    root: &Path,
    model: AsrModel,
    precision: AsrPrecision,
) {
    let model_dir = default_asr_model_dir_from_root(root, model);
    fs::create_dir_all(&model_dir).expect("failed to create test ASR model dir");
    for file in asr_model_required_file_names(model, precision) {
        let path = model_dir.join(file);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("failed to create test ASR file parent");
        }
        fs::write(path, b"test").expect("failed to write test ASR model file");
    }
}

pub(super) fn stt_profile_for_model_assets(id: &str, model: AsrModel) -> SttProfileConfig {
    let mut asr = AsrConfig::default();
    asr.language = model.language();
    asr.model = model;
    asr.precision = model.default_precision();
    asr.enabled_models = vec![model];
    SttProfileConfig {
        id: id.to_owned(),
        name: id.to_owned(),
        enabled: true,
        neo_http_enabled: true,
        developer_http_enabled: true,
        display_color: SttProfileDisplayColor::Green,
        input: SttProfileInputConfig {
            kind: crate::config::SttProfileInputKind::DesktopAudio,
            device_host: None,
            device_id: None,
            device_name: None,
            channel_index: 0,
            volume_db: 0.0,
            muted: false,
        },
        noise_cancellation: NoiseCancellationConfig::default(),
        segmentation: SegmentationConfig::default(),
        turn: TurnConfig::default(),
        asr,
        delivery_profile_id: None,
    }
}
