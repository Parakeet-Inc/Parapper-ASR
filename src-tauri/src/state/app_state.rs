use super::{TranslationHttpListenerStatus, recognition_session::RecognitionSessionSlot};
use crate::{
    config::ParapperConfig,
    model::{ModelStatus, any_model_installed_in, model_status_from_root, models_root},
    recognition::{
        RecognitionStatus, RunningRecognitionInput, RuntimeConfigState, StreamingRecognitionServer,
    },
    translation::TranslationHttpListener,
};
use anyhow::{Context, Result};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex as StdMutex},
};
use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::{DialogExt, MessageDialogKind};
use tokio::sync::Mutex;

pub struct AppState {
    pub(super) config_path: PathBuf,
    pub(super) config_presets_path: PathBuf,
    pub(super) models_root: PathBuf,
    pub(super) config: Mutex<ParapperConfig>,
    pub(super) runtime_config: Arc<RuntimeConfigState>,
    pub(super) recognition_status: Mutex<RecognitionStatus>,
    pub(super) recognition_session: Mutex<RecognitionSessionSlot<RunningRecognitionInput>>,
    pub(super) streaming_recognition_server: Mutex<Option<StreamingRecognitionServer>>,
    pub(super) translation_http_listener: StdMutex<Option<TranslationHttpListener>>,
    pub(super) translation_http_listener_status: StdMutex<TranslationHttpListenerStatus>,
}

impl AppState {
    pub fn build(handle: &AppHandle) -> Result<Self> {
        let app_config_dir = handle
            .path()
            .app_config_dir()
            .context("Failed to resolve app config dir")?;
        let config_path = app_config_dir.join("config.json");
        let config_presets_path = app_config_dir.join("config-presets.json");
        let models_root = models_root(handle)?;
        let (config, backup) = ParapperConfig::load_for_startup(&config_path)?;
        if let Some(backup) = backup {
            handle
                .dialog()
                .message(format!(
                    "Parapper opened with default settings because the saved settings could not be loaded. A backup is available at {}",
                    backup.display()
                ))
                .title("Parapper")
                .kind(MessageDialogKind::Warning)
                .show(|_| {});
        }
        Ok(Self {
            config_path,
            config_presets_path,
            models_root,
            runtime_config: Arc::new(RuntimeConfigState::new(config.clone())),
            config: Mutex::new(config),
            recognition_status: Mutex::new(RecognitionStatus::Idle),
            recognition_session: Mutex::new(RecognitionSessionSlot::default()),
            streaming_recognition_server: Mutex::new(None),
            translation_http_listener: StdMutex::new(None),
            translation_http_listener_status: StdMutex::new(
                TranslationHttpListenerStatus::default(),
            ),
        })
    }

    pub fn model_status(&self, config: &ParapperConfig) -> ModelStatus {
        model_status_from_root(&self.models_root, config)
    }

    pub fn runtime_config_snapshot(&self) -> Result<ParapperConfig> {
        self.runtime_config.snapshot()
    }

    pub fn has_any_model_installed(&self) -> Result<bool> {
        if !self.models_root.try_exists()? {
            return Ok(false);
        }
        Ok(any_model_installed_in(&self.models_root))
    }
}
