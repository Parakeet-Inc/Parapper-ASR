use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub root_dir: String,
    pub vad: ModelAssetStatus,
    pub asr: ModelAssetStatus,
    pub japanese_morph: Option<ModelAssetStatus>,
    pub language_id: Option<ModelAssetStatus>,
    pub turn_detectors: Vec<ModelAssetStatus>,
    pub tts: Vec<ModelAssetStatus>,
    pub local_translation: Option<ModelAssetStatus>,
    pub noise_cancellation: Option<ModelAssetStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAssetStatus {
    pub installed: bool,
    pub preparing: bool,
    pub path: String,
}

impl ModelAssetStatus {
    pub(super) fn new(path: &Path, installed: bool) -> Self {
        Self {
            installed,
            preparing: false,
            path: path.display().to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDownloadProgress {
    pub file_name: String,
    pub file_index: usize,
    pub total_files: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub progress: f64,
    pub finished: bool,
}
