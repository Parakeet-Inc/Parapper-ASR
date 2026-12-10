mod asset_paths;
mod download_plan;
mod install;
mod progress_status;
mod selection;
mod status;
mod transfer;

pub use asset_paths::{
    asr_model_dir_for, asr_model_dir_from_root, default_asr_model_dir_from_root,
    language_id_model_dir, local_translation_model_dir, local_translation_model_dir_from_root,
    local_tts_model_dir, local_tts_model_dir_from_root, models_root,
    namo_turn_detector_model_dir_from_root, noise_cancellation_model_dir,
    noise_cancellation_model_dir_from_root, vad_model_path, vad_model_path_from_root,
};
pub use download_plan::{ensure_local_translation_model_downloaded, ensure_models_downloaded};
pub use progress_status::{ModelAssetStatus, ModelDownloadProgress, ModelStatus};
pub use status::{
    any_model_installed_in, local_translation_model_is_installed, model_status,
    model_status_from_root,
};

#[cfg(test)]
mod tests;
