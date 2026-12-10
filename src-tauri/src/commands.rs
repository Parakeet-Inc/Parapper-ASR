use std::fs;
#[cfg(not(any(target_os = "android", target_os = "ios")))]
use std::process::Command;

#[cfg(not(any(target_os = "android", target_os = "ios")))]
use tauri::Manager;
use tauri::{AppHandle, Emitter, State};
use tauri_plugin_dialog::DialogExt;

use crate::{
    audio::{
        DeviceInfo, collect_input_devices, collect_output_devices, open_system_audio_settings,
        request_system_audio_permission,
    },
    config::{ConfigPreset, LocalTranslationModel, ParapperConfig},
    connect::{
        SpeechRequest, YncPluginClient, detect_ync_plugin_http_port,
        detect_ync_text_input_http_port, query_current_mute_state, ync_text_input_http_available,
    },
    error_event::{ErrorSeverity, ParapperErrorPayload, ParapperErrorType, parapper_error_payload},
    hotword_reading,
    lan_captions::error::LanCaptionError,
    model::{
        ModelStatus, ensure_local_translation_model_downloaded, ensure_models_downloaded,
        local_translation_model_is_installed,
    },
    recognition::{RecognitionStartError, RecognitionStatus},
    state::{AppState, TranslationHttpListenerStatus},
};

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "tauri::command receives an owned String from the JS invoke payload"
)]
pub fn suggest_hotword_readings(surface: String) -> CommandResult<Vec<String>> {
    hotword_reading::suggest_hotword_readings(&surface)
        .map_err(|detail| command_error(ParapperErrorType::Config, detail))
}

type CommandResult<T> = Result<T, ParapperErrorPayload>;

#[tauri::command]
pub async fn start_lan_caption_receiver(
    handle: AppHandle,
    profile_id: String,
    bind_ip: String,
    browser_url: Option<String>,
) -> Result<serde_json::Value, LanCaptionError> {
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    {
        let slot = handle.state::<crate::lan_captions::ReceiverSlot>();
        let offer = slot
            .start(profile_id, &bind_ip, browser_url.as_deref(), handle.clone())
            .await
            .map_err(|error| {
                LanCaptionError::from_error(&error, LanCaptionError::ReceiverStartFailed)
            })?;
        serde_json::to_value(offer).map_err(|_| LanCaptionError::ReceiverStartFailed)
    }
    #[cfg(any(target_os = "android", target_os = "ios"))]
    {
        let _ = (handle, profile_id, bind_ip, browser_url);
        Err(LanCaptionError::ReceiverNotAvailable)
    }
}

#[tauri::command]
pub async fn stop_lan_caption_receiver(handle: AppHandle, profile_id: String) {
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    {
        handle
            .state::<crate::lan_captions::ReceiverSlot>()
            .stop(&profile_id, &handle)
            .await;
    }
    #[cfg(any(target_os = "android", target_os = "ios"))]
    let _ = (handle, profile_id);
}

#[tauri::command]
pub async fn lan_caption_receiver_status(
    handle: AppHandle,
    profile_id: String,
) -> Result<serde_json::Value, LanCaptionError> {
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    {
        let status = handle
            .state::<crate::lan_captions::ReceiverSlot>()
            .status(profile_id)
            .await;
        serde_json::to_value(status).map_err(|_| LanCaptionError::StatusFailed)
    }
    #[cfg(any(target_os = "android", target_os = "ios"))]
    {
        let _ = (handle, profile_id);
        Err(LanCaptionError::ReceiverNotAvailable)
    }
}

#[tauri::command]
pub async fn scan_lan_caption_offer(
    handle: AppHandle,
    name: String,
    color: crate::config::SttProfileDisplayColor,
    scanner_prompt: String,
) -> Result<bool, LanCaptionError> {
    #[cfg(target_os = "android")]
    {
        let profile = crate::lan_captions::protocol::ChildProfile {
            name,
            color: Some(color),
        };
        crate::lan_captions::sender::android::scan_and_connect(&handle, profile, &scanner_prompt)
            .await
            .map_err(|error| LanCaptionError::from_error(&error, LanCaptionError::ConnectFailed))
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = (handle, name, color, scanner_prompt);
        Ok(false)
    }
}

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Tauri injects an owned AppHandle"
)]
pub fn lan_caption_sender_connected(handle: AppHandle) -> bool {
    #[cfg(target_os = "android")]
    {
        use tauri::Manager;
        handle
            .state::<crate::lan_captions::sender::android::SenderSlot>()
            .connected()
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = handle;
        false
    }
}

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Tauri injects an owned AppHandle"
)]
pub fn disconnect_lan_caption_sender(handle: AppHandle) {
    #[cfg(target_os = "android")]
    crate::lan_captions::sender::android::disconnect(&handle);
    #[cfg(not(target_os = "android"))]
    let _ = handle;
}

#[cfg(target_os = "android")]
#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "Tauri injects an owned AppHandle"
)]
pub fn update_lan_caption_profile(
    handle: AppHandle,
    name: String,
    color: crate::config::SttProfileDisplayColor,
) -> Result<bool, LanCaptionError> {
    let profile = crate::lan_captions::protocol::ChildProfile {
        name,
        color: Some(color),
    };
    crate::lan_captions::sender::android::update_profile(&handle, profile)
        .map_err(|error| LanCaptionError::from_error(&error, LanCaptionError::ProfileUpdateFailed))
}

fn command_error(error_type: ParapperErrorType, detail: String) -> ParapperErrorPayload {
    parapper_error_payload(error_type, ErrorSeverity::Fatal, detail)
}

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "tauri::command が JS invoke payload から所有 String を受け取るため"
)]
pub fn open_external_url(url: String) -> CommandResult<()> {
    if !is_safe_external_url(&url) {
        return Err(command_error(
            ParapperErrorType::Unknown,
            format!("Unsupported external URL: {url}"),
        ));
    }

    open_url_with_platform(&url)
        .map(|_| ())
        .map_err(|err| command_error(ParapperErrorType::Unknown, err.to_string()))
}

fn is_safe_external_url(url: &str) -> bool {
    (url.starts_with("https://") || url.starts_with("http://"))
        && !url.chars().any(char::is_control)
}

#[cfg(target_os = "windows")]
fn open_url_with_platform(url: &str) -> std::io::Result<std::process::Child> {
    Command::new("rundll32")
        .arg("url.dll,FileProtocolHandler")
        .arg(url)
        .spawn()
}

#[cfg(target_os = "macos")]
fn open_url_with_platform(url: &str) -> std::io::Result<std::process::Child> {
    Command::new("open").arg(url).spawn()
}

#[cfg(all(
    unix,
    not(any(target_os = "macos", target_os = "android", target_os = "ios"))
))]
fn open_url_with_platform(url: &str) -> std::io::Result<std::process::Child> {
    Command::new("xdg-open").arg(url).spawn()
}

#[cfg(any(target_os = "android", target_os = "ios"))]
fn open_url_with_platform(_url: &str) -> std::io::Result<std::process::Child> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "External URL launch is unavailable on mobile",
    ))
}

#[tauri::command]
pub async fn get_config(state: State<'_, AppState>) -> CommandResult<ParapperConfig> {
    Ok(state.get_config().await)
}

#[tauri::command]
pub async fn save_config(
    handle: AppHandle,
    state: State<'_, AppState>,
    config: ParapperConfig,
) -> CommandResult<ParapperConfig> {
    let config = state
        .set_config(config)
        .await
        .map_err(|err| command_error(ParapperErrorType::Config, err.to_string()))?;
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    handle
        .state::<crate::lan_captions::ReceiverSlot>()
        .prune_profiles(&handle)
        .await;
    #[cfg(any(target_os = "android", target_os = "ios"))]
    let _ = handle;
    Ok(config)
}

#[tauri::command]
pub async fn reset_config(
    handle: AppHandle,
    state: State<'_, AppState>,
) -> CommandResult<ParapperConfig> {
    save_config(handle, state, ParapperConfig::default()).await
}

// 以下 3 つは sync コマンドで `State<'_, AppState>` を値で受け取るため、
// clippy::needless_pass_by_value の対象になる。tauri::command が要求する正規のシグネチャなので
// 偽陽性として #[expect] でマークする（必要なくなれば lint がそれ自身を warn してくれる）。
#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "tauri::command が要求する State<'_, T> の値渡しによる偽陽性"
)]
pub(crate) fn get_config_presets(state: State<'_, AppState>) -> CommandResult<Vec<ConfigPreset>> {
    state
        .config_presets()
        .map_err(|err| command_error(ParapperErrorType::Config, err.to_string()))
}

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "tauri::command が要求する State<'_, T> の値渡しによる偽陽性"
)]
pub(crate) fn save_config_preset(
    state: State<'_, AppState>,
    name: String,
    config: ParapperConfig,
) -> CommandResult<Vec<ConfigPreset>> {
    state
        .save_config_preset(name, config)
        .map_err(|err| command_error(ParapperErrorType::Config, err.to_string()))
}

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "tauri::command が要求する State<'_, T> の値渡しによる偽陽性"
)]
pub(crate) fn delete_config_preset(
    state: State<'_, AppState>,
    name: String,
) -> CommandResult<Vec<ConfigPreset>> {
    state
        .delete_config_preset(name)
        .map_err(|err| command_error(ParapperErrorType::Config, err.to_string()))
}

#[tauri::command]
pub fn get_audio_devices() -> Vec<DeviceInfo> {
    collect_input_devices()
}

#[tauri::command]
pub fn get_output_audio_devices() -> Vec<DeviceInfo> {
    collect_output_devices()
}

/// Requests the macOS System Audio Recording permission needed for speaker
/// (loopback) capture, showing the system prompt if the decision is pending.
/// Returns `true` if capture is allowed. On non-macOS platforms this is a no-op
/// that returns `true`.
#[tauri::command]
pub async fn request_loopback_audio_permission() -> CommandResult<bool> {
    tauri::async_runtime::spawn_blocking(|| request_system_audio_permission().is_granted())
        .await
        .map_err(|err| command_error(ParapperErrorType::AudioInput, err.to_string()))
}

/// Opens the System Settings pane where the System Audio Recording permission can
/// be granted manually (used when the prompt was previously dismissed/denied).
#[tauri::command]
pub fn open_system_audio_permission_settings() {
    open_system_audio_settings();
}

#[tauri::command]
pub fn find_neo_http_port() -> Option<u16> {
    if !ParapperConfig::neo_http_supported() {
        return None;
    }
    detect_ync_text_input_http_port()
}

#[tauri::command]
pub fn find_ync_plugin_http_port() -> Option<u16> {
    if !ParapperConfig::neo_http_supported() {
        return None;
    }
    detect_ync_plugin_http_port()
}

#[tauri::command]
pub fn check_neo_http_available(neo_http_enabled: bool, neo_http_port: u16) -> bool {
    if !ParapperConfig::neo_http_supported() {
        return true;
    }
    if !neo_http_enabled {
        return true;
    }
    ync_text_input_http_available(neo_http_port)
}

#[tauri::command]
pub fn check_vrchat_oscquery_available(vrc_osc_micmute: bool) -> bool {
    if !ParapperConfig::vrc_osc_supported() {
        return true;
    }
    if !vrc_osc_micmute {
        return true;
    }
    query_current_mute_state().is_ok()
}

#[tauri::command]
pub async fn fetch_neo_voice_list(port: u16) -> CommandResult<Vec<String>> {
    ensure_neo_commands_supported()?;
    tauri::async_runtime::spawn_blocking(move || {
        let mut client = YncPluginClient::for_command(port)
            .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))?;
        client
            .voice_list("voice-list")
            .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))
    })
    .await
    .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))?
}

#[tauri::command]
pub async fn neo_speech_stop(port: u16) -> CommandResult<()> {
    ensure_neo_commands_supported()?;
    tauri::async_runtime::spawn_blocking(move || {
        let mut client = YncPluginClient::for_speech(port)
            .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))?;
        client
            .speech_stop("speech-stop")
            .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))
    })
    .await
    .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))?
}

#[tauri::command]
pub async fn neo_speech_test(port: u16, talker: String, text: String) -> CommandResult<()> {
    ensure_neo_commands_supported()?;
    tauri::async_runtime::spawn_blocking(move || {
        let mut client = YncPluginClient::for_command(port)
            .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))?;
        let response = client
            .speech(SpeechRequest {
                id: "speech-test",
                text: &text,
                talker: &talker,
                volume: 1.0,
            })
            .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))?;
        if response.id != "speech-test" {
            log::warn!(
                "YNC speech test response id differs: request=speech-test, response={}",
                response.id
            );
        }
        Ok(())
    })
    .await
    .map_err(|err| command_error(ParapperErrorType::NeoHttp, err.to_string()))?
}

fn ensure_neo_commands_supported() -> CommandResult<()> {
    if cfg!(target_os = "android") {
        return Err(command_error(
            ParapperErrorType::NeoHttp,
            "Yukari Connect integration is unavailable on Android".to_owned(),
        ));
    }
    Ok(())
}

#[tauri::command]
pub async fn get_model_status(state: State<'_, AppState>) -> CommandResult<ModelStatus> {
    let config = state
        .runtime_config_snapshot()
        .map_err(|err| command_error(ParapperErrorType::Config, err.to_string()))?;
    Ok(state.model_status(&config))
}

#[tauri::command]
pub async fn has_any_model_installed(state: State<'_, AppState>) -> CommandResult<bool> {
    state
        .has_any_model_installed()
        .map_err(|err| command_error(ParapperErrorType::ModelDownload, err.to_string()))
}

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "tauri::command requires State<'_, T> by value"
)]
pub fn get_translation_http_listener_status(
    state: State<'_, AppState>,
) -> TranslationHttpListenerStatus {
    state.translation_http_listener_status()
}

#[tauri::command]
#[expect(
    clippy::needless_pass_by_value,
    reason = "tauri::command requires State<'_, T> by value"
)]
pub fn start_translation_http_listener(
    handle: AppHandle,
    state: State<'_, AppState>,
    port: u16,
    local_model: LocalTranslationModel,
) -> CommandResult<TranslationHttpListenerStatus> {
    state
        .start_translation_http_listener(handle, port, local_model)
        .map_err(|err| command_error(ParapperErrorType::Config, err.to_string()))
}

#[tauri::command]
pub async fn stop_translation_http_listener(
    state: State<'_, AppState>,
) -> CommandResult<TranslationHttpListenerStatus> {
    state
        .stop_translation_http_listener()
        .await
        .map_err(|err| command_error(ParapperErrorType::Unknown, err.to_string()))
}

#[tauri::command]
pub async fn download_models(
    handle: AppHandle,
    config: ParapperConfig,
) -> CommandResult<ModelStatus> {
    ensure_models_downloaded(&handle, &config)
        .await
        .map_err(|err| command_error(ParapperErrorType::ModelDownload, err.to_string()))
}

#[tauri::command]
pub async fn get_local_translation_model_installed(
    handle: AppHandle,
    model: LocalTranslationModel,
) -> CommandResult<bool> {
    local_translation_model_is_installed(&handle, model)
        .map_err(|err| command_error(ParapperErrorType::ModelDownload, err.to_string()))
}

#[tauri::command]
pub async fn download_local_translation_model(
    handle: AppHandle,
    model: LocalTranslationModel,
) -> CommandResult<bool> {
    ensure_local_translation_model_downloaded(&handle, model)
        .await
        .map_err(|err| command_error(ParapperErrorType::ModelDownload, err.to_string()))?;
    local_translation_model_is_installed(&handle, model)
        .map_err(|err| command_error(ParapperErrorType::ModelDownload, err.to_string()))
}

#[tauri::command]
pub async fn save_recognition_csv(
    handle: AppHandle,
    default_file_name: String,
    content: String,
) -> CommandResult<Option<String>> {
    let Some(path) = handle
        .dialog()
        .file()
        .set_title("認識ログをCSVで保存")
        .set_file_name(default_file_name)
        .add_filter("CSV", &["csv"])
        .blocking_save_file()
    else {
        return Ok(None);
    };
    let path = path.into_path().map_err(|err| {
        command_error(
            ParapperErrorType::FileSave,
            format!("Invalid save path: {err}"),
        )
    })?;
    fs::write(&path, content).map_err(|err| {
        command_error(
            ParapperErrorType::FileSave,
            format!("Failed to write file {}: {err}", path.display()),
        )
    })?;
    Ok(Some(path.display().to_string()))
}

#[tauri::command]
pub async fn save_asr_input_wav(
    handle: AppHandle,
    default_file_name: String,
    content: Vec<u8>,
) -> CommandResult<Option<String>> {
    let Some(path) = handle
        .dialog()
        .file()
        .set_title("ASR入力音声をWAVで保存")
        .set_file_name(default_file_name)
        .add_filter("WAV", &["wav"])
        .blocking_save_file()
    else {
        return Ok(None);
    };
    let path = path.into_path().map_err(|err| {
        command_error(
            ParapperErrorType::FileSave,
            format!("Invalid save path: {err}"),
        )
    })?;
    fs::write(&path, content).map_err(|err| {
        command_error(
            ParapperErrorType::FileSave,
            format!("Failed to write file {}: {err}", path.display()),
        )
    })?;
    Ok(Some(path.display().to_string()))
}

#[tauri::command]
pub async fn get_recognition_status(
    state: State<'_, AppState>,
) -> CommandResult<RecognitionStatus> {
    Ok(state.get_recognition_status().await)
}

#[tauri::command]
pub async fn start_recognition(
    handle: AppHandle,
    state: State<'_, AppState>,
) -> CommandResult<RecognitionStatus> {
    #[cfg(target_os = "android")]
    let status = crate::android_microphone::start_recognition(&handle, &state).await?;
    #[cfg(not(target_os = "android"))]
    let status = state
        .start_audio_input(handle.clone())
        .await
        .map_err(|error| recognition_start_error(&error))?;
    handle
        .emit("parapper://status", status)
        .map_err(|err| command_error(ParapperErrorType::Unknown, err.to_string()))?;
    Ok(status)
}

pub(crate) fn recognition_start_error(error: &RecognitionStartError) -> ParapperErrorPayload {
    let error_type = match error {
        RecognitionStartError::Asr(_) => ParapperErrorType::Asr,
        RecognitionStartError::Busy => ParapperErrorType::RecognitionBusy,
        RecognitionStartError::AudioInput(_) => ParapperErrorType::AudioInput,
    };
    command_error(error_type, error.to_string())
}

#[cfg(target_os = "android")]
#[tauri::command]
pub async fn open_microphone_permission_settings(handle: AppHandle) -> CommandResult<()> {
    crate::android_microphone::open_settings(&handle)
        .await
        .map_err(|err| command_error(ParapperErrorType::AudioInput, err.to_string()))
}

#[tauri::command]
pub async fn stop_recognition(
    handle: AppHandle,
    state: State<'_, AppState>,
) -> CommandResult<RecognitionStatus> {
    #[cfg(target_os = "android")]
    let status = crate::android_microphone::stop_recognition(&handle, &state).await;
    #[cfg(not(target_os = "android"))]
    let status = stop_recognition_input(&handle, &state).await;
    handle
        .emit("parapper://status", status)
        .map_err(|err| command_error(ParapperErrorType::Unknown, err.to_string()))?;
    Ok(status)
}

pub(crate) async fn stop_recognition_input(
    handle: &AppHandle,
    state: &AppState,
) -> RecognitionStatus {
    state.stop_audio_input(handle).await
}
