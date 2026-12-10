use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Listener, Manager, Wry, ipc::Channel, plugin::PluginHandle};
use tokio::sync::{Mutex, watch};

use crate::{
    audio::MissingInputDevice,
    commands::{recognition_start_error, stop_recognition_input},
    error_event::{ErrorSeverity, ParapperErrorPayload, ParapperErrorType, parapper_error_payload},
    recognition::{RecognitionStartError, RecognitionStatus},
    state::AppState,
};

struct MicrophonePlugin {
    handle: PluginHandle<Wry>,
    session: Mutex<ServiceSession>,
    on_stopped: Channel<u32>,
    notification_preview: watch::Sender<Option<NotificationPreview>>,
}

#[derive(Default)]
struct ServiceSession {
    active: Option<u32>,
    generation: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StartService<'a> {
    generation: u32,
    on_stopped: &'a Channel<u32>,
}

#[derive(Clone, Serialize)]
struct NotificationPreview {
    generation: u32,
    text: String,
}

pub(crate) fn init() -> tauri::plugin::TauriPlugin<Wry> {
    tauri::plugin::Builder::new("android-microphone")
        .setup(|app, api| {
            let handle = api.register_android_plugin(
                "com.parakeet_inc.parapper",
                "MicrophonePermissionPlugin",
            )?;
            let (notification_preview, previews) = watch::channel(None);
            let app_handle = app.clone();
            app.manage(MicrophonePlugin {
                handle,
                session: Mutex::default(),
                on_stopped: Channel::new(move |message| {
                    let generation = message.deserialize::<u32>()?;
                    stop_generation(app_handle.clone(), generation);
                    Ok(())
                }),
                notification_preview,
            });
            tauri::async_runtime::spawn(update_notification(app.clone(), previews));
            let app_handle = app.clone();
            app.listen("parapper://error", move |event| {
                let Ok(payload) = serde_json::from_str::<ParapperErrorPayload>(event.payload())
                else {
                    return;
                };
                if payload.severity != ErrorSeverity::Fatal
                    || !matches!(
                        payload.error_type,
                        ParapperErrorType::AudioInput
                            | ParapperErrorType::Resampler
                            | ParapperErrorType::Vad
                            | ParapperErrorType::Asr
                    )
                {
                    return;
                }
                let plugin = app_handle.state::<MicrophonePlugin>();
                // Startup owns this lock and handles its own errors. Likewise,
                // failures raised during shutdown must not stop the next session.
                let generation = plugin
                    .session
                    .try_lock()
                    .ok()
                    .and_then(|session| session.active);
                if let Some(generation) = generation {
                    stop_generation(app_handle.clone(), generation);
                }
            });
            Ok(())
        })
        .build()
}

pub(crate) fn publish_notification_preview(app: &AppHandle, text: String) {
    let plugin = app.state::<MicrophonePlugin>();
    let generation = plugin
        .session
        .try_lock()
        .ok()
        .and_then(|session| session.active);
    if let Some(generation) = generation {
        let _ = plugin
            .notification_preview
            .send(Some(NotificationPreview { generation, text }));
    }
}

async fn update_notification(
    app: AppHandle,
    mut previews: watch::Receiver<Option<NotificationPreview>>,
) {
    while previews.changed().await.is_ok() {
        let preview = previews.borrow_and_update().clone();
        let Some(preview) = preview else { continue };
        let plugin = app.state::<MicrophonePlugin>();
        if let Err(error) = plugin
            .handle
            .run_mobile_plugin_async::<()>("updateRecognitionPreview", preview)
            .await
        {
            log::warn!("Could not update Android speech recognition notification: {error}");
        }
        // Retain only the latest result during bursts and stay below Android's
        // notification update rate limit without blocking speech recognition.
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MicrophonePermission {
    Granted,
    Denied,
    SettingsRequired,
}

fn plugin_error(error: impl std::fmt::Display) -> ParapperErrorPayload {
    parapper_error_payload(
        ParapperErrorType::AudioInput,
        ErrorSeverity::Fatal,
        error.to_string(),
    )
}

pub(crate) async fn start_recognition(
    app: &AppHandle,
    state: &AppState,
) -> Result<RecognitionStatus, ParapperErrorPayload> {
    let plugin = app.state::<MicrophonePlugin>();
    let mut session = plugin.session.lock().await;
    if session.active.is_some() {
        return Ok(state.get_recognition_status().await);
    }

    let permission: MicrophonePermission = plugin
        .handle
        .run_mobile_plugin_async("requestMicrophone", ())
        .await
        .map_err(plugin_error)?;
    let error_type = match permission {
        MicrophonePermission::Granted => None,
        MicrophonePermission::Denied => Some(ParapperErrorType::MicrophonePermissionDenied),
        MicrophonePermission::SettingsRequired => {
            Some(ParapperErrorType::MicrophonePermissionSettings)
        }
    };
    if let Some(error_type) = error_type {
        return Err(ParapperErrorPayload::new(
            error_type,
            ErrorSeverity::Warning,
            None,
        ));
    }

    if let Err(error) = plugin
        .handle
        .run_mobile_plugin_async::<()>("requestNotificationPermission", ())
        .await
    {
        log::warn!("Could not request Android notification permission: {error}");
    }

    session.generation = session.generation.wrapping_add(1).max(1);
    let generation = session.generation;
    let started = tokio::time::timeout(
        Duration::from_secs(8),
        plugin.handle.run_mobile_plugin_async::<()>(
            "startRecognitionService",
            StartService {
                generation,
                on_stopped: &plugin.on_stopped,
            },
        ),
    )
    .await;
    match started {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            stop_service(&plugin).await;
            return Err(plugin_error(error));
        }
        Err(error) => {
            stop_service(&plugin).await;
            return Err(plugin_error(format!(
                "Speech recognition service did not start: {error}"
            )));
        }
    }

    match state.start_audio_input(app.clone()).await {
        Ok(status) => {
            session.active = Some(generation);
            Ok(status)
        }
        Err(error) => {
            stop_service(&plugin).await;
            if let RecognitionStartError::AudioInput(cause) = &error
                && let Some(missing) = cause.downcast_ref::<MissingInputDevice>()
            {
                match state.switch_missing_input_to_default(missing).await {
                    Ok(true) => {
                        log::warn!("Switched to the system default microphone after {missing}");
                        return Err(ParapperErrorPayload::new(
                            ParapperErrorType::MicrophoneUnavailable,
                            ErrorSeverity::Fatal,
                            None,
                        ));
                    }
                    Ok(false) => {}
                    Err(error) => {
                        return Err(parapper_error_payload(
                            ParapperErrorType::Config,
                            ErrorSeverity::Fatal,
                            format!("{missing}; could not save the system default: {error}"),
                        ));
                    }
                }
            }
            Err(recognition_start_error(&error))
        }
    }
}

async fn stop_service(plugin: &MicrophonePlugin) {
    let _ = plugin.notification_preview.send(None);
    if let Err(error) = plugin
        .handle
        .run_mobile_plugin_async::<()>("stopRecognitionService", ())
        .await
    {
        log::warn!("Could not stop Android speech recognition service: {error}");
    }
}

pub(crate) async fn stop_recognition(app: &AppHandle, state: &AppState) -> RecognitionStatus {
    let plugin = app.state::<MicrophonePlugin>();
    let mut session = plugin.session.lock().await;
    let status = stop_recognition_input(app, state).await;
    if session.active.take().is_some() {
        stop_service(&plugin).await;
    }
    status
}

fn stop_generation(app: AppHandle, generation: u32) {
    tauri::async_runtime::spawn(async move {
        let plugin = app.state::<MicrophonePlugin>();
        let mut session = plugin.session.lock().await;
        if session.active != Some(generation) {
            return;
        }
        session.active = None;
        let status = stop_recognition_input(&app, &app.state::<AppState>()).await;
        stop_service(&plugin).await;
        if let Err(error) = app.emit("parapper://status", status) {
            log::warn!("Could not publish Android speech recognition status: {error}");
        }
    });
}

pub(crate) async fn open_settings(
    app: &AppHandle,
) -> Result<(), tauri::plugin::mobile::PluginInvokeError> {
    app.state::<MicrophonePlugin>()
        .handle
        .run_mobile_plugin_async("openMicrophoneSettings", ())
        .await
}
