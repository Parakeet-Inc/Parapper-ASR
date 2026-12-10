use std::{net::SocketAddrV4, time::Duration};

use anyhow::{Context, Result, ensure};
use parapper_stt_engine::RecognizedTurn;
use serde::Serialize;
use wtransport::{ClientConfig, Connection, Endpoint, SendStream, endpoint::ConnectOptions};

use crate::lan_captions::error::LanCaptionError;
use crate::lan_captions::protocol::{
    CaptionFrame, CaptionRecognition, ChildProfile, ChildProfileUpdate, MAX_FRAME_BYTES,
    NATIVE_PAGE, PROFILE_HEADER, is_lan_address, native_offer_supports_recognition,
};

struct PairingOffer<'a> {
    address: SocketAddrV4,
    token: &'a str,
    hash: [u8; 32],
}

impl<'a> PairingOffer<'a> {
    fn parse(qr: &'a str) -> Result<Self> {
        let invalid = LanCaptionError::InvalidNativeQr;
        let (_, fragment) = qr
            .split_once('#')
            .filter(|(uri, _)| *uri == NATIVE_PAGE)
            .context(invalid)?;
        let (address, remainder) = fragment
            .strip_prefix("parapper-lan=1&pc=")
            .and_then(|body| body.split_once("&pin="))
            .context(invalid)?;
        let (hash, token) = remainder.split_once("&token=").context(invalid)?;
        let address: SocketAddrV4 = address.parse().context(invalid)?;
        ensure!(
            is_lan_address(*address.ip()) && address.port() != 0,
            LanCaptionError::InvalidLanAddress
        );
        ensure!(
            token.len() == 32 && token.bytes().all(|byte| byte.is_ascii_hexdigit()),
            LanCaptionError::InvalidQr
        );
        let hash: [u8; 32] = hash
            .split(':')
            .map(|hex| {
                ensure!(
                    hex.len() == 2 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()),
                    invalid
                );
                Ok(u8::from_str_radix(hex, 16)?)
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!(invalid))?;
        Ok(Self {
            address,
            token,
            hash,
        })
    }
}

pub(crate) struct CaptionSender {
    connection: Connection,
    pub(crate) stream: SendStream,
    turn: u64,
    sequence: u64,
    supports_recognition: bool,
    supports_profile_updates: bool,
    last: Option<(u64, u64)>,
}

impl CaptionSender {
    pub(crate) async fn connect(qr: &str, profile: &ChildProfile) -> Result<Self> {
        let offer = PairingOffer::parse(qr)?;
        let supports_recognition = native_offer_supports_recognition(offer.token);
        let supports_profile_updates =
            supports_recognition && offer.token.bytes().any(|byte| byte.is_ascii_uppercase());
        profile.validate()?;
        let profile = profile.encode()?;
        tokio::time::timeout(Duration::from_secs(12), async {
            let client = Endpoint::client(
                ClientConfig::builder()
                    .with_bind_default()
                    .with_server_certificate_hashes([wtransport::tls::Sha256Digest::new(
                        offer.hash,
                    )])
                    .keep_alive_interval(Some(Duration::from_secs(5)))
                    .build(),
            )?;
            let url = format!("https://{}/captions/{}", offer.address, offer.token);
            let connection = client
                .connect(
                    ConnectOptions::builder(url)
                        .add_header("origin", NATIVE_PAGE)
                        .add_header(PROFILE_HEADER, profile)
                        .build(),
                )
                .await?;
            let stream = connection.open_uni().await?.await?;
            Ok::<_, anyhow::Error>(Self {
                connection,
                stream,
                turn: 0,
                sequence: 0,
                supports_recognition,
                supports_profile_updates,
                last: None,
            })
        })
        .await
        .context(LanCaptionError::ConnectTimeout)?
        .context(LanCaptionError::ConnectFailed)
    }

    pub(crate) async fn send(&mut self, output: &RecognizedTurn) -> Result<()> {
        let source = output.meta.source();
        let key = (source.turn_session_id, source.turn_id);
        if self.last != Some(key) {
            self.turn += 1;
            self.last = Some(key);
        }
        self.sequence += 1;
        let frame = CaptionFrame {
            turn_id: self.turn,
            sequence: self.sequence,
            is_final: output.meta.is_final,
            text: output.text.clone(),
            profile: None,
            recognition: self
                .supports_recognition
                .then(|| CaptionRecognition::from_output(output)),
        };
        self.write_message(&frame).await
    }

    pub(crate) async fn update_profile(&mut self, profile: ChildProfile) -> Result<()> {
        if self.supports_profile_updates {
            profile.validate()?;
            self.write_message(&ChildProfileUpdate { profile }).await?;
        }
        Ok(())
    }

    async fn write_message(&mut self, message: &impl Serialize) -> Result<()> {
        let mut data = serde_json::to_vec(message)?;
        data.push(b'\n');
        ensure!(data.len() <= MAX_FRAME_BYTES, "Caption is too large");
        self.stream.write_all(&data).await?;
        Ok(())
    }
}

impl Drop for CaptionSender {
    fn drop(&mut self) {
        self.connection
            .close(wtransport::VarInt::from_u32(0), b"ended");
    }
}

#[cfg(target_os = "android")]
pub(crate) mod android {
    use std::sync::Mutex;

    use serde::Deserialize;
    use tauri::{
        AppHandle, Emitter, Manager, Wry,
        plugin::{Builder, PluginHandle, TauriPlugin},
    };
    use tokio::sync::{mpsc, oneshot, watch};

    use super::{CaptionSender, ChildProfile, LanCaptionError, RecognizedTurn, Result, ensure};
    use anyhow::Context;

    const STATE_EVENT: &str = "parapper://lan-caption-sender";

    #[derive(Default)]
    pub(crate) struct SenderSlot(Mutex<Option<ActiveSender>>);

    struct ActiveSender {
        captions: mpsc::Sender<RecognizedTurn>,
        profile: Option<watch::Sender<ChildProfile>>,
        _stop: oneshot::Sender<()>,
    }

    impl SenderSlot {
        pub(crate) fn connected(&self) -> bool {
            self.0.lock().expect("caption sender lock").is_some()
        }
    }

    struct Scanner(PluginHandle<Wry>);

    pub(crate) fn scanner_plugin() -> TauriPlugin<Wry> {
        Builder::new("caption-scanner")
            .setup(|app, api| {
                app.manage(Scanner(api.register_android_plugin(
                    "com.parakeet_inc.parapper",
                    "CaptionScannerPlugin",
                )?));
                Ok(())
            })
            .build()
    }

    #[derive(Deserialize)]
    struct ScanResult {
        value: Option<String>,
        #[serde(default, rename = "cameraPermissionDenied")]
        camera_permission_denied: bool,
    }

    pub(crate) async fn scan_and_connect(
        handle: &AppHandle,
        profile: ChildProfile,
        scanner_prompt: &str,
    ) -> Result<bool> {
        profile.validate()?;
        let result: ScanResult = handle
            .state::<Scanner>()
            .0
            .run_mobile_plugin_async("scan", serde_json::json!({ "prompt": scanner_prompt }))
            .await
            .context(LanCaptionError::ScannerUnavailable)?;
        ensure!(
            !result.camera_permission_denied,
            LanCaptionError::CameraPermissionDenied
        );
        let Some(qr) = result.value else {
            return Ok(false);
        };
        let mut sender = CaptionSender::connect(&qr, &profile).await?;
        let supports_profile_updates = sender.supports_profile_updates;
        let (profile, mut profile_changes) = watch::channel(profile);
        let (captions, mut rx) = mpsc::channel(128);
        let (stop, stopped) = oneshot::channel();
        let state = handle.state::<SenderSlot>();
        let mut slot = state.0.lock().expect("caption sender lock");
        ensure!(slot.is_none(), LanCaptionError::AlreadyConnected);
        *slot = Some(ActiveSender {
            captions: captions.clone(),
            profile: supports_profile_updates.then_some(profile),
            _stop: stop,
        });
        let _ = handle.emit(STATE_EVENT, true);
        let app = handle.clone();
        tokio::spawn(async move {
            let connection = sender.connection.clone();
            let send = async {
                loop {
                    let result = tokio::select! {
                        biased;
                        Ok(()) = profile_changes.changed(), if supports_profile_updates => {
                            let profile = profile_changes.borrow_and_update().clone();
                            sender.update_profile(profile).await
                        }
                        output = rx.recv() => {
                            let Some(output) = output else { break; };
                            sender.send(&output).await
                        }
                    };
                    if result.is_err() {
                        break;
                    }
                }
            };
            tokio::select! {
                () = send => {},
                _ = connection.closed() => {},
                _ = stopped => {},
            }
            drop(sender);
            let state = app.state::<SenderSlot>();
            let mut slot = state.0.lock().expect("caption sender lock");
            if slot
                .as_ref()
                .is_some_and(|active| active.captions.same_channel(&captions))
            {
                slot.take();
                let _ = app.emit(STATE_EVENT, false);
            }
        });
        Ok(true)
    }

    pub(crate) fn update_profile(handle: &AppHandle, profile: ChildProfile) -> Result<bool> {
        profile.validate()?;
        let state = handle.state::<SenderSlot>();
        let slot = state.0.lock().expect("caption sender lock");
        let Some(active) = slot.as_ref() else {
            return Ok(true);
        };
        let Some(updates) = &active.profile else {
            return Ok(false);
        };
        updates.send_if_modified(|current| {
            if *current == profile {
                return false;
            }
            *current = profile;
            true
        });
        Ok(true)
    }

    pub(crate) fn disconnect(handle: &AppHandle) {
        let state = handle.state::<SenderSlot>();
        let mut slot = state.0.lock().expect("caption sender lock");
        slot.take();
        let _ = handle.emit(STATE_EVENT, false);
    }

    pub(crate) fn publish(handle: &AppHandle, output: &RecognizedTurn) {
        let Some(state) = handle.try_state::<SenderSlot>() else {
            return;
        };
        let mut slot = state.0.lock().expect("caption sender lock");
        if let Some(active) = slot.as_ref() {
            // Keep recognition running locally if the peer stops reading.
            if active.captions.try_send(output.clone()).is_err() {
                slot.take();
                let _ = handle.emit(STATE_EVENT, false);
            }
        }
    }
}
