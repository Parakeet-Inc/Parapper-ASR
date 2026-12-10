use std::{
    collections::HashMap,
    net::{Ipv4Addr, SocketAddr},
    sync::{Arc, Mutex as StdMutex},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use parapper_stt_engine::SourceIdentitySnapshot;
use serde::Serialize;
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager};
use tokio::{
    sync::{Mutex, oneshot, watch},
    task::JoinHandle,
};
use uuid::Uuid;

use super::{delivery::deliver_with_config, stream::serve_children};
use crate::{
    config::{ParapperConfig, SttProfileInputKind},
    lan_captions::{
        error::LanCaptionError,
        pairing::{
            browser_offer_fragment, offer_fragment, pairing_page, qr_svg, select_receiver_ip,
        },
    },
    recognition::take_next_turn_session_id,
    state::AppState,
};

pub(super) const OFFER_TTL: Duration = Duration::from_mins(5);
pub(in crate::lan_captions) const SOURCE_ID: &str = "lan-caption";
const STATE_EVENT: &str = "parapper://lan-caption-state";
pub(super) type Pairings = StdMutex<HashMap<String, ProfileOffer>>;

#[derive(Serialize)]
pub(crate) struct Offer {
    qr_path: String,
    qr_size: usize,
    address: String,
    valid_for_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct ReceiverStatus {
    pub(super) profile_id: String,
    pub(super) running: bool,
    pub(super) connected: bool,
}

impl ReceiverStatus {
    pub(crate) fn stopped(profile_id: String) -> Self {
        Self {
            profile_id,
            running: false,
            connected: false,
        }
    }

    pub(super) fn for_profile(profile_id: &str, pairings: &Pairings) -> Self {
        let pairings = pairings.lock().expect("LAN pairing lock");
        let Some(profile) = pairings.get(profile_id) else {
            return Self::stopped(profile_id.to_owned());
        };
        Self {
            profile_id: profile_id.to_owned(),
            running: true,
            connected: profile.disconnect.receiver_count() > 0,
        }
    }
}

#[derive(Default)]
pub(crate) struct ReceiverSlot {
    pub(super) receiver: Mutex<Option<Receiver>>,
    pub(crate) recognition_control: Mutex<()>,
    reception: watch::Sender<Option<u64>>,
}

pub(super) struct Receiver {
    pub(super) endpoint: quinn::Endpoint,
    pub(super) certificate: ReceiverCertificate,
    pub(super) pairings: Arc<Pairings>,
    stop: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

impl Receiver {
    fn new(
        endpoint: quinn::Endpoint,
        certificate: ReceiverCertificate,
        reception: watch::Receiver<Option<u64>>,
        handle: AppHandle,
    ) -> Self {
        let pairings = Arc::new(Pairings::default());
        let (stop, stopped) = oneshot::channel();
        let publish = handle.clone();
        let task = tokio::spawn(serve_children(
            endpoint.clone(),
            pairings.clone(),
            stopped,
            reception,
            move || {
                let handle = publish.clone();
                let mut draft_config = None;
                move |output| {
                    let Ok(config) = handle.state::<AppState>().runtime_config_snapshot() else {
                        return;
                    };
                    deliver_with_config(&handle, config, &output, &mut draft_config);
                }
            },
            move |status| {
                let _ = handle.emit(STATE_EVENT, status);
            },
        ));
        Self {
            endpoint,
            certificate,
            pairings,
            stop,
            task,
        }
    }

    fn certificate_for_offer(
        &mut self,
        ip: Ipv4Addr,
        now: time::OffsetDateTime,
    ) -> Result<ReceiverCertificate> {
        if self.certificate.offer_ttl(now).is_none() {
            let (config, certificate) = server_config(ip, now)?;
            self.endpoint.set_server_config(Some(config));
            self.certificate = certificate;
            log::info!("LAN subtitles: refreshed receiver certificate");
        }
        Ok(self.certificate)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReceiverCertificate {
    pub(super) digest: [u8; 32],
    not_before: time::OffsetDateTime,
    pub(super) not_after: time::OffsetDateTime,
}

impl ReceiverCertificate {
    fn offer_ttl(self, now: time::OffsetDateTime) -> Option<Duration> {
        if now < self.not_before || now >= self.not_after {
            return None;
        }
        Duration::try_from(self.not_after - now)
            .ok()
            .map(|remaining| remaining.min(OFFER_TTL))
    }
}

pub(super) struct Pairing {
    pub(super) origin: String,
    pub(super) path: String,
    pub(super) deadline: Instant,
}

pub(super) struct ProfileOffer {
    pub(super) pairing: Pairing,
    pub(super) identity: SourceIdentitySnapshot,
    pub(super) disconnect: watch::Sender<()>,
}

impl ProfileOffer {
    pub(super) fn new(pairing: Pairing, identity: SourceIdentitySnapshot) -> Self {
        Self {
            pairing,
            identity,
            disconnect: watch::Sender::new(()),
        }
    }
}

pub(super) fn enabled_lan_profile<'a>(
    config: &'a ParapperConfig,
    profile_id: &str,
) -> Option<&'a crate::config::SttProfileConfig> {
    config
        .resolved_stt_profile(profile_id)
        .ok()
        .filter(|profile| profile.enabled && profile.input.kind == SttProfileInputKind::LanCaption)
}

impl ReceiverSlot {
    pub(crate) fn resume_reception(&self) {
        self.reception.send_if_modified(|session| {
            if session.is_some() {
                return false;
            }
            *session = Some(take_next_turn_session_id());
            true
        });
    }

    pub(crate) fn pause_reception(&self) {
        self.reception
            .send_if_modified(|session| session.take().is_some());
    }

    pub(crate) async fn start(
        &self,
        profile_id: String,
        bind_ip: &str,
        browser_url: Option<&str>,
        handle: AppHandle,
    ) -> Result<Offer> {
        let mut slot = self.receiver.lock().await;
        let config = handle.state::<AppState>().runtime_config_snapshot()?;
        let profile =
            enabled_lan_profile(&config, &profile_id).context(LanCaptionError::ProfileDisabled)?;
        let mut identity = SourceIdentitySnapshot::new(
            profile_id.clone().into(),
            profile.name.clone(),
            SOURCE_ID.to_owned(),
            None,
        );
        identity.display_color = Some(profile.display_color);

        let current_ip = slot
            .as_ref()
            .map(|receiver| receiver.endpoint.local_addr())
            .transpose()?;
        let ip = select_receiver_ip(bind_ip, current_ip)?;
        let (mut page, origin) = pairing_page(browser_url, ip)?;
        let issued = Instant::now();
        let now = time::OffsetDateTime::now_utc();
        let (endpoint, certificate) = if let Some(receiver) = slot.as_mut() {
            ensure!(
                receiver.endpoint.local_addr()?.ip() == ip,
                LanCaptionError::AddressInUse
            );
            (
                receiver.endpoint.clone(),
                receiver.certificate_for_offer(ip, now)?,
            )
        } else {
            bind(ip, now)?
        };
        let address = endpoint.local_addr()?;
        let token = if browser_url.is_some() {
            Uuid::new_v4().simple().to_string()
        } else {
            crate::lan_captions::protocol::native_pairing_token()
        };
        let ttl = certificate
            .offer_ttl(now)
            .context("LAN receiver certificate is outside its validity period")?;
        let deadline = issued + ttl;
        let digest = certificate.digest;
        let fragment = if browser_url.is_some() {
            browser_offer_fragment(address, digest, &token, now + ttl)
        } else {
            offer_fragment(address, digest, &token)
        };
        page.set_fragment(Some(&fragment));
        let (qr_path, qr_size) = qr_svg(page.as_str())?;

        let pairing = Pairing {
            origin,
            path: format!("/captions/{token}"),
            deadline,
        };
        let receiver = slot.get_or_insert_with(|| {
            Receiver::new(endpoint, certificate, self.reception.subscribe(), handle)
        });
        let mut pairings = receiver.pairings.lock().expect("LAN pairing lock");
        if let Some(existing) = pairings.get_mut(&profile_id) {
            existing.pairing = pairing;
            existing.identity = identity;
        } else {
            pairings.insert(profile_id, ProfileOffer::new(pairing, identity));
        }
        Ok(Offer {
            qr_path,
            qr_size,
            address: address.to_string(),
            valid_for_ms: u64::try_from(
                deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )
            .unwrap_or(u64::MAX),
        })
    }

    pub(crate) async fn status(&self, profile_id: String) -> ReceiverStatus {
        self.receiver.lock().await.as_ref().map_or_else(
            || ReceiverStatus::stopped(profile_id.clone()),
            |receiver| ReceiverStatus::for_profile(&profile_id, &receiver.pairings),
        )
    }

    pub(crate) async fn stop(&self, profile_id: &str, handle: &AppHandle) {
        let mut slot = self.receiver.lock().await;
        Self::remove_profiles(&mut slot, handle, |id| id == profile_id).await;
    }

    pub(crate) async fn prune_profiles(&self, handle: &AppHandle) {
        let mut slot = self.receiver.lock().await;
        if let Ok(config) = handle.state::<AppState>().runtime_config_snapshot() {
            Self::remove_profiles(&mut slot, handle, |id| {
                enabled_lan_profile(&config, id).is_none()
            })
            .await;
        }
    }

    async fn remove_profiles(
        slot: &mut Option<Receiver>,
        handle: &AppHandle,
        remove: impl Fn(&str) -> bool,
    ) {
        let Some(receiver) = slot.as_ref() else {
            return;
        };
        let empty = {
            let mut pairings = receiver.pairings.lock().expect("LAN pairing lock");
            pairings.retain(|profile_id, _| {
                if !remove(profile_id) {
                    return true;
                }
                let _ = handle.emit(STATE_EVENT, ReceiverStatus::stopped(profile_id.clone()));
                false
            });
            pairings.is_empty()
        };
        if empty {
            stop(slot.take()).await;
        }
    }
}

async fn stop(receiver: Option<Receiver>) {
    if let Some(receiver) = receiver {
        let _ = receiver.stop.send(());
        let _ = receiver.task.await;
    }
}

pub(super) fn bind(
    ip: Ipv4Addr,
    now: time::OffsetDateTime,
) -> Result<(quinn::Endpoint, ReceiverCertificate)> {
    let (config, certificate) = server_config(ip, now)?;
    Ok((
        quinn::Endpoint::server(config, SocketAddr::from((ip, 0)))?,
        certificate,
    ))
}

fn server_config(
    ip: Ipv4Addr,
    now: time::OffsetDateTime,
) -> Result<(quinn::ServerConfig, ReceiverCertificate)> {
    let mut params = rcgen::CertificateParams::new([ip.to_string()])?;
    let now = now.replace_nanosecond(0)?;
    params.not_before = now - time::Duration::minutes(5);
    params.not_after = now + time::Duration::days(1);
    let key = rcgen::KeyPair::generate()?;
    let cert = params.self_signed(&key)?;
    let digest = Sha256::digest(cert.der().as_ref()).into();
    let private_key = rustls::pki_types::PrivatePkcs8KeyDer::from(key.serialize_der());
    let mut tls = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])?
    .with_no_client_auth()
    .with_single_cert(vec![cert.der().clone()], private_key.into())?;
    tls.alpn_protocols = vec![b"h3".to_vec()];
    let mut config = quinn::ServerConfig::with_crypto(Arc::new(
        quinn::crypto::rustls::QuicServerConfig::try_from(tls)?,
    ));
    config.migration(false);
    let mut transport = quinn::TransportConfig::default();
    transport.keep_alive_interval(Some(Duration::from_secs(10)));
    config.transport_config(Arc::new(transport));
    Ok((
        config,
        ReceiverCertificate {
            digest,
            not_before: params.not_before,
            not_after: params.not_after,
        },
    ))
}
