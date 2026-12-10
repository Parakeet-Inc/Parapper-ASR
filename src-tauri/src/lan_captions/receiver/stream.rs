#[cfg(test)]
use std::collections::HashMap;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use bytes::Bytes;
use h3_webtransport::server::{Accepted, WebTransportSession, is_webtransport_request};
use parapper_stt_engine::{RecognizedTurn, SourceIdentitySnapshot};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, BufReader},
    sync::{oneshot, watch},
    task::JoinSet,
    time::timeout,
};

use super::runtime::{Pairings, ReceiverStatus};
#[cfg(test)]
use super::tests;
use crate::{
    lan_captions::{
        ingress::CaptionIngress,
        protocol::{CaptionMessage, ChildProfile, MAX_FRAME_BYTES, PROFILE_HEADER},
    },
    recognition::take_next_turn_session_id,
};

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_CHILDREN: usize = 8;
pub(super) type CaptionSession = WebTransportSession<h3_quinn::Connection, Bytes>;

pub(super) async fn serve_children<P: FnMut(RecognizedTurn) + Send + 'static>(
    endpoint: quinn::Endpoint,
    pairings: Arc<Pairings>,
    mut stopped: oneshot::Receiver<()>,
    reception: watch::Receiver<Option<u64>>,
    publisher: impl Fn() -> P + Clone + Send + 'static,
    notify: impl Fn(ReceiverStatus) + Clone + Send + 'static,
) {
    let mut children = JoinSet::new();
    loop {
        tokio::select! {
            _ = &mut stopped => break,
            _ = children.join_next(), if !children.is_empty() => {},
            incoming = endpoint.accept(), if children.len() < MAX_CHILDREN => {
                let Some(incoming) = incoming else { break; };
                let pairings = pairings.clone();
                let mut reception = reception.clone();
                let publisher = publisher.clone();
                let notify = notify.clone();
                children.spawn(async move {
                    log::debug!("LAN subtitles: received a QUIC connection attempt");
                    let (connection, child, active) = match timeout(HANDSHAKE_TIMEOUT, authenticate(incoming, &pairings)).await {
                        Ok(Ok(session)) => session,
                        Ok(Err(error)) => {
                            log::debug!("LAN subtitles: pairing failed: {error}");
                            return;
                        }
                        Err(_) => {
                            log::debug!("LAN subtitles: pairing timed out");
                            return;
                        }
                    };
                    log::debug!("LAN subtitles: WebTransport session accepted");
                    let ActiveProfile { profile_id, identity, mut disconnected } = active;
                    notify(ReceiverStatus::for_profile(&profile_id, &pairings));
                    let mut ingress = CaptionIngress::with_profile(take_next_turn_session_id(), identity, child);
                    let mut publish = publisher();
                    let stopped = tokio::select! {
                        biased;
                        _ = disconnected.changed() => true,
                        result = receive_captions(&connection, &mut ingress, &mut reception, &mut publish) => {
                            if let Err(error) = result {
                                log::warn!("LAN subtitles: caption reception failed for profile {profile_id}: {error:#}");
                            }
                            false
                        },
                    };
                    if let Some(clear) = ingress.clear_open() { publish(clear); }
                    if stopped {
                        let _ = timeout(Duration::from_secs(1), connection.close(0, "Receiver stopped")).await;
                    }
                    drop(disconnected);
                    notify(ReceiverStatus::for_profile(&profile_id, &pairings));
                });
            }
        }
    }
    endpoint.close(quinn::VarInt::from_u32(0), b"ended");
    while children.join_next().await.is_some() {}
}

async fn authenticate(
    incoming: quinn::Incoming,
    pairings: &Pairings,
) -> Result<(CaptionSession, ChildProfile, ActiveProfile)> {
    let quic = incoming.await.context("QUIC handshake failed")?;
    log::debug!("LAN subtitles: QUIC handshake completed");
    let mut h3 = h3::server::builder()
        .enable_webtransport(true)
        .enable_extended_connect(true)
        .enable_datagram(true)
        .build(h3_quinn::Connection::new(quic))
        .await
        .context("HTTP/3 setup failed")?;
    let (request, mut stream) = h3
        .accept()
        .await?
        .context("Connection closed before pairing")?
        .resolve_request()
        .await
        .context("HTTP/3 request failed")?;
    let Some(active) = claim_pairing(&request, pairings) else {
        stream
            .send_response(http::Response::builder().status(403).body(())?)
            .await?;
        stream.finish().await?;
        anyhow::bail!("Invalid pairing");
    };
    let profile = request
        .headers()
        .get(PROFILE_HEADER)
        .map(|value| ChildProfile::decode(value.to_str()?))
        .transpose()?
        .unwrap_or_default();
    match WebTransportSession::accept(request, stream, h3, http::HeaderMap::new()).await? {
        Accepted::Session(session) => Ok((session, profile, active)),
        Accepted::NotWebTransport { .. } => anyhow::bail!("WebTransport required"),
    }
}

struct ActiveProfile {
    profile_id: String,
    identity: SourceIdentitySnapshot,
    disconnected: watch::Receiver<()>,
}

fn claim_pairing(request: &http::Request<()>, pairings: &Pairings) -> Option<ActiveProfile> {
    if !is_webtransport_request(request) {
        return None;
    }
    let origin = request.headers().get(http::header::ORIGIN)?.to_str().ok()?;
    let path = request.uri().path_and_query()?.as_str();
    let pairings = pairings.lock().expect("LAN pairing lock");
    let (profile_id, profile) = pairings.iter().find(|(_, profile)| {
        let pairing = &profile.pairing;
        pairing.origin == origin && pairing.path == path && Instant::now() < pairing.deadline
    })?;
    Some(ActiveProfile {
        profile_id: profile_id.clone(),
        identity: profile.identity.clone(),
        disconnected: profile.disconnect.subscribe(),
    })
}

#[cfg(test)]
pub(super) async fn accept_child(
    endpoint: &quinn::Endpoint,
    origin: &str,
    path: &str,
) -> Result<CaptionSession> {
    let pairings = Pairings::new(HashMap::from([(
        "child".to_owned(),
        tests::profile_offer("child", origin, path),
    )]));
    loop {
        let incoming = endpoint.accept().await.context("Receiver is closed")?;
        if let Ok(Ok((session, _, _))) =
            timeout(HANDSHAKE_TIMEOUT, authenticate(incoming, &pairings)).await
        {
            return Ok(session);
        }
    }
}

pub(super) async fn receive_captions(
    connection: &CaptionSession,
    ingress: &mut CaptionIngress,
    reception: &mut watch::Receiver<Option<u64>>,
    mut publish: impl FnMut(RecognizedTurn),
) -> Result<()> {
    let Some((_, stream)) = connection.accept_uni().await? else {
        return Ok(());
    };
    let read = async {
        let mut reader = BufReader::new(stream);
        let mut frame = Vec::new();
        loop {
            frame.clear();
            let count = {
                let mut limited = (&mut reader).take(MAX_FRAME_BYTES as u64);
                let read_frame = limited.read_until(b'\n', &mut frame);
                tokio::pin!(read_frame);
                loop {
                    tokio::select! {
                        biased;
                        Ok(()) = reception.changed() => {
                            ingress.clear_outside_reception(*reception.borrow_and_update(), &mut publish);
                        }
                        count = &mut read_frame => break count?,
                    }
                }
            };
            if count == 0 {
                return Ok(());
            }
            ensure!(
                frame.last() == Some(&b'\n'),
                "Incomplete or oversized caption"
            );
            match serde_json::from_slice(&frame)? {
                CaptionMessage::Caption(caption) => {
                    // Hold the read guard through dispatch so Stop cannot race
                    // a new caption into delivery, even if the read won.
                    let active = reception.borrow();
                    ingress.publish_frame(caption, *active, &mut publish)?;
                }
                CaptionMessage::Profile(update) => ingress.update_profile(update.profile)?,
            }
        }
    };
    tokio::select! {
        result = read => result,
        _ = connection.closed() => Ok(()),
    }
}
