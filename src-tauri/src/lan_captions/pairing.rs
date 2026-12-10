use super::{
    error::LanCaptionError,
    protocol::{NATIVE_PAGE, is_lan_address},
};
use anyhow::{Context, Result, ensure};
use std::{
    fmt::Write as _,
    net::{Ipv4Addr, SocketAddr, UdpSocket},
};

fn automatic_receiver_address() -> std::io::Result<SocketAddr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
    // UDP connect selects the local route without sending a packet.
    socket.connect(("192.0.2.1", 9))?;
    socket.local_addr()
}

pub(super) fn select_receiver_ip(bind_ip: &str, current: Option<SocketAddr>) -> Result<Ipv4Addr> {
    let ip = if bind_ip.trim().is_empty() {
        let address = if let Some(address) = current {
            address
        } else {
            automatic_receiver_address().context(LanCaptionError::AddressUnavailable)?
        };
        let std::net::IpAddr::V4(ip) = address.ip() else {
            anyhow::bail!(LanCaptionError::AddressUnavailable);
        };
        ip
    } else {
        bind_ip
            .trim()
            .parse()
            .context(LanCaptionError::InvalidLanAddress)?
    };
    ensure!(is_lan_address(ip), LanCaptionError::InvalidLanAddress);
    Ok(ip)
}

pub(super) fn pairing_page(
    browser_url: Option<&str>,
    ip: Ipv4Addr,
) -> Result<(reqwest::Url, String)> {
    let Some(browser_url) = browser_url else {
        return Ok((reqwest::Url::parse(NATIVE_PAGE)?, NATIVE_PAGE.to_owned()));
    };
    let page = reqwest::Url::parse(browser_url).context(LanCaptionError::InvalidBrowserUrl)?;
    ensure!(
        (page.scheme() == "https"
            || (ip.is_loopback()
                && page.scheme() == "http"
                && matches!(page.host_str(), Some("localhost" | "127.0.0.1"))))
            && page.username().is_empty()
            && page.password().is_none()
            && page.fragment().is_none(),
        LanCaptionError::InvalidBrowserUrl
    );
    let origin = page.origin().ascii_serialization();
    Ok((page, origin))
}

pub(super) fn qr_svg(url: &str) -> Result<(String, usize)> {
    let code = qrcode::QrCode::new(url).context(LanCaptionError::QrTooLong)?;
    let width = code.width();
    let mut path = String::new();
    for (index, color) in code.into_colors().into_iter().enumerate() {
        if color == qrcode::Color::Dark {
            write!(path, "M{} {}h1v1h-1z", index % width + 4, index / width + 4)?;
        }
    }
    Ok((path, width + 8))
}

pub(super) fn offer_fragment(address: SocketAddr, digest: [u8; 32], token: &str) -> String {
    let digest = digest.map(|byte| format!("{byte:02x}")).join(":");
    format!("parapper-lan=1&pc={address}&pin={digest}&token={token}")
}

pub(super) fn browser_offer_fragment(
    address: SocketAddr,
    digest: [u8; 32],
    token: &str,
    deadline: time::OffsetDateTime,
) -> String {
    let expires = deadline.unix_timestamp_nanos() / 1_000_000;
    format!(
        "{}&expires={expires}&child-profile=1&recognition-metadata=1&live-child-profile=1",
        offer_fragment(address, digest, token)
    )
}
