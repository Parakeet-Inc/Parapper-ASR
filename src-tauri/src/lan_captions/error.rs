use serde::Serialize;

/// Stable error codes used by the LAN caption UI for translation.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum LanCaptionError {
    #[cfg(any(target_os = "android", target_os = "ios"))]
    ReceiverNotAvailable,
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    ReceiverStartFailed,
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    StatusFailed,
    #[cfg(not(target_os = "ios"))]
    InvalidLanAddress,
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    AddressUnavailable,
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    InvalidBrowserUrl,
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    ProfileDisabled,
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    AddressInUse,
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    QrTooLong,
    #[cfg(not(target_os = "ios"))]
    InvalidChildName,
    #[cfg(any(target_os = "android", all(test, not(target_os = "ios"))))]
    InvalidNativeQr,
    #[cfg(any(target_os = "android", all(test, not(target_os = "ios"))))]
    InvalidQr,
    #[cfg(any(target_os = "android", all(test, not(target_os = "ios"))))]
    ConnectTimeout,
    #[cfg(any(target_os = "android", all(test, not(target_os = "ios"))))]
    ConnectFailed,
    #[cfg(target_os = "android")]
    AlreadyConnected,
    #[cfg(target_os = "android")]
    ProfileUpdateFailed,
    #[cfg(target_os = "android")]
    ScannerUnavailable,
    #[cfg(target_os = "android")]
    CameraPermissionDenied,
}

impl LanCaptionError {
    #[cfg(not(target_os = "ios"))]
    pub(crate) fn from_error(error: &anyhow::Error, fallback: Self) -> Self {
        error.downcast_ref::<Self>().copied().unwrap_or(fallback)
    }
}

impl std::fmt::Display for LanCaptionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LanCaptionError {}
