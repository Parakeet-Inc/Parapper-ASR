#[cfg(not(any(target_os = "macos", target_os = "android", target_os = "ios")))]
mod osc;
mod registry;
#[cfg(test)]
pub(crate) mod test_support;
mod transport;
mod ync;

#[cfg(not(any(target_os = "macos", target_os = "android", target_os = "ios")))]
pub use osc::query_current_mute_state;
pub use transport::{TextInputPayload, TextTransport};
pub use ync::{
    SpeechRequest, YncPluginClient, YncTextInputTransport, detect_ync_plugin_http_port,
    detect_ync_text_input_http_port, ync_text_input_http_available,
};

#[cfg(any(target_os = "macos", target_os = "android", target_os = "ios"))]
pub fn query_current_mute_state() -> anyhow::Result<bool> {
    anyhow::bail!("OSCQuery support is disabled on this platform")
}
