use super::{AsrRoutePolicyConfig, app_config::validate_non_empty};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct InputConfig {
    #[serde(rename = "input_source_kind")]
    pub source_kind: InputSourceKind,
    #[serde(rename = "input_device_id")]
    pub device_id: Option<String>,
    #[serde(rename = "input_device_host")]
    pub device_host: Option<String>,
    #[serde(rename = "input_device_name")]
    pub device_name: Option<String>,
    #[serde(rename = "input_volume_db")]
    pub volume_db: f32,
    #[serde(rename = "input_muted", default, skip_serializing_if = "is_false")]
    pub muted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_endpoint: Option<CaptureEndpointConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recognition_sources: Vec<RecognitionSourceConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CaptureEndpointConfig {
    pub id: String,
    pub device_host: String,
    pub device_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecognitionSourceConfig {
    pub source_id: String,
    pub speaker_label: String,
    pub capture_endpoint_id: String,
    pub channel_index: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery_profile_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_route_policy: Option<AsrRoutePolicyConfig>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum InputSourceKind {
    #[default]
    DesktopAudio,
    WebSocket,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            source_kind: InputSourceKind::DesktopAudio,
            device_id: None,
            device_host: None,
            device_name: None,
            volume_db: 0.0,
            muted: false,
            capture_endpoint: None,
            recognition_sources: Vec::new(),
        }
    }
}

impl InputConfig {
    pub(super) fn validate(&self) -> Result<()> {
        let Some(endpoint) = self.capture_endpoint.as_ref() else {
            if self.recognition_sources.is_empty() {
                if let Some(value) = self.device_id.as_deref() {
                    validate_non_empty("legacy input device id", value)?;
                }
                if let Some(value) = self.device_host.as_deref() {
                    validate_non_empty("legacy input device host", value)?;
                }
                if let Some(value) = self.device_name.as_deref() {
                    validate_non_empty("legacy input device name", value)?;
                }
                return Ok(());
            }
            anyhow::bail!("recognition_sources require an explicit capture_endpoint");
        };

        if self.device_id.as_deref().is_some()
            || self.device_host.as_deref().is_some()
            || self.device_name.as_deref().is_some()
        {
            anyhow::bail!(
                "explicit capture_endpoint cannot be mixed with legacy input device fields"
            );
        }

        validate_non_empty("capture endpoint id", &endpoint.id)?;
        validate_non_empty("capture endpoint device host", &endpoint.device_host)?;
        validate_non_empty("capture endpoint device id", &endpoint.device_id)?;
        if let Some(name) = endpoint.device_name.as_deref() {
            validate_non_empty("capture endpoint device name", name)?;
        }
        if self.source_kind == InputSourceKind::WebSocket {
            anyhow::bail!("explicit capture endpoints do not support WebSocket input yet");
        }
        if self.recognition_sources.is_empty() {
            anyhow::bail!("explicit capture_endpoint requires recognition_sources");
        }

        let mut source_ids = HashSet::new();
        let mut channel_indexes = HashSet::new();
        for source in &self.recognition_sources {
            validate_non_empty("recognition source id", &source.source_id)?;
            validate_non_empty("recognition source speaker label", &source.speaker_label)?;
            validate_non_empty(
                "recognition source capture endpoint id",
                &source.capture_endpoint_id,
            )?;
            if source.capture_endpoint_id.trim() != endpoint.id.trim() {
                anyhow::bail!(
                    "recognition source capture endpoint id does not match capture endpoint"
                );
            }
            if !source_ids.insert(source.source_id.trim()) {
                anyhow::bail!("recognition source ids must be unique");
            }
            if !channel_indexes.insert(source.channel_index) {
                anyhow::bail!("recognition source channel indexes must be unique");
            }
        }
        Ok(())
    }

    pub(super) fn normalize_capture_sources(&mut self) {
        self.device_id = self.device_id.take().map(|value| value.trim().to_string());
        self.device_host = self
            .device_host
            .take()
            .map(|value| value.trim().to_string());
        self.device_name = self
            .device_name
            .take()
            .map(|value| normalize_input_display_name(&value));

        if let Some(endpoint) = self.capture_endpoint.as_mut() {
            endpoint.id = endpoint.id.trim().to_string();
            endpoint.device_host = endpoint.device_host.trim().to_string();
            endpoint.device_id = endpoint.device_id.trim().to_string();
            endpoint.device_name = endpoint
                .device_name
                .take()
                .map(|value| normalize_input_display_name(&value));
        }
        for source in &mut self.recognition_sources {
            source.source_id = source.source_id.trim().to_string();
            source.capture_endpoint_id = source.capture_endpoint_id.trim().to_string();
            let label = std::mem::take(&mut source.speaker_label);
            source.speaker_label = normalize_input_display_name(&label);
            source.delivery_profile_id = source
                .delivery_profile_id
                .take()
                .map(|id| id.trim().to_string());
            if let Some(route) = source.asr_route_policy.as_mut() {
                route.completion_runtime_id = route.completion_runtime_id.trim().to_string();
                route.interim_runtime_id = route
                    .interim_runtime_id
                    .take()
                    .map(|id| id.trim().to_string());
            }
        }
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicates receive a shared reference"
)]
fn is_false(value: &bool) -> bool {
    !*value
}

pub(super) fn normalize_input_display_name(value: &str) -> String {
    value.nfkc().collect::<String>().trim().to_string()
}
