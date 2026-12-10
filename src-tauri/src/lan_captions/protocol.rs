#[cfg(any(target_os = "android", test))]
use parapper_stt_engine::RecognizedTurn;
use parapper_stt_engine::{AsrModelConfig, SttProfileDisplayColor};
use serde::{Deserialize, Serialize};
use std::net::Ipv4Addr;

use crate::config::AsrLanguage;
#[cfg(not(target_os = "android"))]
use crate::config::AsrModel;
use crate::lan_captions::error::LanCaptionError;

pub(crate) const NATIVE_PAGE: &str = "parapper://lan";
pub(crate) const MAX_FRAME_BYTES: usize = 32 * 1024;
pub(crate) const PROFILE_HEADER: &str = "x-parapper-child-profile";

// Legacy Android scanners require the 32-hex token to be the last QR field.
// Keep the native QR grammar and all 122 random bits. A custom UUID advertises
// recognition metadata, and uppercase hex advertises live profile updates.
// Earlier Android clients accept both hex cases and pass the token verbatim.
#[cfg(not(target_os = "android"))]
pub(crate) fn native_pairing_token() -> String {
    loop {
        let id = uuid::Builder::from_custom_bytes(uuid::Uuid::new_v4().into_bytes()).into_uuid();
        let token = format!("{:X}", id.simple());
        if token.bytes().any(|byte| byte.is_ascii_uppercase()) {
            return token;
        }
    }
}

#[cfg(any(target_os = "android", test))]
pub(crate) fn native_offer_supports_recognition(token: &str) -> bool {
    uuid::Uuid::parse_str(token).is_ok_and(|id| {
        id.get_variant() == uuid::Variant::RFC4122
            && id.get_version() == Some(uuid::Version::Custom)
    })
}

#[derive(Clone, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct ChildProfile {
    pub(crate) name: String,
    pub(crate) color: Option<SttProfileDisplayColor>,
}

impl ChildProfile {
    #[cfg(any(target_os = "android", test))]
    pub(crate) fn encode(&self) -> anyhow::Result<String> {
        let mut url = reqwest::Url::parse(NATIVE_PAGE)?;
        let json = serde_json::to_string(self)?;
        url.query_pairs_mut().append_pair("profile", &json);
        Ok(url.query().unwrap_or_default().to_owned())
    }

    #[cfg(not(target_os = "android"))]
    pub(crate) fn decode(value: &str) -> anyhow::Result<Self> {
        anyhow::ensure!(value.len() <= 1024, "Child profile is too long");
        let mut url = reqwest::Url::parse(NATIVE_PAGE)?;
        url.set_query(Some(value));
        let json = url
            .query_pairs()
            .find_map(|(key, value)| (key == "profile").then_some(value))
            .ok_or_else(|| anyhow::anyhow!("Child profile is missing"))?;
        let mut profile: Self = serde_json::from_str(&json)?;
        profile.validate()?;
        profile.name = profile.name.trim().to_owned();
        Ok(profile)
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.name.chars().count() <= 32 && !self.name.chars().any(char::is_control),
            LanCaptionError::InvalidChildName
        );
        Ok(())
    }
}

pub(crate) fn is_lan_address(ip: Ipv4Addr) -> bool {
    ip.is_private() || ip.is_loopback() || ip.is_link_local()
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CaptionFrame {
    pub(crate) turn_id: u64,
    pub(crate) sequence: u64,
    pub(crate) is_final: bool,
    pub(crate) text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) profile: Option<ChildProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) recognition: Option<CaptionRecognition>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChildProfileUpdate {
    pub(crate) profile: ChildProfile,
}

#[cfg(not(target_os = "android"))]
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum CaptionMessage {
    Caption(CaptionFrame),
    Profile(ChildProfileUpdate),
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CaptionRecognition {
    pub(crate) model_config: AsrModelConfig,
    pub(crate) source_language: AsrLanguage,
    pub(crate) detected_language: Option<String>,
}

impl CaptionRecognition {
    #[cfg(not(target_os = "android"))]
    pub(crate) fn legacy_japanese() -> Self {
        Self {
            model_config: AsrModelConfig::with_default_params(AsrModel::KanariaJaLocal),
            source_language: AsrLanguage::Japanese,
            detected_language: Some("ja".to_owned()),
        }
    }

    #[cfg(any(target_os = "android", test))]
    pub(crate) fn from_output(output: &RecognizedTurn) -> Self {
        let model = output.source_asr_model;
        let model_config = output
            .source_asr_latency_ms
            .and_then(|latency| AsrModelConfig::nemotron(model, latency))
            .unwrap_or_else(|| AsrModelConfig::with_default_params(model));
        Self {
            model_config,
            source_language: output.source_language,
            detected_language: output.detected_language.clone().or_else(|| {
                match model.supported_language_codes() {
                    [language] => Some((*language).to_owned()),
                    _ => None,
                }
            }),
        }
    }
}
