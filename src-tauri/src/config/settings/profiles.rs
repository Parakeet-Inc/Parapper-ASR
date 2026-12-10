use super::{
    AsrConfig, AsrHotword, AsrMode, AsrRuntimeProfileConfig, InputSourceKind, MIN_INPUT_VOLUME_DB,
    NoiseCancellationConfig, NoiseCancellationTarget, ParapperConfig, SegmentationConfig,
    SttProfileDisplayColor, TurnConfig,
    app_config::validate_non_empty,
    hotwords::{normalize_asr_hotwords, validate_asr_hotwords},
    input::normalize_input_display_name,
    normalization::{
        MAX_INPUT_VOLUME_DB, normalize_enabled_asr_models, normalize_input_volume_db,
        normalize_interim_asr_model, supports_accurate_asr_mode,
    },
    routing::normalize_asr_runtime_profiles,
};
use crate::config::{
    AsrLanguage, AsrModel, AsrPrecision, NoiseCancellationModel, TurnDetector,
    asr::{deserialize_model_id, deserialize_model_ids},
};
use anyhow::{Context, Result, bail};
use parapper_models::asr::AsrModelConfig;
use parapper_models::vad::SILERO;
use serde::{Deserialize, Serialize, Serializer};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
pub struct SttProfileConfig {
    pub id: String,
    pub name: String,
    /// Disabled profiles remain stored for later use but are not started.
    pub enabled: bool,
    /// Whether this profile contributes recognized text to the YNC NEO text input.
    pub neo_http_enabled: bool,
    /// Whether this profile contributes events to the global Developer HTTP sink.
    pub developer_http_enabled: bool,
    pub display_color: SttProfileDisplayColor,
    pub input: SttProfileInputConfig,
    pub noise_cancellation: NoiseCancellationConfig,
    pub segmentation: SegmentationConfig,
    pub turn: TurnConfig,
    pub asr: AsrConfig,
    pub delivery_profile_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct SttProfileConfigWire {
    id: String,
    name: String,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default = "default_true")]
    neo_http_enabled: bool,
    #[serde(default = "default_true")]
    developer_http_enabled: bool,
    #[serde(default)]
    display_color: SttProfileDisplayColor,
    input: SttProfileInputConfig,
    noise_cancellation: SttProfileNoiseCancellationWire,
    segmentation: SttProfileSegmentationWire,
    turn: SttProfileTurnWire,
    asr: SttProfileAsrWire,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    delivery_profile_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
struct SttProfileNoiseCancellationWire {
    enabled: bool,
    model: NoiseCancellationModel,
    target: NoiseCancellationTarget,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct SttProfileSegmentationWire {
    vad_threshold: f32,
    vad_interval_ms: u32,
    segment_start_speech_ms: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct SttProfileTurnWire {
    detector: TurnDetector,
    interim_result_enabled: bool,
    interim_result_silence_ms: u32,
    check_silence_ms: u32,
    namo_confidence_threshold: f32,
    namo_context_max_tokens: u32,
    rerecognize_full_on_complete: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct SttProfileAsrWire {
    language: AsrLanguage,
    #[serde(deserialize_with = "deserialize_model_id")]
    model: AsrModel,
    interim_model: Option<AsrModelConfig>,
    precision: AsrPrecision,
    num_threads: i32,
    mode: AsrMode,
    hotwords_enabled: bool,
    hotwords: Vec<AsrHotword>,
    normalize_input_audio: bool,
    multilingual_enabled: bool,
    #[serde(deserialize_with = "deserialize_model_ids")]
    enabled_models: Vec<AsrModel>,
    #[serde(default)]
    runtime_profiles: Vec<AsrRuntimeProfileConfig>,
}

impl Serialize for SttProfileConfig {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        SttProfileConfigWire {
            id: self.id.clone(),
            name: self.name.clone(),
            enabled: self.enabled,
            neo_http_enabled: self.neo_http_enabled,
            developer_http_enabled: self.developer_http_enabled,
            display_color: self.display_color,
            input: self.input.clone(),
            noise_cancellation: SttProfileNoiseCancellationWire {
                enabled: self.noise_cancellation.enabled,
                model: self.noise_cancellation.model,
                target: self.noise_cancellation.target,
            },
            segmentation: SttProfileSegmentationWire {
                vad_threshold: self.segmentation.vad_threshold,
                vad_interval_ms: self.segmentation.vad_interval_ms,
                segment_start_speech_ms: self.segmentation.segment_start_speech_ms,
            },
            turn: SttProfileTurnWire {
                detector: self.turn.detector,
                interim_result_enabled: self.turn.interim_result_enabled,
                interim_result_silence_ms: self.turn.interim_result_silence_ms,
                check_silence_ms: self.turn.check_silence_ms,
                namo_confidence_threshold: self.turn.namo_confidence_threshold,
                namo_context_max_tokens: self.turn.namo_context_max_tokens,
                rerecognize_full_on_complete: self.turn.rerecognize_full_on_complete,
            },
            asr: SttProfileAsrWire {
                language: self.asr.language,
                model: self.asr.model,
                interim_model: self.asr.interim_model,
                precision: self.asr.precision,
                num_threads: self.asr.num_threads,
                mode: self.asr.mode,
                hotwords_enabled: self.asr.hotwords_enabled,
                hotwords: self.asr.hotwords.clone(),
                normalize_input_audio: self.asr.normalize_input_audio,
                multilingual_enabled: self.asr.multilingual_enabled,
                enabled_models: self.asr.enabled_models.clone(),
                runtime_profiles: self.asr.runtime_profiles.clone(),
            },
            delivery_profile_id: self.delivery_profile_id.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SttProfileConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = SttProfileConfigWire::deserialize(deserializer)?;
        Ok(Self {
            id: wire.id,
            name: wire.name,
            enabled: wire.enabled,
            neo_http_enabled: wire.neo_http_enabled,
            developer_http_enabled: wire.developer_http_enabled,
            display_color: wire.display_color,
            input: wire.input,
            noise_cancellation: NoiseCancellationConfig {
                enabled: wire.noise_cancellation.enabled,
                model: wire.noise_cancellation.model,
                target: wire.noise_cancellation.target,
            },
            segmentation: SegmentationConfig {
                vad_threshold: wire.segmentation.vad_threshold,
                vad_interval_ms: wire.segmentation.vad_interval_ms,
                segment_start_speech_ms: wire.segmentation.segment_start_speech_ms,
            },
            turn: TurnConfig {
                detector: wire.turn.detector,
                interim_result_enabled: wire.turn.interim_result_enabled,
                interim_result_silence_ms: wire.turn.interim_result_silence_ms,
                check_silence_ms: wire.turn.check_silence_ms,
                namo_confidence_threshold: wire.turn.namo_confidence_threshold,
                namo_context_max_tokens: wire.turn.namo_context_max_tokens,
                rerecognize_full_on_complete: wire.turn.rerecognize_full_on_complete,
            },
            asr: AsrConfig {
                language: wire.asr.language,
                model: wire.asr.model,
                interim_model: wire.asr.interim_model,
                precision: wire.asr.precision,
                num_threads: wire.asr.num_threads,
                mode: wire.asr.mode,
                legacy_beam_search_enabled: None,
                hotwords_enabled: wire.asr.hotwords_enabled,
                hotwords: wire.asr.hotwords,
                normalize_input_audio: wire.asr.normalize_input_audio,
                multilingual_enabled: wire.asr.multilingual_enabled,
                enabled_models: wire.asr.enabled_models,
                runtime_profiles: wire.asr.runtime_profiles,
            },
            delivery_profile_id: wire.delivery_profile_id,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(from = "SttProfileInputConfigWire")]
pub struct SttProfileInputConfig {
    #[serde(skip_serializing_if = "SttProfileInputKind::is_desktop_audio")]
    pub kind: SttProfileInputKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_host: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_name: Option<String>,
    pub channel_index: u16,
    pub volume_db: f32,
    #[serde(default)]
    pub muted: bool,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct SttProfileInputConfigWire {
    kind: SttProfileInputKind,
    device_host: Option<String>,
    device_id: Option<String>,
    device_name: Option<String>,
    channel_index: u16,
    volume_db: Option<f32>,
    volume_percent: Option<u8>,
    muted: bool,
}

impl From<SttProfileInputConfigWire> for SttProfileInputConfig {
    fn from(wire: SttProfileInputConfigWire) -> Self {
        let (volume_db, muted) = match (wire.volume_db, wire.volume_percent) {
            (Some(volume_db), _) => (volume_db, wire.muted),
            (None, Some(0)) => (MIN_INPUT_VOLUME_DB, wire.muted),
            (None, Some(percent)) => (
                // Keep the gain the old native app actually applied before rounding to a slider step.
                (20.0 * (f32::from(percent.min(100)) / 100.0).log10())
                    .max(-30.0)
                    .round(),
                wire.muted,
            ),
            (None, None) => (0.0, wire.muted),
        };
        Self {
            kind: wire.kind,
            device_host: wire.device_host,
            device_id: wire.device_id,
            device_name: wire.device_name,
            channel_index: wire.channel_index,
            volume_db,
            muted,
        }
    }
}

#[derive(Debug, Default, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SttProfileInputKind {
    #[default]
    DesktopAudio,
    LanCaption,
}

impl SttProfileInputKind {
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "required by Serde skip_serializing_if"
    )]
    pub(crate) fn is_desktop_audio(&self) -> bool {
        *self == Self::DesktopAudio
    }
}

fn default_true() -> bool {
    true
}

impl Default for SttProfileInputConfig {
    fn default() -> Self {
        Self {
            kind: SttProfileInputKind::DesktopAudio,
            device_host: None,
            device_id: None,
            device_name: None,
            channel_index: 0,
            volume_db: 0.0,
            muted: false,
        }
    }
}

impl Default for SttProfileNoiseCancellationWire {
    fn default() -> Self {
        let config = NoiseCancellationConfig::default();
        Self {
            enabled: config.enabled,
            model: config.model,
            target: config.target,
        }
    }
}

impl Default for SttProfileSegmentationWire {
    fn default() -> Self {
        let config = SegmentationConfig::default();
        Self {
            vad_threshold: config.vad_threshold,
            vad_interval_ms: config.vad_interval_ms,
            segment_start_speech_ms: config.segment_start_speech_ms,
        }
    }
}

impl Default for SttProfileTurnWire {
    fn default() -> Self {
        let config = TurnConfig::default();
        Self {
            detector: config.detector,
            interim_result_enabled: config.interim_result_enabled,
            interim_result_silence_ms: config.interim_result_silence_ms,
            check_silence_ms: config.check_silence_ms,
            namo_confidence_threshold: config.namo_confidence_threshold,
            namo_context_max_tokens: config.namo_context_max_tokens,
            rerecognize_full_on_complete: config.rerecognize_full_on_complete,
        }
    }
}

impl Default for SttProfileAsrWire {
    fn default() -> Self {
        let config = AsrConfig::default();
        Self {
            language: config.language,
            model: config.model,
            interim_model: config.interim_model,
            precision: config.precision,
            num_threads: config.num_threads,
            mode: config.mode,
            hotwords_enabled: config.hotwords_enabled,
            hotwords: config.hotwords,
            normalize_input_audio: config.normalize_input_audio,
            multilingual_enabled: config.multilingual_enabled,
            enabled_models: config.enabled_models,
            runtime_profiles: config.runtime_profiles,
        }
    }
}

pub(super) fn normalize_stt_profiles(profiles: &mut [SttProfileConfig]) {
    for profile in profiles {
        profile.id = profile.id.trim().to_string();
        profile.name = normalize_input_display_name(&profile.name);
        profile.input.volume_db = normalize_input_volume_db(profile.input.volume_db);
        profile.input.device_host = profile
            .input
            .device_host
            .take()
            .map(|value| value.trim().to_string());
        profile.input.device_id = profile
            .input
            .device_id
            .take()
            .map(|value| value.trim().to_string());
        profile.input.device_name = profile
            .input
            .device_name
            .take()
            .map(|value| normalize_input_display_name(&value));
        profile.delivery_profile_id = profile
            .delivery_profile_id
            .take()
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty());

        profile.segmentation.vad_interval_ms = SILERO.chunk_millis();
        profile.segmentation.segment_start_speech_ms = profile
            .segmentation
            .segment_start_speech_ms
            .max(profile.segmentation.vad_interval_ms.max(1));
        profile.turn.interim_result_silence_ms = profile
            .turn
            .interim_result_silence_ms
            .max(profile.segmentation.vad_interval_ms.max(1));
        profile.turn.check_silence_ms = profile
            .turn
            .check_silence_ms
            .max(profile.segmentation.vad_interval_ms.max(1));
        if profile.turn.interim_result_enabled {
            profile.turn.check_silence_ms = profile
                .turn
                .check_silence_ms
                .max(profile.turn.interim_result_silence_ms);
        }
        profile.turn.namo_confidence_threshold =
            profile.turn.namo_confidence_threshold.clamp(0.0, 1.0);
        profile.turn.namo_context_max_tokens = profile.turn.namo_context_max_tokens.min(512);

        if !profile.asr.model.supports_completion()
            || profile.asr.model.language() != profile.asr.language
        {
            profile.asr.model = AsrModel::default_for_language(profile.asr.language);
            profile.asr.language = profile.asr.model.language();
        }
        if !profile.asr.model.supports_precision(profile.asr.precision) {
            profile.asr.precision = profile.asr.model.default_precision();
        }
        let legacy_beam_search_enabled = profile.asr.legacy_beam_search_enabled.take();
        if profile.asr.mode == AsrMode::Missing {
            profile.asr.mode = if legacy_beam_search_enabled == Some(true) {
                AsrMode::Accurate
            } else {
                AsrMode::Fast
            };
        }
        if !supports_accurate_asr_mode(profile.asr.model) {
            profile.asr.mode = AsrMode::Fast;
        }
        profile.asr.interim_model =
            normalize_interim_asr_model(profile.asr.model, profile.asr.interim_model);
        normalize_asr_runtime_profiles(&mut profile.asr.runtime_profiles);
        normalize_enabled_asr_models(&mut profile.asr.enabled_models);
        profile.asr.hotwords = normalize_asr_hotwords(std::mem::take(&mut profile.asr.hotwords));
        if !profile.asr.enabled_models.contains(&profile.asr.model) {
            profile.asr.enabled_models.push(profile.asr.model);
        }
        profile.asr.num_threads = profile.asr.num_threads.max(0);
    }
}

impl ParapperConfig {
    pub fn resolved_stt_profile(&self, profile_id: &str) -> Result<&SttProfileConfig> {
        self.stt_profiles
            .iter()
            .find(|profile| profile.id == profile_id)
            .with_context(|| format!("STT profile {profile_id:?} is not configured"))
    }

    pub fn config_for_stt_profile(&self, profile_id: &str) -> Result<Self> {
        let profile = self.resolved_stt_profile(profile_id)?;
        anyhow::ensure!(
            profile.input.kind.is_desktop_audio(),
            "LAN caption profiles do not capture audio"
        );
        let mut config = self.clone();
        // The resolved lane is a flat runtime config. Keeping sibling profiles
        // here would make aggregate helpers inspect unrelated lanes.
        config.stt_profiles.clear();
        config.input.source_kind = InputSourceKind::DesktopAudio;
        config
            .input
            .device_host
            .clone_from(&profile.input.device_host);
        config.input.device_id.clone_from(&profile.input.device_id);
        config
            .input
            .device_name
            .clone_from(&profile.input.device_name);
        config.input.volume_db = profile.input.volume_db;
        config.input.muted = profile.input.muted;
        config.noise_cancellation = profile.noise_cancellation.clone();
        config.segmentation = profile.segmentation.clone();
        config.turn = profile.turn.clone();
        config.asr = profile.asr.clone();
        Ok(config)
    }

    pub(super) fn validate_stt_profiles(&self) -> Result<()> {
        if self.stt_profiles.is_empty() {
            return Ok(());
        }
        if self.input.capture_endpoint.is_some() || !self.input.recognition_sources.is_empty() {
            bail!("stt_profiles cannot be mixed with explicit capture");
        }
        if self.input.source_kind != InputSourceKind::DesktopAudio {
            bail!("stt_profiles require desktop audio input");
        }
        if !self.stt_profiles.iter().any(|profile| profile.enabled) {
            bail!("STT profile mode requires at least one enabled STT profile");
        }

        let mut ids = HashSet::new();
        let mut names = HashSet::new();
        for profile in &self.stt_profiles {
            validate_non_empty("STT profile id", &profile.id)?;
            validate_non_empty("STT profile name", &profile.name)?;
            if !ids.insert(profile.id.trim()) {
                bail!("STT profile ids must be unique");
            }
            if !names.insert(profile.name.trim()) {
                bail!("STT profile names must be unique");
            }
            if !(MIN_INPUT_VOLUME_DB..=MAX_INPUT_VOLUME_DB).contains(&profile.input.volume_db) {
                bail!(
                    "STT profile {:?} volume must be between -40 and +20 dB",
                    profile.id
                );
            }
            match (
                profile.input.kind,
                profile.input.device_host.as_deref(),
                profile.input.device_id.as_deref(),
            ) {
                (SttProfileInputKind::LanCaption, None, None)
                    if profile.input.device_name.is_none() && profile.input.channel_index == 0 => {}
                (SttProfileInputKind::LanCaption, _, _) => {
                    bail!("LAN caption profiles cannot configure an audio device or channel");
                }
                (SttProfileInputKind::DesktopAudio, None, None) => {
                    if profile.input.channel_index != 0 {
                        bail!("a device-less STT profile must use channel index 0");
                    }
                }
                (SttProfileInputKind::DesktopAudio, Some(host), Some(device)) => {
                    validate_non_empty("STT profile device host", host)?;
                    validate_non_empty("STT profile device id", device)?;
                    if let Some(name) = profile.input.device_name.as_deref() {
                        validate_non_empty("STT profile device name", name)?;
                    }
                }
                _ => {
                    bail!("STT profile device host and id must be provided together");
                }
            }
            if !profile.asr.runtime_profiles.is_empty() {
                bail!(
                    "STT profile {:?} must not define nested ASR runtime profiles",
                    profile.id
                );
            }
            validate_asr_hotwords(&profile.asr.hotwords)?;
            if let Some(delivery_profile_id) = profile.delivery_profile_id.as_deref() {
                validate_non_empty("STT profile delivery profile id", delivery_profile_id)?;
                if !self
                    .delivery_profiles
                    .iter()
                    .any(|delivery| delivery.id == delivery_profile_id)
                {
                    bail!(
                        "STT profile {:?} references unknown delivery profile {delivery_profile_id:?}",
                        profile.id
                    );
                }
            }
        }
        Ok(())
    }
}
