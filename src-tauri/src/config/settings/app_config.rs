use std::{
    collections::HashSet,
    net::{IpAddr, SocketAddr},
};

use anyhow::{Context, Result};
use parapper_models::{asr::AsrModelConfig, vad::SILERO};
use serde::{Deserialize, Serialize, Serializer};

use crate::config::{
    AsrLanguage, AsrModel, AsrPrecision, LocalTranslationModel, NeoSendTiming,
    NoiseCancellationModel, SpeechMapping, TranslationMapping, TurnDetector,
    asr::{deserialize_model_id, deserialize_model_ids},
};

use super::{
    AsrRuntimeProfileConfig, DeliveryProfileConfig, HttpDeliveryProfileConfig, InputConfig,
    SttProfileConfig, hotwords::validate_asr_hotwords, normalization::supports_accurate_asr_mode,
};
#[cfg(test)]
use crate::config::{TurnDetectorClass, TurnDetectorModel};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ParapperConfig {
    #[serde(flatten)]
    pub neo: NeoConfig,
    #[serde(flatten)]
    pub input: InputConfig,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delivery_profiles: Vec<DeliveryProfileConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub http_delivery_profiles: Vec<HttpDeliveryProfileConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stt_profiles: Vec<SttProfileConfig>,
    #[serde(flatten)]
    pub streaming_recognition: StreamingRecognitionConfig,
    #[serde(flatten)]
    pub asr: AsrConfig,
    #[serde(flatten)]
    pub translation: TranslationConfig,
    #[serde(flatten)]
    pub speech: SpeechConfig,
    #[serde(flatten)]
    pub models: ModelStorageConfig,
    #[serde(flatten)]
    pub segmentation: SegmentationConfig,
    #[serde(flatten)]
    pub turn: TurnConfig,
    #[serde(flatten)]
    pub noise_cancellation: NoiseCancellationConfig,
    #[serde(flatten)]
    pub vrc: VrcConfig,
    #[serde(flatten)]
    pub debug: DebugConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct NeoConfig {
    #[serde(rename = "neo_http_enabled")]
    pub http_enabled: bool,
    #[serde(rename = "neo_http_port")]
    pub http_port: u16,
    #[serde(rename = "neo_send_timing", skip_serializing)]
    pub send_timing: NeoSendTiming,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StreamingRecognitionOutputMode {
    #[default]
    WebSocketOnly,
    WebSocketAndDesktop,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum DeveloperConnectionMode {
    Http,
    #[default]
    WebSocket,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct StreamingRecognitionConfig {
    #[serde(rename = "streaming_recognition_enabled")]
    pub enabled: bool,
    #[serde(rename = "developer_connection_mode")]
    pub mode: DeveloperConnectionMode,
    #[serde(rename = "developer_http_url")]
    pub http_url: String,
    #[serde(rename = "streaming_recognition_bind_address")]
    pub bind_address: String,
    #[serde(rename = "streaming_recognition_port")]
    pub port: u16,
    #[serde(rename = "streaming_recognition_api_key")]
    pub api_key: Option<String>,
    #[serde(rename = "streaming_recognition_output_mode")]
    pub output_mode: StreamingRecognitionOutputMode,
}

impl StreamingRecognitionConfig {
    pub(crate) fn validated_bind_addr(&self) -> Result<SocketAddr> {
        let ip = self
            .bind_address
            .trim()
            .parse::<IpAddr>()
            .with_context(|| {
                format!(
                    "invalid streaming recognition bind address: {}",
                    self.bind_address
                )
            })?;
        if self.port == 0 {
            anyhow::bail!("streaming recognition port must be between 1 and 65535");
        }
        if !ip.is_loopback()
            && self
                .api_key
                .as_deref()
                .is_none_or(|key| key.trim().is_empty())
        {
            anyhow::bail!(
                "an API key is required when streaming recognition accepts LAN connections"
            );
        }
        Ok(SocketAddr::new(ip, self.port))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AsrConfig {
    #[serde(rename = "asr_language")]
    pub language: AsrLanguage,
    #[serde(rename = "asr_model", deserialize_with = "deserialize_model_id")]
    pub model: AsrModel,
    #[serde(rename = "interim_asr_model")]
    pub interim_model: Option<AsrModelConfig>,
    #[serde(rename = "asr_precision")]
    pub precision: AsrPrecision,
    #[serde(rename = "asr_num_threads")]
    pub num_threads: i32,
    #[serde(rename = "asr_mode", default = "missing_asr_mode")]
    pub mode: AsrMode,
    /// Read-only migration input for v0.4 configurations.  The normalized
    /// config translates `true` to [`AsrMode::Accurate`] and always clears
    /// this field, so all newly written configs use `asr_mode` exclusively.
    #[serde(rename = "asr_beam_search_enabled", default, skip_serializing)]
    pub(super) legacy_beam_search_enabled: Option<bool>,
    #[serde(rename = "asr_hotwords_enabled")]
    pub hotwords_enabled: bool,
    /// Persisted context-bias entries used by `ReazonSpeech` beam decoding.
    ///
    /// The entries intentionally remain in the application configuration even
    /// when beam search is disabled.  The recognition model factory applies
    /// them only when the user opted into the Reazon beam mode.
    #[serde(rename = "asr_hotwords")]
    pub hotwords: Vec<AsrHotword>,
    #[serde(rename = "asr_normalize_input_audio")]
    pub normalize_input_audio: bool,
    #[serde(rename = "multilingual_asr_enabled")]
    pub multilingual_enabled: bool,
    #[serde(
        rename = "enabled_asr_models",
        deserialize_with = "deserialize_model_ids"
    )]
    pub enabled_models: Vec<AsrModel>,
    #[serde(
        rename = "asr_runtime_profiles",
        alias = "runtime_profiles",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub runtime_profiles: Vec<AsrRuntimeProfileConfig>,
}

/// User-facing decoding preset.  Model-specific decoder tuning remains in
/// the host; this persisted value intentionally exposes no beam/gate knobs.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum AsrMode {
    #[default]
    Fast,
    Accurate,
    /// Internal deserialization sentinel used only before configuration
    /// normalization. It lets the v0.4 beam flag migrate old files without
    /// overriding an explicit v0.5 `asr_mode` value in mixed-version files.
    #[doc(hidden)]
    #[serde(skip)]
    Missing,
}

const fn missing_asr_mode() -> AsrMode {
    AsrMode::Missing
}

impl Serialize for AsrMode {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Accurate => serializer.serialize_str("accurate"),
            // A direct serde caller may serialize an old config before the
            // app's normalization boundary. Keep that write valid and safe;
            // normal loading still promotes legacy `true` to Accurate first.
            Self::Fast | Self::Missing => serializer.serialize_str("fast"),
        }
    }
}

/// A user-managed ASR context-bias entry.
///
/// `surface` is the text shown in the transcript.  `readings` contains
/// optional spoken forms; they are stored canonically as hiragana so that a
/// user may enter either hiragana or katakana without creating duplicate
/// graph branches. `score` is an optional positive phrase-level likelihood
/// multiplier that overrides the product default (x100), not a raw log
/// score. The model backend converts this DTO into its own tokenized graph.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AsrHotword {
    pub surface: String,
    #[serde(default)]
    pub readings: Vec<String>,
    #[serde(default)]
    pub score: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TranslationConfig {
    #[serde(rename = "translation_enabled")]
    pub enabled: bool,
    #[serde(rename = "ync_plugin_port", alias = "translation_plugin_http_port")]
    pub ync_plugin_port: u16,
    #[serde(rename = "translation_local_server_port")]
    pub local_server_port: u16,
    #[serde(rename = "translation_local_server_model")]
    pub local_server_model: LocalTranslationModel,
    #[serde(rename = "translation_send_timing")]
    pub send_timing: NeoSendTiming,
    #[serde(rename = "translation_mappings")]
    pub mappings: Vec<TranslationMapping>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct SpeechConfig {
    #[serde(rename = "speech_mappings")]
    pub mappings: Vec<SpeechMapping>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(default)]
pub struct ModelStorageConfig {
    #[serde(rename = "model_dir")]
    pub dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SegmentationConfig {
    #[serde(rename = "vad_threshold")]
    pub vad_threshold: f32,
    #[serde(rename = "vad_interval_ms")]
    pub vad_interval_ms: u32,
    #[serde(rename = "segment_start_speech_ms")]
    pub segment_start_speech_ms: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TurnConfig {
    #[serde(rename = "turn_detector")]
    pub detector: TurnDetector,
    #[serde(rename = "interim_result_enabled")]
    pub interim_result_enabled: bool,
    #[serde(rename = "interim_result_silence_ms")]
    pub interim_result_silence_ms: u32,
    #[serde(rename = "turn_check_silence_ms")]
    pub check_silence_ms: u32,
    #[serde(rename = "namo_turn_confidence_threshold")]
    pub namo_confidence_threshold: f32,
    #[serde(rename = "namo_context_max_tokens")]
    pub namo_context_max_tokens: u32,
    #[serde(rename = "turn_rerecognize_full_on_complete")]
    pub rerecognize_full_on_complete: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct NoiseCancellationConfig {
    #[serde(rename = "noise_cancellation_enabled")]
    pub enabled: bool,
    #[serde(rename = "noise_cancellation_model")]
    pub model: NoiseCancellationModel,
    #[serde(
        rename = "noise_cancellation_target",
        default = "legacy_noise_cancellation_target"
    )]
    pub target: NoiseCancellationTarget,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum NoiseCancellationTarget {
    #[default]
    VadOnly,
    VadAndAsr,
}

const fn legacy_noise_cancellation_target() -> NoiseCancellationTarget {
    NoiseCancellationTarget::VadAndAsr
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(default)]
pub struct VrcConfig {
    #[serde(rename = "vrc_osc_micmute")]
    pub osc_micmute: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct DebugConfig {
    #[serde(rename = "debug_asr_audio_playback")]
    pub asr_audio_playback: bool,
    pub recognition_log_limit: Option<usize>,
    pub debug_audio_log_limit: Option<usize>,
}

impl Default for NeoConfig {
    fn default() -> Self {
        Self {
            http_enabled: false,
            http_port: 15520,
            send_timing: NeoSendTiming::Interim,
        }
    }
}

pub(super) fn validate_non_empty(field: &str, value: &str) -> Result<()> {
    if value.trim().is_empty() {
        anyhow::bail!("{field} must not be empty");
    }
    Ok(())
}

impl Default for StreamingRecognitionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: DeveloperConnectionMode::WebSocket,
            http_url: "http://127.0.0.1:15522/api/events".to_string(),
            bind_address: "127.0.0.1".to_string(),
            port: 18082,
            api_key: None,
            output_mode: StreamingRecognitionOutputMode::WebSocketOnly,
        }
    }
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            language: AsrLanguage::Japanese,
            model: AsrModel::ReazonSpeechK2V2,
            interim_model: None,
            precision: AsrPrecision::Int8Float32,
            num_threads: 4,
            mode: AsrMode::Fast,
            legacy_beam_search_enabled: None,
            hotwords_enabled: false,
            hotwords: Vec::new(),
            normalize_input_audio: true,
            multilingual_enabled: false,
            enabled_models: vec![
                AsrModel::ReazonSpeechK2V2,
                AsrModel::NemoParakeetTdt0_6BV2Int8,
            ],
            runtime_profiles: Vec::new(),
        }
    }
}

impl Default for TranslationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            ync_plugin_port: 8080,
            local_server_port: 18081,
            local_server_model: LocalTranslationModel::default(),
            send_timing: NeoSendTiming::Final,
            mappings: Vec::new(),
        }
    }
}

impl Default for SegmentationConfig {
    fn default() -> Self {
        Self {
            vad_threshold: 0.5,
            vad_interval_ms: SILERO.chunk_millis(),
            segment_start_speech_ms: 96,
        }
    }
}

impl Default for TurnConfig {
    fn default() -> Self {
        Self {
            detector: TurnDetector::Morph,
            interim_result_enabled: true,
            interim_result_silence_ms: 96,
            check_silence_ms: 320,
            namo_confidence_threshold: 0.8,
            namo_context_max_tokens: 256,
            rerecognize_full_on_complete: false,
        }
    }
}

impl Default for NoiseCancellationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model: NoiseCancellationModel::UlUnas,
            target: NoiseCancellationTarget::VadOnly,
        }
    }
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            asr_audio_playback: false,
            recognition_log_limit: Some(500),
            debug_audio_log_limit: Some(20),
        }
    }
}

impl Default for ParapperConfig {
    fn default() -> Self {
        Self {
            neo: NeoConfig::default(),
            input: InputConfig::default(),
            delivery_profiles: Vec::new(),
            http_delivery_profiles: Vec::new(),
            stt_profiles: Vec::new(),
            streaming_recognition: StreamingRecognitionConfig::default(),
            asr: AsrConfig::default(),
            translation: TranslationConfig::default(),
            speech: SpeechConfig::default(),
            models: ModelStorageConfig::default(),
            segmentation: SegmentationConfig::default(),
            turn: TurnConfig::default(),
            noise_cancellation: NoiseCancellationConfig::default(),
            vrc: VrcConfig::default(),
            debug: DebugConfig::default(),
        }
        .normalized_for_platform()
    }
}

impl ParapperConfig {
    pub fn neo_http_supported() -> bool {
        !cfg!(any(
            target_os = "macos",
            target_os = "android",
            target_os = "ios"
        ))
    }

    pub fn vrc_osc_supported() -> bool {
        !cfg!(any(
            target_os = "macos",
            target_os = "android",
            target_os = "ios"
        ))
    }

    pub(crate) const fn external_http_supported() -> bool {
        !cfg!(target_os = "android")
    }

    pub fn required_asr_models(&self) -> Vec<AsrModel> {
        let mut models = Vec::new();
        for model_config in self.required_asr_model_configs() {
            push_unique_asr_model(&mut models, Some(model_config.model));
        }
        models
    }

    pub(crate) fn enabled_audio_stt_profiles(&self) -> impl Iterator<Item = &SttProfileConfig> {
        self.stt_profiles
            .iter()
            .filter(|profile| profile.enabled && profile.input.kind.is_desktop_audio())
    }

    pub(crate) fn has_local_audio_recognition(&self) -> bool {
        self.stt_profiles.is_empty() || self.enabled_audio_stt_profiles().next().is_some()
    }

    /// Runtime sessions are shared only when both the model and its parameters match.
    pub fn required_asr_model_configs(&self) -> Vec<AsrModelConfig> {
        let model_configs: Vec<_> = if !self.stt_profiles.is_empty() {
            self.enabled_audio_stt_profiles()
                .flat_map(|profile| asr_model_configs(&profile.asr))
                .collect()
        } else if self.input.capture_endpoint.is_some() {
            self.asr
                .runtime_profiles
                .iter()
                .map(|profile| profile.model_config)
                .collect()
        } else {
            asr_model_configs(&self.asr)
        };
        let mut seen = HashSet::new();
        model_configs
            .into_iter()
            .filter(|model_config| seen.insert(*model_config))
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn completion_asr_model(&self) -> AsrModel {
        self.asr.model
    }

    pub(crate) fn effective_asr_num_threads(&self) -> i32 {
        if self.asr.num_threads > 0 {
            return self.asr.num_threads;
        }
        std::thread::available_parallelism()
            .map(usize::from)
            .ok()
            .and_then(|threads| i32::try_from(threads).ok())
            .filter(|threads| *threads > 0)
            .unwrap_or(1)
    }

    pub fn asr_precision_for(&self, model: AsrModel) -> AsrPrecision {
        if model == self.asr.model {
            self.asr.precision
        } else {
            model.default_precision()
        }
    }

    /// Returns whether the selected model and user settings can apply the
    /// persisted context-bias list. The list itself is always preserved,
    /// including while fast mode is active.
    #[must_use]
    pub fn hotwords_enabled(&self) -> bool {
        self.asr.hotwords_enabled
            && self.asr.mode == AsrMode::Accurate
            && supports_accurate_asr_mode(self.asr.model)
            && !self.asr.hotwords.is_empty()
    }

    #[cfg(test)]
    pub fn turn_detector_class(&self) -> TurnDetectorClass {
        self.turn.detector.class()
    }

    #[cfg(test)]
    pub fn turn_detector_model(&self) -> Option<TurnDetectorModel> {
        self.turn_detector_class().model()
    }

    pub fn uses_namo_turn_detector(&self) -> bool {
        if !self.stt_profiles.is_empty() {
            return self
                .enabled_audio_stt_profiles()
                .any(|profile| profile.turn.detector.uses_namo_model());
        }
        self.turn.detector.uses_namo_model()
    }

    pub fn uses_morph_turn_boundary(&self) -> bool {
        if !self.stt_profiles.is_empty() {
            return self
                .enabled_audio_stt_profiles()
                .any(|profile| profile.turn.detector.uses_morph_boundary());
        }
        self.turn.detector.uses_morph_boundary()
    }

    #[cfg(test)]
    pub fn confirms_normal_end_with_namo(&self) -> bool {
        self.turn.detector.confirms_normal_end_with_namo()
    }

    #[cfg(test)]
    pub fn uses_deferred_turn_completion(&self) -> bool {
        self.turn.detector.uses_deferred_turn_completion()
    }

    #[cfg(test)]
    pub fn can_connect_interim_after_completion(&self) -> bool {
        self.turn.detector.can_connect_interim_after_completion()
    }

    pub fn required_namo_turn_detector_languages(&self) -> Vec<AsrLanguage> {
        if !self.stt_profiles.is_empty() {
            let mut languages = self
                .enabled_audio_stt_profiles()
                .filter(|profile| profile.turn.detector.uses_namo_model())
                .flat_map(stt_profile_required_asr_models)
                .map(AsrModel::language)
                .collect::<Vec<_>>();
            normalize_asr_languages(&mut languages);
            return languages;
        }
        if !self.uses_namo_turn_detector() {
            return Vec::new();
        }
        let mut languages = self
            .required_asr_models()
            .into_iter()
            .map(AsrModel::language)
            .collect::<Vec<_>>();
        normalize_asr_languages(&mut languages);
        languages
    }

    pub fn requires_japanese_morph_analyzer(&self) -> bool {
        if !self.stt_profiles.is_empty() {
            return self
                .enabled_audio_stt_profiles()
                .filter(|profile| profile.turn.detector.uses_morph_boundary())
                .flat_map(stt_profile_required_asr_models)
                .any(|model| model.language() == AsrLanguage::Japanese);
        }
        self.uses_morph_turn_boundary()
            && self
                .required_asr_models()
                .into_iter()
                .any(|model| model.language() == AsrLanguage::Japanese)
    }

    /// Validates user-authored values that cannot be repaired without
    /// changing the intended context-bias rule.  Callers that accept config
    /// updates should run this before `normalized()` so the UI receives an
    /// actionable error instead of silently losing an entry.
    pub fn validate(&self) -> Result<()> {
        self.validate_stt_profiles()?;
        self.input.validate()?;
        self.validate_asr_runtime_profiles_and_routes()?;
        self.validate_delivery_profiles()?;
        validate_asr_hotwords(&self.asr.hotwords)
    }
}

pub(super) fn push_unique_asr_model(models: &mut Vec<AsrModel>, model: Option<AsrModel>) {
    let Some(model) = model else {
        return;
    };
    if !models.contains(&model) {
        models.push(model);
    }
}

fn asr_model_configs(config: &AsrConfig) -> Vec<AsrModelConfig> {
    let mut model_configs = if config.multilingual_enabled {
        config
            .enabled_models
            .iter()
            .copied()
            .filter(|model| {
                config
                    .interim_model
                    .is_none_or(|model_config| model_config.model != *model)
            })
            .map(AsrModelConfig::with_default_params)
            .collect()
    } else {
        vec![AsrModelConfig::with_default_params(config.model)]
    };
    model_configs.extend(config.interim_model);
    model_configs
}

fn stt_profile_required_asr_models(profile: &SttProfileConfig) -> Vec<AsrModel> {
    asr_model_configs(&profile.asr)
        .into_iter()
        .map(|model_config| model_config.model)
        .collect()
}

fn normalize_asr_languages(languages: &mut Vec<AsrLanguage>) {
    languages.sort_by_key(|language| match language {
        AsrLanguage::Japanese => 0,
        AsrLanguage::English => 1,
        AsrLanguage::EuropeanMultilingual => 2,
        AsrLanguage::Multilingual => 3,
    });
    languages.dedup();
}
