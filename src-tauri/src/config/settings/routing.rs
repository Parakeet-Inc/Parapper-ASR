use super::{
    ParapperConfig,
    app_config::{push_unique_asr_model, validate_non_empty},
    normalization::non_empty_trimmed,
};
use crate::config::{AsrModel, NeoSendTiming};
use anyhow::{Context, Result, bail};
use parapper_models::asr::AsrModelConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeliveryProfileConfig {
    pub id: String,
    pub gui_enabled: bool,
    #[serde(default)]
    pub translation_mapping_ids: Vec<String>,
    #[serde(default)]
    pub speech_mapping_ids: Vec<String>,
    #[serde(default)]
    pub http_profile_ids: Vec<String>,
    pub neo_text_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HttpDeliveryProfileConfig {
    pub id: String,
    pub url: String,
    pub payload_format: HttpPayloadFormat,
    pub artifact_kinds: Vec<HttpArtifactKind>,
    pub send_timing: NeoSendTiming,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HttpPayloadFormat {
    TextEventV1,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum HttpArtifactKind {
    Recognition,
    Translation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryRouteSnapshot {
    pub profile_id: String,
    pub gui_enabled: bool,
    pub translation_mapping_ids: Vec<String>,
    pub speech_mapping_ids: Vec<String>,
    pub http_profiles: Vec<HttpDeliveryProfileConfig>,
    pub neo_text_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AsrRoutePolicyConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interim_runtime_id: Option<String>,
    pub completion_runtime_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AsrRuntimeProfileConfig {
    pub id: String,
    #[serde(flatten)]
    pub model_config: AsrModelConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedAsrRoutePolicy {
    pub interim_model: Option<AsrModelConfig>,
    pub completion_model: AsrModel,
}

pub(super) fn normalize_delivery_profiles(profiles: &mut [DeliveryProfileConfig]) {
    for profile in profiles {
        profile.id = profile.id.trim().to_string();
        normalize_profile_references(&mut profile.translation_mapping_ids);
        normalize_profile_references(&mut profile.speech_mapping_ids);
        normalize_profile_references(&mut profile.http_profile_ids);
    }
}

pub(super) fn normalize_http_delivery_profiles(profiles: &mut [HttpDeliveryProfileConfig]) {
    for profile in profiles {
        profile.id = profile.id.trim().to_string();
        profile.url = profile.url.trim().to_string();
    }
}

fn normalize_profile_references(references: &mut [String]) {
    for reference in references {
        *reference = reference.trim().to_string();
    }
}

fn unique_configured_ids<'a>(ids: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut unique = HashSet::new();
    ids.into_iter()
        .filter_map(non_empty_trimmed)
        .filter(|id| unique.insert(id.clone()))
        .collect()
}

pub(super) fn normalize_asr_runtime_profiles(profiles: &mut [AsrRuntimeProfileConfig]) {
    for profile in profiles {
        profile.id = profile.id.trim().to_string();
    }
}

fn ensure_runtime_profile(
    profiles: &mut Vec<AsrRuntimeProfileConfig>,
    preferred_id: &str,
    model_config: AsrModelConfig,
) -> String {
    if let Some(profile) = profiles
        .iter()
        .find(|profile| profile.model_config == model_config)
    {
        return profile.id.clone();
    }
    let mut id = preferred_id.to_owned();
    let mut suffix = 2_u32;
    while profiles.iter().any(|profile| profile.id == id) {
        id = format!("{preferred_id}-{suffix}");
        suffix += 1;
    }
    profiles.push(AsrRuntimeProfileConfig {
        id: id.clone(),
        model_config,
    });
    id
}

impl ParapperConfig {
    pub fn developer_http_enabled_for_source(&self, source_id: &str) -> bool {
        self.stt_profiles
            .iter()
            .find(|profile| profile.id == source_id)
            .is_none_or(|profile| profile.developer_http_enabled)
    }

    pub fn neo_http_enabled_for_source(&self, source_id: &str) -> bool {
        self.stt_profiles
            .iter()
            .find(|profile| profile.id == source_id)
            .is_none_or(|profile| profile.neo_http_enabled)
    }

    pub(super) fn normalize_mapping_sources(&mut self) {
        use crate::config::mapping::{DEFAULT_STT_PROFILE_ID, MappingInput};

        let known_ids: HashSet<&str> = if !self.stt_profiles.is_empty() {
            self.stt_profiles
                .iter()
                .map(|profile| profile.id.as_str())
                .collect()
        } else if self.input.capture_endpoint.is_some() {
            self.input
                .recognition_sources
                .iter()
                .map(|source| source.source_id.as_str())
                .collect()
        } else {
            HashSet::from([DEFAULT_STT_PROFILE_ID])
        };
        let inputs = self
            .translation
            .mappings
            .iter_mut()
            .map(|mapping| &mut mapping.input_source)
            .chain(
                self.speech
                    .mappings
                    .iter_mut()
                    .map(|mapping| &mut mapping.input_source),
            );
        for input in inputs {
            if let MappingInput::Profile { id } = input {
                if known_ids.contains(id.trim()) {
                    *id = id.trim().to_owned();
                } else {
                    *input = MappingInput::Unassigned;
                }
            }
        }
    }

    pub(crate) fn mapping_source_id<'a>(&self, source_id: &'a str) -> &'a str {
        if self.stt_profiles.is_empty()
            && self.input.capture_endpoint.is_none()
            && source_id == parapper_stt_engine::SourceId::LEGACY_SINGLE_SOURCE
        {
            crate::config::mapping::DEFAULT_STT_PROFILE_ID
        } else {
            source_id
        }
    }

    pub fn resolved_delivery_route_for_stt_profile(
        &self,
        profile_id: &str,
    ) -> Result<DeliveryRouteSnapshot> {
        let profile = self.resolved_stt_profile(profile_id)?;
        let mut route = profile.delivery_profile_id.as_deref().map_or_else(
            || Ok(self.legacy_delivery_route()),
            |id| self.delivery_route_for_profile(id),
        )?;
        self.apply_shared_processing_rules(&mut route);
        Ok(route)
    }

    /// STT profiles share translation and TTS; only delivery destinations
    /// retain their profile-specific routing and enable switches.
    pub(crate) fn apply_shared_processing_rules(&self, route: &mut DeliveryRouteSnapshot) {
        let shared = self.legacy_delivery_route();
        route.translation_mapping_ids = shared.translation_mapping_ids;
        route.speech_mapping_ids = shared.speech_mapping_ids;
    }

    pub fn resolved_asr_route_for_source(&self, source_id: &str) -> Result<ResolvedAsrRoutePolicy> {
        let source = self
            .input
            .recognition_sources
            .iter()
            .find(|source| source.source_id == source_id)
            .with_context(|| format!("recognition source {source_id:?} is not configured"))?;
        let policy = source
            .asr_route_policy
            .as_ref()
            .with_context(|| format!("recognition source {source_id:?} has no ASR route policy"))?;
        let completion_model = self
            .asr_runtime_model_config(&policy.completion_runtime_id)
            .with_context(|| {
                format!(
                    "recognition source {source_id:?} references missing completion runtime {:?}",
                    policy.completion_runtime_id
                )
            })?
            .model;
        if !completion_model.supports_completion() {
            anyhow::bail!(
                "recognition source {source_id:?} completion runtime {:?} uses model {completion_model:?}, which does not support completion",
                policy.completion_runtime_id
            );
        }
        let interim_model = policy
            .interim_runtime_id
            .as_deref()
            .map(|runtime_id| {
                self.asr_runtime_model_config(runtime_id).with_context(|| {
                    format!(
                        "recognition source {source_id:?} references missing interim runtime {runtime_id:?}"
                    )
                })
            })
            .transpose()?;
        Ok(ResolvedAsrRoutePolicy {
            interim_model,
            completion_model,
        })
    }

    /// Produces the per-source session configuration used by the Phase 4
    /// runtime pool boundary. It never substitutes the global flat model for a
    /// missing runtime reference.
    pub fn with_asr_route_for_source(&self, source_id: &str) -> Result<Self> {
        let route = self.resolved_asr_route_for_source(source_id)?;
        let mut config = self.clone();
        config.asr.model = route.completion_model;
        config.asr.language = route.completion_model.language();
        config.asr.interim_model = route.interim_model;
        config.asr.enabled_models = vec![route.completion_model];
        push_unique_asr_model(
            &mut config.asr.enabled_models,
            route.interim_model.map(|model_config| model_config.model),
        );
        Ok(config)
    }

    /// Resolves an explicit source's persisted delivery profile. Unlike the
    /// legacy wrapper, this never falls back to flat delivery settings.
    pub fn resolved_delivery_route_for_source(
        &self,
        source_id: &str,
    ) -> Result<DeliveryRouteSnapshot> {
        let source = self
            .input
            .recognition_sources
            .iter()
            .find(|source| source.source_id == source_id)
            .with_context(|| format!("recognition source {source_id:?} is not configured"))?;
        let profile_id = source
            .delivery_profile_id
            .as_deref()
            .with_context(|| format!("recognition source {source_id:?} has no delivery profile"))?;
        self.delivery_route_for_profile(profile_id)
    }

    /// Preserves the flat legacy output contract for the single-source
    /// wrapper. Explicit capture sources must use
    /// [`Self::resolved_delivery_route_for_source`] instead.
    pub fn legacy_delivery_route(&self) -> DeliveryRouteSnapshot {
        DeliveryRouteSnapshot {
            profile_id: "legacy-default".to_owned(),
            gui_enabled: true,
            translation_mapping_ids: unique_configured_ids(
                self.translation
                    .mappings
                    .iter()
                    .map(|mapping| mapping.id.as_str()),
            ),
            speech_mapping_ids: unique_configured_ids(
                self.speech
                    .mappings
                    .iter()
                    .map(|mapping| mapping.id.as_str()),
            ),
            http_profiles: Vec::new(),
            neo_text_enabled: self.neo.http_enabled,
        }
    }

    fn delivery_route_for_profile(&self, profile_id: &str) -> Result<DeliveryRouteSnapshot> {
        let profile = self
            .delivery_profiles
            .iter()
            .find(|profile| profile.id == profile_id)
            .with_context(|| format!("delivery profile {profile_id:?} is not configured"))?;
        let http_profiles = profile
            .http_profile_ids
            .iter()
            .map(|http_profile_id| {
                self.http_delivery_profiles
                    .iter()
                    .find(|profile| profile.id == *http_profile_id)
                    .cloned()
                    .with_context(|| {
                        format!(
                            "delivery profile {profile_id:?} references missing HTTP profile {http_profile_id:?}"
                        )
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DeliveryRouteSnapshot {
            profile_id: profile.id.clone(),
            gui_enabled: profile.gui_enabled,
            translation_mapping_ids: profile.translation_mapping_ids.clone(),
            speech_mapping_ids: profile.speech_mapping_ids.clone(),
            http_profiles,
            neo_text_enabled: profile.neo_text_enabled,
        })
    }

    fn asr_runtime_model_config(&self, runtime_id: &str) -> Option<AsrModelConfig> {
        self.asr
            .runtime_profiles
            .iter()
            .find(|profile| profile.id == runtime_id)
            .map(|profile| profile.model_config)
    }

    pub(super) fn migrate_explicit_asr_routes_from_flat_config(&mut self) {
        if self.input.capture_endpoint.is_none()
            || self.input.recognition_sources.is_empty()
            || self
                .input
                .recognition_sources
                .iter()
                .any(|source| source.asr_route_policy.is_some())
            || !self.asr.runtime_profiles.is_empty()
        {
            return;
        }
        let completion_runtime_id = ensure_runtime_profile(
            &mut self.asr.runtime_profiles,
            "legacy-completion",
            AsrModelConfig::with_default_params(self.asr.model),
        );
        let interim_runtime_id = self.asr.interim_model.map(|model| {
            ensure_runtime_profile(&mut self.asr.runtime_profiles, "legacy-interim", model)
        });
        for source in &mut self.input.recognition_sources {
            if source.asr_route_policy.is_none() {
                source.asr_route_policy = Some(AsrRoutePolicyConfig {
                    interim_runtime_id: interim_runtime_id.clone(),
                    completion_runtime_id: completion_runtime_id.clone(),
                });
            }
        }
    }

    pub(super) fn migrate_explicit_delivery_profiles_from_legacy(&mut self) {
        if self.input.capture_endpoint.is_none()
            || self.input.recognition_sources.is_empty()
            || self
                .input
                .recognition_sources
                .iter()
                .any(|source| source.delivery_profile_id.is_some())
            || !self.delivery_profiles.is_empty()
            || !self.http_delivery_profiles.is_empty()
        {
            return;
        }
        let legacy = self.legacy_delivery_route();
        self.delivery_profiles.push(DeliveryProfileConfig {
            id: legacy.profile_id,
            gui_enabled: legacy.gui_enabled,
            translation_mapping_ids: legacy.translation_mapping_ids,
            speech_mapping_ids: legacy.speech_mapping_ids,
            http_profile_ids: Vec::new(),
            neo_text_enabled: legacy.neo_text_enabled,
        });
        for source in &mut self.input.recognition_sources {
            source.delivery_profile_id = Some("legacy-default".to_owned());
        }
    }

    pub(super) fn validate_asr_runtime_profiles_and_routes(&self) -> Result<()> {
        if self.input.capture_endpoint.is_none() {
            return Ok(());
        }
        let mut ids = HashSet::new();
        for profile in &self.asr.runtime_profiles {
            validate_non_empty("ASR runtime profile id", &profile.id)?;
            if !ids.insert(profile.id.as_str()) {
                anyhow::bail!("ASR runtime profile ids must be unique");
            }
        }
        for source in &self.input.recognition_sources {
            let route = source.asr_route_policy.as_ref().with_context(|| {
                format!(
                    "recognition source {:?} requires an ASR route policy",
                    source.source_id
                )
            })?;
            validate_non_empty("ASR completion runtime id", &route.completion_runtime_id)?;
            if let Some(interim_id) = route.interim_runtime_id.as_deref() {
                validate_non_empty("ASR interim runtime id", interim_id)?;
                if self.asr_runtime_model_config(interim_id).is_none() {
                    anyhow::bail!(
                        "recognition source {:?} references unknown interim ASR runtime {interim_id:?}",
                        source.source_id
                    );
                }
            }
            let completion = self
                .asr_runtime_model_config(&route.completion_runtime_id)
                .with_context(|| {
                    format!(
                        "recognition source {:?} references unknown completion ASR runtime {:?}",
                        source.source_id, route.completion_runtime_id
                    )
                })?;
            if !completion.model.supports_completion() {
                anyhow::bail!(
                    "recognition source {:?} completion ASR runtime {:?} uses {completion:?}, which does not support completion",
                    source.source_id,
                    route.completion_runtime_id
                );
            }
        }
        Ok(())
    }

    pub(super) fn validate_delivery_profiles(&self) -> Result<()> {
        if self.input.capture_endpoint.is_none() && self.stt_profiles.is_empty() {
            return Ok(());
        }
        let translation_mapping_ids = self
            .translation
            .mappings
            .iter()
            .map(|mapping| mapping.id.as_str())
            .collect::<HashSet<_>>();
        let speech_mapping_ids = self
            .speech
            .mappings
            .iter()
            .map(|mapping| mapping.id.as_str())
            .collect::<HashSet<_>>();
        let mut profile_ids = HashSet::new();
        for profile in &self.delivery_profiles {
            validate_non_empty("delivery profile id", &profile.id)?;
            if !profile_ids.insert(profile.id.as_str()) {
                bail!("delivery profile ids must be unique");
            }
            // In STT-profile mode these are legacy snapshots, rebuilt from
            // the common rules during normalization. Deleted rules must not
            // prevent saving the common settings. Explicit capture routes
            // still validate their independently configured rule references.
            for mapping_id in profile
                .translation_mapping_ids
                .iter()
                .filter(|_| self.stt_profiles.is_empty())
            {
                validate_non_empty("delivery profile translation mapping id", mapping_id)?;
                if !translation_mapping_ids.contains(mapping_id.as_str()) {
                    bail!(
                        "delivery profile {:?} references unknown translation mapping {mapping_id:?}",
                        profile.id
                    );
                }
            }
            for mapping_id in profile
                .speech_mapping_ids
                .iter()
                .filter(|_| self.stt_profiles.is_empty())
            {
                validate_non_empty("delivery profile speech mapping id", mapping_id)?;
                if !speech_mapping_ids.contains(mapping_id.as_str()) {
                    bail!(
                        "delivery profile {:?} references unknown speech mapping {mapping_id:?}",
                        profile.id
                    );
                }
            }
            for http_id in &profile.http_profile_ids {
                validate_non_empty("delivery profile HTTP profile id", http_id)?;
            }
        }
        let http_profile_ids = self.validated_http_delivery_profile_ids()?;
        for profile in &self.delivery_profiles {
            for http_id in &profile.http_profile_ids {
                if !http_profile_ids.contains(http_id.as_str()) {
                    bail!(
                        "delivery profile {:?} references unknown HTTP profile {http_id:?}",
                        profile.id
                    );
                }
            }
        }
        for source in &self.input.recognition_sources {
            let profile_id = source.delivery_profile_id.as_deref().with_context(|| {
                format!(
                    "recognition source {:?} requires a delivery profile",
                    source.source_id
                )
            })?;
            validate_non_empty("recognition source delivery profile id", profile_id)?;
            if !profile_ids.contains(profile_id) {
                bail!(
                    "recognition source {:?} references unknown delivery profile {profile_id:?}",
                    source.source_id
                );
            }
        }
        for profile in &self.stt_profiles {
            if let Some(delivery_profile_id) = profile.delivery_profile_id.as_deref()
                && !profile_ids.contains(delivery_profile_id)
            {
                bail!(
                    "STT profile {:?} references unknown delivery profile {delivery_profile_id:?}",
                    profile.id
                );
            }
        }
        Ok(())
    }

    fn validated_http_delivery_profile_ids(&self) -> Result<HashSet<&str>> {
        let mut http_profile_ids = HashSet::new();
        for profile in &self.http_delivery_profiles {
            validate_non_empty("HTTP delivery profile id", &profile.id)?;
            if !http_profile_ids.insert(profile.id.as_str()) {
                bail!("HTTP delivery profile ids must be unique");
            }
            let url = reqwest::Url::parse(&profile.url).with_context(|| {
                format!("HTTP delivery profile {:?} has invalid URL", profile.id)
            })?;
            if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
                bail!(
                    "HTTP delivery profile {:?} must use an HTTP(S) URL",
                    profile.id
                );
            }
            if profile.artifact_kinds.is_empty() {
                bail!(
                    "HTTP delivery profile {:?} must select at least one artifact kind",
                    profile.id
                );
            }
        }
        Ok(http_profile_ids)
    }
}
