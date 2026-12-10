use serde::{
    Deserialize, Deserializer, Serialize,
    de::{Error, IntoDeserializer},
};

use super::{
    AsrModel,
    contracts::{DEFAULT_NEMOTRON_LATENCY_MS, NemotronExport, NemotronLatency},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct NemotronParams {
    latency_ms: u32,
}

/// The model and the parameters used to construct one recognition engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct AsrModelConfig {
    pub model: AsrModel,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<NemotronParams>,
}

impl AsrModelConfig {
    /// Uses the default recognition parameters for this model.
    #[must_use]
    pub fn with_default_params(model: AsrModel) -> Self {
        let params = model.is_nemotron().then_some(NemotronParams {
            latency_ms: DEFAULT_NEMOTRON_LATENCY_MS,
        });
        Self { model, params }
    }

    #[must_use]
    pub fn nemotron(model: AsrModel, latency_ms: u32) -> Option<Self> {
        NemotronExport::for_model(model)?;
        NemotronLatency::from_ms(latency_ms)?;
        Some(Self {
            model,
            params: Some(NemotronParams { latency_ms }),
        })
    }

    #[must_use]
    pub fn latency_ms(self) -> Option<u32> {
        self.params.map(|params| params.latency_ms)
    }

    /// The latency-qualified ID used by v1 text event APIs.
    #[must_use]
    pub fn legacy_nemotron_id(self) -> Option<String> {
        let (prefix, suffix) = legacy_id_parts(NemotronExport::for_model(self.model)?);
        Some(format!("{prefix}_{}ms_{suffix}", self.latency_ms()?))
    }

    fn from_legacy_id(id: &str) -> Option<Self> {
        NemotronExport::ALL.into_iter().find_map(|export| {
            let (prefix, suffix) = legacy_id_parts(export);
            let (latency, kind) = id
                .strip_prefix(prefix)?
                .strip_prefix('_')?
                .split_once("ms_")?;
            if kind != suffix || latency.starts_with(['0', '+']) {
                return None;
            }
            Self::nemotron(export.model(), latency.parse().ok()?)
        })
    }
}

fn legacy_id_parts(export: NemotronExport) -> (&'static str, &'static str) {
    match export {
        NemotronExport::OfficialEnglish => ("nemotron_speech_streaming_en_0_6b", "int8"),
        NemotronExport::OfficialMultilingual => ("nemotron_3_5_asr_streaming_0_6b", "int8"),
        NemotronExport::JapaneseFineTuned => ("nemotron_ja", "local"),
    }
}

impl<'de> Deserialize<'de> for AsrModelConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Id(String),
            Selection {
                model: String,
                #[serde(default)]
                params: Option<NemotronParams>,
            },
        }

        let (id, params) = match Wire::deserialize(deserializer)? {
            Wire::Id(id) => (id, None),
            Wire::Selection { model, params } => (model, params),
        };
        let model_config = match Self::from_legacy_id(&id) {
            Some(model_config) => model_config,
            None => {
                Self::with_default_params(AsrModel::deserialize(id.as_str().into_deserializer())?)
            }
        };
        if let Some(NemotronParams { latency_ms }) = params {
            return Self::nemotron(model_config.model, latency_ms).ok_or_else(|| {
                D::Error::custom(format!("unsupported ASR latency {latency_ms} ms for {id}"))
            });
        }
        Ok(model_config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_nemotron_ids_are_read_as_model_configs_and_keep_the_exact_latency() {
        for export in NemotronExport::ALL {
            for latency in super::super::contracts::NEMOTRON_LATENCIES {
                let model_config =
                    AsrModelConfig::nemotron(export.model(), latency.milliseconds).unwrap();
                let id = model_config.legacy_nemotron_id().unwrap();
                let saved_id = serde_json::json!(id);
                assert!(serde_json::from_value::<AsrModel>(saved_id.clone()).is_err());
                let restored: AsrModelConfig = serde_json::from_value(saved_id).unwrap();
                assert_eq!(restored, model_config);
            }
        }
    }

    #[test]
    fn unsupported_latency_cannot_silently_select_a_different_session() {
        for (model, latency_ms) in [
            (AsrModel::NemotronJaLocal, 200),
            (AsrModel::KanariaJaLocal, 160),
        ] {
            let invalid =
                serde_json::json!({ "model": model, "params": { "latency_ms": latency_ms } });
            let error = serde_json::from_value::<AsrModelConfig>(invalid).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("unsupported ASR latency {latency_ms} ms"))
            );
        }
    }
}
