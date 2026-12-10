use parapper_models::asr::AsrModelConfig;
use serde::{Deserialize, Deserializer, de::IntoDeserializer};

pub use parapper_models::asr::{
    AsrLanguage, AsrModel, AsrModelCapability, AsrModelImplementation, AsrModelInfo, AsrPrecision,
    AsrStreamLanguage,
};

/// Reads a stored model ID in a field that tracks only the model family.
pub(super) fn deserialize_model_id<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<AsrModel, D::Error> {
    let id = String::deserialize(deserializer)?;
    AsrModelConfig::deserialize(id.into_deserializer()).map(|model_config| model_config.model)
}

#[derive(Deserialize)]
#[serde(transparent)]
struct SavedModelId(#[serde(deserialize_with = "deserialize_model_id")] AsrModel);

pub(super) fn deserialize_model_ids<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<AsrModel>, D::Error> {
    Vec::<SavedModelId>::deserialize(deserializer)
        .map(|ids| ids.into_iter().map(|id| id.0).collect())
}
