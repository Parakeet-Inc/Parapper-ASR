mod app_config;
mod hotwords;
mod input;
mod normalization;
mod persistence;
mod platform;
mod profiles;
mod routing;

pub use app_config::{
    AsrConfig, AsrHotword, AsrMode, DebugConfig, DeveloperConnectionMode, ModelStorageConfig,
    NeoConfig, NoiseCancellationConfig, NoiseCancellationTarget, ParapperConfig,
    SegmentationConfig, SpeechConfig, StreamingRecognitionConfig, StreamingRecognitionOutputMode,
    TranslationConfig, TurnConfig, VrcConfig,
};
pub use input::{CaptureEndpointConfig, InputConfig, InputSourceKind, RecognitionSourceConfig};
pub(crate) use normalization::{MIN_INPUT_VOLUME_DB, normalize_input_volume_db};
pub use parapper_stt_engine::SttProfileDisplayColor;
pub use profiles::{SttProfileConfig, SttProfileInputConfig, SttProfileInputKind};
pub use routing::{
    AsrRoutePolicyConfig, AsrRuntimeProfileConfig, DeliveryProfileConfig, DeliveryRouteSnapshot,
    HttpArtifactKind, HttpDeliveryProfileConfig, HttpPayloadFormat, ResolvedAsrRoutePolicy,
};

#[cfg(test)]
mod tests;
