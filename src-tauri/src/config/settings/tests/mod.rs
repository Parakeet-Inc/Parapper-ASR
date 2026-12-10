mod android;
mod asr_and_turn;
mod capture;
mod defaults;
mod fixtures;
mod hotwords;
mod mapping;
mod persistence;
mod profiles;
mod routing;

use crate::config::{
    AsrConfig, AsrHotword, AsrLanguage, AsrMode, AsrModel, AsrModelCapability,
    AsrModelImplementation, AsrPrecision, AsrRoutePolicyConfig, AsrRuntimeProfileConfig,
    CaptureEndpointConfig, DeliveryProfileConfig, DeliveryRouteSnapshot, DeveloperConnectionMode,
    HttpArtifactKind, HttpDeliveryProfileConfig, HttpPayloadFormat, InputSourceKind,
    LocalTranslationModel, LocalTtsVoice, NeoSendTiming, NoiseCancellationConfig,
    NoiseCancellationModel, NoiseCancellationTarget, ParapperConfig, RecognitionSourceConfig,
    ResolvedAsrRoutePolicy, SegmentationConfig, SpeechBackend, SpeechMapping, SpeechSourceKind,
    SttProfileConfig, SttProfileDisplayColor, SttProfileInputConfig, SttProfileInputKind,
    TranslationBackend, TranslationLanguage, TranslationMapping, TurnConfig, TurnDetector,
    TurnDetectorClass, TurnDetectorModel,
};
use fixtures::{config_with, explicit_capture_config, stt_profile, temporary_config_path};
use parapper_models::asr::AsrModelConfig;
use std::fs;
