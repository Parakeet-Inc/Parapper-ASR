use parapper_models::asr::AsrModelConfig;

use std::{fs, path::Path};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::{
    AsrMode, AsrModel, LocalTranslationModel, NeoSendTiming, NoiseCancellationModel,
    NoiseCancellationTarget, ParapperConfig, TranslationBackend, TranslationLanguage,
    TranslationMapping, TurnDetector,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigPreset {
    pub name: String,
    pub built_in: bool,
    pub config: ParapperConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredConfigPreset {
    name: String,
    config: ParapperConfig,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct StoredConfigPresets {
    presets: Vec<StoredConfigPreset>,
}

pub fn load_config_presets(path: &Path) -> Result<Vec<ConfigPreset>> {
    Ok(merged_config_presets(load_stored_config_presets(path)?))
}

pub fn save_config_preset(
    path: &Path,
    name: String,
    config: ParapperConfig,
) -> Result<Vec<ConfigPreset>> {
    let name = normalized_preset_name(name)?;
    config.validate()?;
    let mut stored = load_stored_config_presets(path)?;
    let preset = StoredConfigPreset {
        name: name.clone(),
        config: config.normalized(),
    };

    if let Some(existing) = stored.presets.iter_mut().find(|preset| preset.name == name) {
        *existing = preset;
    } else {
        stored.presets.push(preset);
    }
    stored
        .presets
        .sort_by(|left, right| left.name.cmp(&right.name));
    save_stored_config_presets(path, &stored)?;

    Ok(merged_config_presets(stored))
}

pub fn delete_config_preset(path: &Path, name: String) -> Result<Vec<ConfigPreset>> {
    let name = normalized_preset_name(name)?;
    let mut stored = load_stored_config_presets(path)?;
    stored.presets.retain(|preset| preset.name != name);
    save_stored_config_presets(path, &stored)?;

    Ok(merged_config_presets(stored))
}

fn load_stored_config_presets(path: &Path) -> Result<StoredConfigPresets> {
    if !path.is_file() {
        return Ok(StoredConfigPresets::default());
    }
    let content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read config presets: {}", path.display()))?;
    serde_json::from_str::<StoredConfigPresets>(&content)
        .with_context(|| format!("Failed to parse config presets: {}", path.display()))
}

fn save_stored_config_presets(path: &Path, presets: &StoredConfigPresets) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create config preset dir: {}", parent.display()))?;
    }
    let content = serde_json::to_string_pretty(presets)?;
    fs::write(path, content)
        .with_context(|| format!("Failed to write config presets: {}", path.display()))
}

fn merged_config_presets(stored: StoredConfigPresets) -> Vec<ConfigPreset> {
    let mut presets = built_in_config_presets()
        .into_iter()
        .filter(|built_in| {
            !stored
                .presets
                .iter()
                .any(|stored| stored.name == built_in.name)
        })
        .collect::<Vec<_>>();
    presets.extend(stored.presets.into_iter().map(|preset| ConfigPreset {
        name: preset.name,
        built_in: false,
        config: preset.config.normalized(),
    }));
    presets
}

fn normalized_preset_name(name: String) -> Result<String> {
    let trimmed_len = name.trim().len();
    if trimmed_len == 0 {
        bail!("Config preset name is empty");
    }
    if trimmed_len == name.len() {
        Ok(name)
    } else {
        Ok(name.trim().to_string())
    }
}

#[derive(Clone, Copy)]
enum CaptionPreset {
    Lightweight,
    Accurate,
    Streaming,
    Translation,
}

fn built_in_config_presets() -> Vec<ConfigPreset> {
    use CaptionPreset::{Accurate, Lightweight, Streaming, Translation};
    use TranslationLanguage::{En, Ja};

    [
        ("日本語 軽量", Ja, Lightweight),
        ("日本語 高精度字幕", Ja, Accurate),
        ("日本語 ストリーミング字幕", Ja, Streaming),
        ("日本語 → 英語 翻訳字幕", Ja, Translation),
        ("English · Lightweight", En, Lightweight),
        ("English · Streaming captions", En, Streaming),
        ("English → Japanese · Translated captions", En, Translation),
    ]
    .into_iter()
    .map(|(name, language, mode)| ConfigPreset {
        name: name.to_string(),
        built_in: true,
        config: caption_config(language, mode),
    })
    .collect()
}

fn caption_config(language: TranslationLanguage, mode: CaptionPreset) -> ParapperConfig {
    let model = match language {
        TranslationLanguage::Ja => AsrModel::KanariaJaLocal,
        TranslationLanguage::En => AsrModel::NemoParakeetTdt0_6BV2Int8,
    };
    let lightweight = matches!(mode, CaptionPreset::Lightweight);
    let mut config = ParapperConfig::default();
    config.input.volume_db = 0.0;
    config.asr.language = model.language();
    config.asr.model = model;
    config.asr.precision = model.default_precision();
    config.asr.num_threads = 4;
    config.asr.normalize_input_audio = true;
    config.asr.multilingual_enabled = false;
    config.asr.enabled_models = vec![model];
    // Accurate decoding is supported only by the Japanese completion engine.
    config.asr.mode = if language == TranslationLanguage::Ja
        && matches!(mode, CaptionPreset::Accurate | CaptionPreset::Translation)
    {
        AsrMode::Accurate
    } else {
        AsrMode::Fast
    };
    config.asr.interim_model = match (language, mode) {
        (TranslationLanguage::Ja, CaptionPreset::Lightweight) => None,
        (TranslationLanguage::Ja, _) => Some(AsrModelConfig::with_default_params(
            AsrModel::NemotronJaLocal,
        )),
        (TranslationLanguage::En, CaptionPreset::Streaming) => {
            AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 560)
        }
        (TranslationLanguage::En, _) => None,
    };
    config.turn.detector = TurnDetector::Morph;
    config.turn.interim_result_enabled = !lightweight;
    config.turn.interim_result_silence_ms = if lightweight { 96 } else { 320 };
    config.turn.check_silence_ms = 320;
    config.turn.rerecognize_full_on_complete = !lightweight;
    config.segmentation.segment_start_speech_ms = 96;
    config.noise_cancellation.enabled = !lightweight;
    config.noise_cancellation.model = NoiseCancellationModel::UlUnas;
    config.noise_cancellation.target = NoiseCancellationTarget::VadOnly;
    config.translation.enabled = matches!(mode, CaptionPreset::Translation);
    config.translation.send_timing = NeoSendTiming::Final;
    config.translation.mappings = if config.translation.enabled {
        vec![TranslationMapping {
            id: format!(
                "translate-{}-{}",
                language.as_code(),
                language.other().as_code()
            ),
            input_source: crate::config::MappingInput::All,
            backend: TranslationBackend::Local,
            local_model: LocalTranslationModel::CatTranslate0_8BQ4KQuant,
            source_lang: language,
            target_lang: language.other(),
        }]
    } else {
        Vec::new()
    };
    config.speech.mappings = Vec::new();
    config.normalized()
}

#[cfg(test)]
mod tests {
    #[test]
    fn onboarding_presets_use_kanaria_tuned_nemotron_and_cat_translate() {
        use crate::config::{AsrMode, TranslationBackend, TranslationLanguage, TurnDetector};

        let presets = load_config_presets(std::path::Path::new("missing-presets.json")).unwrap();
        let cases = [
            (
                &[
                    (0, "日本語 軽量", None),
                    (1, "日本語 高精度字幕", Some(320)),
                    (2, "日本語 ストリーミング字幕", Some(320)),
                    (3, "日本語 → 英語 翻訳字幕", Some(320)),
                ][..],
                AsrModel::KanariaJaLocal,
                AsrModel::NemotronJaLocal,
                TranslationLanguage::Ja,
                AsrMode::Accurate,
            ),
            (
                &[
                    (0, "English · Lightweight", None),
                    (2, "English · Streaming captions", Some(560)),
                    (3, "English → Japanese · Translated captions", None),
                ][..],
                AsrModel::NemoParakeetTdt0_6BV2Int8,
                AsrModel::NemotronSpeechStreamingEn0_6BInt8,
                TranslationLanguage::En,
                AsrMode::Fast,
            ),
        ];
        assert_eq!(
            presets.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
            cases
                .iter()
                .flat_map(|(names, ..)| names.iter().map(|(_, name, _)| *name))
                .collect::<Vec<_>>()
        );
        for (names, model, streaming_model, source_lang, accurate_mode) in cases {
            for &(index, name, expected_latency) in names {
                let preset = presets.iter().find(|p| p.name == name).unwrap();
                let config = &preset.config;
                assert!(preset.built_in);
                config.validate().unwrap();
                assert_eq!(
                    config.clone().normalized(),
                    *config,
                    "{name}: stable after loading"
                );
                assert_eq!(config.asr.language, model.language());
                assert_eq!(config.asr.model, model);
                assert!(model.supports_precision(config.asr.precision));
                assert!(!config.asr.multilingual_enabled);
                assert!(
                    config.speech.mappings.is_empty(),
                    "{name}: captions must not speak"
                );
                assert!(
                    !config.streaming_recognition.enabled,
                    "{name}: no network server needed"
                );
                let mut models = vec![model];
                models.extend(expected_latency.map(|_| streaming_model));
                assert_eq!(config.required_asr_models(), models);
                assert_eq!(
                    config
                        .asr
                        .interim_model
                        .map(|interim| (interim.model, interim.latency_ms().unwrap())),
                    expected_latency.map(|ms| (streaming_model, ms)),
                    "{name}: interim model and latency",
                );
                assert_eq!(config.turn.detector, TurnDetector::Morph);
                assert_eq!(config.turn.rerecognize_full_on_complete, index != 0);
                assert_eq!(config.turn.interim_result_enabled, index != 0);
                assert_eq!(config.noise_cancellation.enabled, index != 0);
                assert_eq!(
                    config.asr.mode,
                    if index == 1 || index == 3 {
                        accurate_mode
                    } else {
                        AsrMode::Fast
                    }
                );
                assert_eq!(config.translation.enabled, index == 3);
                let expected_mappings = if index == 3 {
                    vec![crate::config::TranslationMapping {
                        id: format!(
                            "translate-{}-{}",
                            source_lang.as_code(),
                            source_lang.other().as_code()
                        ),
                        input_source: crate::config::MappingInput::All,
                        backend: TranslationBackend::Local,
                        local_model: crate::config::LocalTranslationModel::CatTranslate0_8BQ4KQuant,
                        source_lang,
                        target_lang: source_lang.other(),
                    }]
                } else {
                    vec![]
                };
                assert_eq!(config.translation.mappings, expected_mappings);
            }
        }
    }

    use super::{load_config_presets, save_config_preset};
    use crate::config::{
        AsrModel, InputSourceKind, NoiseCancellationTarget, ParapperConfig,
        StreamingRecognitionOutputMode,
    };

    #[test]
    fn built_in_presets_use_responsive_segment_start_default() {
        let presets = load_config_presets(std::path::Path::new("missing-presets.json"))
            .expect("built-in presets should load");

        for preset in presets.iter().filter(|preset| preset.built_in) {
            assert_eq!(
                preset.config.segmentation.segment_start_speech_ms, 96,
                "preset={}",
                preset.name
            );
        }
    }

    #[test]
    fn built_in_presets_route_enabled_noise_cancellation_to_vad_only() {
        let presets = load_config_presets(std::path::Path::new("missing-presets.json"))
            .expect("built-in presets should load");

        for preset in presets
            .iter()
            .filter(|preset| preset.built_in && preset.config.noise_cancellation.enabled)
        {
            assert_eq!(
                preset.config.noise_cancellation.target,
                NoiseCancellationTarget::VadOnly,
                "preset={}",
                preset.name
            );
        }
    }

    #[test]
    fn user_preset_round_trip_keeps_streaming_input_and_connection_fields() {
        let path = std::env::temp_dir().join(format!(
            "parapper-streaming-preset-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut expected = ParapperConfig::default();
        expected.input.source_kind = InputSourceKind::WebSocket;
        expected.streaming_recognition.enabled = true;
        expected.streaming_recognition.bind_address = "0.0.0.0".to_string();
        expected.streaming_recognition.port = 19082;
        expected.streaming_recognition.api_key = Some("secret".to_string());
        expected.streaming_recognition.output_mode =
            StreamingRecognitionOutputMode::WebSocketAndDesktop;

        save_config_preset(&path, "network".to_string(), expected.clone()).unwrap();
        let actual = load_config_presets(&path)
            .unwrap()
            .into_iter()
            .find(|preset| preset.name == "network")
            .expect("saved network preset should be present")
            .config;
        assert_eq!(actual, expected);
        let _ = std::fs::remove_file(path);
    }
}
