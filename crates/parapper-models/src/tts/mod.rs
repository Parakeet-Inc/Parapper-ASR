//! Local text-to-speech models.

#[cfg(feature = "tts-supertonic-ort")]
mod engine;
#[cfg(feature = "tts-supertonic-ort")]
mod supertonic_onnx;

#[cfg(feature = "tts-supertonic-ort")]
pub use engine::{LocalTtsEngine, SynthesizedTtsAudio};
#[cfg(feature = "tts-supertonic-ort")]
pub use supertonic_onnx::SupertonicOnnxTtsEngine;

use serde::{Deserialize, Serialize};

pub struct SupertonicFiles {
    pub duration_predictor: &'static str,
    pub text_encoder: &'static str,
    pub vector_estimator: &'static str,
    pub vocoder: &'static str,
    pub config: &'static str,
    pub unicode_indexer: &'static str,
}

pub const SUPERTONIC_FILES: SupertonicFiles = SupertonicFiles {
    duration_predictor: "onnx/duration_predictor.onnx",
    text_encoder: "onnx/text_encoder.onnx",
    vector_estimator: "onnx/vector_estimator.onnx",
    vocoder: "onnx/vocoder.onnx",
    config: "onnx/tts.json",
    unicode_indexer: "onnx/unicode_indexer.json",
};

pub const SUPERTONIC_STYLE_FILES: &[&str] = &[
    "voice_styles/F1.json",
    "voice_styles/F2.json",
    "voice_styles/F3.json",
    "voice_styles/F4.json",
    "voice_styles/F5.json",
    "voice_styles/M1.json",
    "voice_styles/M2.json",
    "voice_styles/M3.json",
    "voice_styles/M4.json",
    "voice_styles/M5.json",
];

#[must_use]
pub fn supertonic_style_file(speaker_id: Option<i32>) -> &'static str {
    let index = usize::try_from(speaker_id.unwrap_or(0)).unwrap_or(0);
    SUPERTONIC_STYLE_FILES[index.min(SUPERTONIC_STYLE_FILES.len() - 1)]
}

pub fn supertonic_required_files() -> impl Iterator<Item = &'static str> {
    [
        SUPERTONIC_FILES.duration_predictor,
        SUPERTONIC_FILES.text_encoder,
        SUPERTONIC_FILES.vector_estimator,
        SUPERTONIC_FILES.vocoder,
        SUPERTONIC_FILES.config,
        SUPERTONIC_FILES.unicode_indexer,
    ]
    .into_iter()
    .chain(SUPERTONIC_STYLE_FILES.iter().copied())
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
pub enum LocalTtsVoice {
    #[serde(rename = "supertonic_2_onnx")]
    #[default]
    Supertonic2Onnx,
    #[serde(rename = "supertonic_3_onnx")]
    Supertonic3Onnx,
    #[serde(rename = "supertonic_3_onnx_quantized")]
    Supertonic3OnnxQuantized,
}

impl LocalTtsVoice {
    #[must_use]
    pub const fn dir_name(self) -> &'static str {
        match self {
            Self::Supertonic2Onnx => "supertonic-2-onnx",
            Self::Supertonic3Onnx => "supertonic-3-onnx",
            Self::Supertonic3OnnxQuantized => "supertonic-3-onnx-quantized",
        }
    }

    #[must_use]
    pub const fn onnx_file_name(self) -> &'static str {
        SUPERTONIC_FILES.duration_predictor
    }

    #[must_use]
    pub const fn supported_language_codes(self) -> Option<&'static [&'static str]> {
        match self {
            Self::Supertonic2Onnx => Some(SUPERTONIC2_LANGUAGE_CODES),
            Self::Supertonic3Onnx | Self::Supertonic3OnnxQuantized => {
                Some(SUPERTONIC3_LANGUAGE_CODES)
            }
        }
    }
}

pub const ALL_LOCAL_TTS_VOICES: &[LocalTtsVoice] = &[
    LocalTtsVoice::Supertonic2Onnx,
    LocalTtsVoice::Supertonic3Onnx,
    LocalTtsVoice::Supertonic3OnnxQuantized,
];

pub const SUPERTONIC2_LANGUAGE_CODES: &[&str] = &["en", "ko", "es", "pt", "fr"];
pub const SUPERTONIC3_LANGUAGE_CODES: &[&str] = &[
    "en", "ko", "ja", "bg", "cs", "da", "el", "es", "et", "fi", "hu", "it", "nl", "pl", "pt", "ro",
    "ar", "de", "fr", "hi", "id", "ru", "vi",
];

#[cfg(test)]
mod contract_tests {
    use super::*;

    #[test]
    fn local_tts_voice_distribution_metadata_is_complete_and_stable() {
        let actual = ALL_LOCAL_TTS_VOICES
            .iter()
            .map(|voice| {
                (
                    serde_json::to_string(voice).expect("voice should serialize"),
                    voice.dir_name(),
                    voice.onnx_file_name(),
                )
            })
            .collect::<Vec<_>>();

        assert_eq!(
            actual,
            vec![
                (
                    "\"supertonic_2_onnx\"".to_string(),
                    "supertonic-2-onnx",
                    "onnx/duration_predictor.onnx",
                ),
                (
                    "\"supertonic_3_onnx\"".to_string(),
                    "supertonic-3-onnx",
                    "onnx/duration_predictor.onnx",
                ),
                (
                    "\"supertonic_3_onnx_quantized\"".to_string(),
                    "supertonic-3-onnx-quantized",
                    "onnx/duration_predictor.onnx",
                ),
            ]
        );
        assert_eq!(LocalTtsVoice::default(), LocalTtsVoice::Supertonic2Onnx);
    }

    #[test]
    fn supertonic_language_contract_is_versioned_by_voice() {
        assert!(!SUPERTONIC2_LANGUAGE_CODES.contains(&"ja"));
        assert!(SUPERTONIC3_LANGUAGE_CODES.contains(&"ja"));
        assert_eq!(
            LocalTtsVoice::Supertonic3Onnx.supported_language_codes(),
            LocalTtsVoice::Supertonic3OnnxQuantized.supported_language_codes()
        );
    }
}
