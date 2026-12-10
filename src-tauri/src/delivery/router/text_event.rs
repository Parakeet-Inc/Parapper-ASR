use crate::{
    config::{AsrLanguage, DeliveryRouteSnapshot, HttpArtifactKind},
    delivery::RecognizedTextOutput,
    recognition::events::RecognizedTextUpdateMode,
};

/// Immutable downstream envelope. A recognition source resolves `route` once
/// at startup; later events cannot be redirected by a live config lookup.
#[derive(Debug, Clone)]
pub(crate) struct TextEvent {
    pub(crate) source: crate::recognition::events::RecognitionSourceMeta,
    pub(crate) source_asr_model_id: String,
    pub(crate) source_language: AsrLanguage,
    pub(crate) route: DeliveryRouteSnapshot,
    pub(crate) artifact: TextArtifact,
}

#[derive(Debug, Clone)]
pub(crate) enum TextArtifact {
    Recognition {
        id: String,
        text: String,
        detected_language: Option<String>,
        is_final: bool,
        update_mode: RecognizedTextUpdateMode,
        elapsed_millis: u128,
    },
    Translation {
        id: String,
        source_recognition_id: String,
        text: String,
        target_language: String,
        is_final: bool,
        update_mode: RecognizedTextUpdateMode,
        elapsed_millis: u128,
        status: crate::recognition::events::TranslationTextStatus,
        error: Option<String>,
    },
}

pub(crate) fn source_asr_model_id(output: &RecognizedTextOutput) -> String {
    output.legacy_nemotron_id().unwrap_or_else(|| {
        serde_json::to_value(output.source_asr_model)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| format!("{:?}", output.source_asr_model))
    })
}

impl TextEvent {
    #[must_use]
    pub(crate) fn recognition(output: &RecognizedTextOutput, route: DeliveryRouteSnapshot) -> Self {
        Self {
            source: output.meta.source().clone(),
            source_asr_model_id: source_asr_model_id(output),
            source_language: output.source_language,
            route,
            artifact: TextArtifact::Recognition {
                id: output.meta.id.clone(),
                text: output.text.clone(),
                detected_language: output.detected_language.clone(),
                is_final: output.meta.is_final(),
                update_mode: output.meta.update_mode(),
                elapsed_millis: output.elapsed_millis,
            },
        }
    }

    #[must_use]
    pub(crate) fn artifact_kind(&self) -> HttpArtifactKind {
        match &self.artifact {
            TextArtifact::Recognition { .. } => HttpArtifactKind::Recognition,
            TextArtifact::Translation { .. } => HttpArtifactKind::Translation,
        }
    }

    #[must_use]
    pub(crate) fn is_final(&self) -> bool {
        match &self.artifact {
            TextArtifact::Recognition { is_final, .. }
            | TextArtifact::Translation { is_final, .. } => *is_final,
        }
    }

    pub(super) fn closes_without_text(&self) -> bool {
        matches!(&self.artifact, TextArtifact::Recognition { text, is_final: true, .. } if text.trim().is_empty())
    }

    #[must_use]
    pub(crate) fn source_session_key(&self) -> parapper_stt_engine::SourceSessionKey {
        self.source.source_session_key()
    }
}
