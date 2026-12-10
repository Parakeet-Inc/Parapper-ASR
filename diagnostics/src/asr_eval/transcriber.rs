use anyhow::Result;
use parapper_models::asr::{
    AsrTranscript,
    backend::parakeet_ja::{
        HybridParakeetJaOrtEngine, ParakeetJaDecodingStrategy, ParakeetJaEncodedAudio,
    },
    backend::reazon_ort::{ReazonDecodingStrategy, ReazonEncodedAudio, ReazonSpeechOrtAsrEngine},
};
use parapper_stt_engine::{
    OfflineTranscriptionError, OfflineTranscriptionRequest, OfflineTranscriptionResult,
    OfflineTranscriptionService, StreamingFileTranscriptionService,
};

pub trait EvalTranscriber {
    /// Transcribes one already-preflighted canonical PCM request.
    ///
    /// # Errors
    ///
    /// Returns a typed model availability, input, streaming lifecycle, or
    /// inference error that becomes a terminal `failed` JSONL record.
    fn transcribe(
        &mut self,
        request: OfflineTranscriptionRequest,
    ) -> Result<OfflineTranscriptionResult, OfflineTranscriptionError>;
}

/// `ReazonSpeech` inference split at the encoder/decoder boundary for
/// accuracy-only search sweeps.
pub trait CachedReazonTranscriber {
    type Encoded;

    /// Runs the shared frontend and encoder work once for one utterance.
    ///
    /// # Errors
    ///
    /// Returns an error when feature extraction or encoder inference fails.
    fn encode(&mut self, samples: &[f32]) -> Result<Self::Encoded>;

    /// Decodes one cached encoder output with a requested search strategy.
    ///
    /// # Errors
    ///
    /// Returns an error when decoder or joiner inference fails.
    fn decode_encoded(
        &mut self,
        encoded: &Self::Encoded,
        strategy: ReazonDecodingStrategy,
    ) -> Result<AsrTranscript>;
}

/// Japanese hybrid Parakeet inference split at its one shared encoder and two heads.
pub trait CachedParakeetJaTranscriber {
    type Encoded;

    /// Runs the frontend and shared encoder once for one utterance.
    ///
    /// # Errors
    ///
    /// Returns an error when feature extraction or encoder inference fails.
    fn encode_parakeet_ja(&mut self, samples: &[f32]) -> Result<Self::Encoded>;

    /// Decodes one shared encoder output with the selected CTC or TDT head.
    ///
    /// # Errors
    ///
    /// Returns an error when the selected decoder head fails.
    fn decode_parakeet_ja(
        &mut self,
        encoded: &Self::Encoded,
        strategy: ParakeetJaDecodingStrategy,
    ) -> Result<AsrTranscript>;
}

impl CachedReazonTranscriber for ReazonSpeechOrtAsrEngine {
    type Encoded = ReazonEncodedAudio;

    fn encode(&mut self, samples: &[f32]) -> Result<Self::Encoded> {
        ReazonSpeechOrtAsrEngine::encode(self, samples)
    }

    fn decode_encoded(
        &mut self,
        encoded: &Self::Encoded,
        strategy: ReazonDecodingStrategy,
    ) -> Result<AsrTranscript> {
        ReazonSpeechOrtAsrEngine::decode_encoded(self, encoded, strategy)
    }
}

impl CachedParakeetJaTranscriber for HybridParakeetJaOrtEngine {
    type Encoded = ParakeetJaEncodedAudio;

    fn encode_parakeet_ja(&mut self, samples: &[f32]) -> Result<Self::Encoded> {
        HybridParakeetJaOrtEngine::encode(self, samples)
    }

    fn decode_parakeet_ja(
        &mut self,
        encoded: &Self::Encoded,
        strategy: ParakeetJaDecodingStrategy,
    ) -> Result<AsrTranscript> {
        HybridParakeetJaOrtEngine::decode_encoded(self, encoded, strategy)
    }
}

impl EvalTranscriber for OfflineTranscriptionService {
    fn transcribe(
        &mut self,
        request: OfflineTranscriptionRequest,
    ) -> Result<OfflineTranscriptionResult, OfflineTranscriptionError> {
        Self::transcribe(self, request)
    }
}

impl EvalTranscriber
    for (
        StreamingFileTranscriptionService,
        parapper_models::asr::AsrModelConfig,
    )
{
    fn transcribe(
        &mut self,
        request: OfflineTranscriptionRequest,
    ) -> Result<OfflineTranscriptionResult, OfflineTranscriptionError> {
        self.0.transcribe_with_model_config(request, self.1)
    }
}
