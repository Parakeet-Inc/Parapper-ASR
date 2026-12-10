use std::collections::HashMap;

use anyhow::{Result, anyhow};
use parapper_models::asr::{
    AsrEngine, AsrLanguage, AsrModel, AsrModelConfig, AsrStreamConfig, AsrStreamLanguage,
    AsrTranscript, StreamingSessionId,
};

use crate::{
    SegmentCloseReason, SttAsrConfig,
    transcription::{
        preprocess::{
            asr_stream_config_for_source_audio,
            maybe_shift_transcript_timestamps_for_leading_padding, normalize_asr_input_audio,
            prepare_asr_input_audio, prepare_nemotron_input_audio,
            prepare_nemotron_streaming_bootstrap_for_range,
        },
        task::{AsrRequest, AsrStreamingSessionKey, AsrTaskKind},
    },
};

/// Constructed ASR models available to one STT execution runtime.
///
/// A host resolves paths and constructs concrete model implementations before
/// handing them to this registry. ORT Sessions and model-specific cache tensors
/// remain encapsulated inside each [`AsrEngine`].
#[derive(Default)]
pub struct AsrModelRegistry {
    engines: HashMap<AsrModelConfig, Box<dyn AsrEngine>>,
}

impl AsrModelRegistry {
    /// Registers one preconstructed engine for the specified model and parameters.
    ///
    /// # Errors
    ///
    /// Returns an error when the same model configuration was already registered. Silently
    /// replacing a live model could discard its model-specific stream state.
    pub fn insert(
        &mut self,
        model_config: AsrModelConfig,
        engine: Box<dyn AsrEngine>,
    ) -> Result<()> {
        if self.engines.contains_key(&model_config) {
            return Err(anyhow!(
                "{model_config:?} ASR engine was already registered"
            ));
        }
        self.engines.insert(model_config, engine);
        Ok(())
    }

    #[must_use]
    pub fn contains(&self, model_config: AsrModelConfig) -> bool {
        self.engines.contains_key(&model_config)
    }

    pub(crate) fn engine_mut(
        &mut self,
        model_config: AsrModelConfig,
    ) -> Result<&mut (dyn AsrEngine + '_)> {
        match self.engines.get_mut(&model_config) {
            Some(engine) => Ok(engine.as_mut()),
            None => Err(anyhow!("{model_config:?} ASR engine was not preloaded")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AsrStreamingState {
    backend_session: StreamingSessionId,
}

const NEMOTRON_PUSH_SAMPLES: usize = 1_280; // 80ms at 16kHz, independent of model latency.

struct RequestStreamBuffer {
    audio: Vec<f32>,
    transcript: AsrTranscript,
    leading_padding_samples: usize,
    active_request: Option<crate::transcription::task::AsrRequestId>,
}

impl Default for RequestStreamBuffer {
    fn default() -> Self {
        Self {
            audio: Vec::new(),
            transcript: AsrTranscript::from_text(""),
            leading_padding_samples: 0,
            active_request: None,
        }
    }
}

/// Host-neutral ASR request executor.
///
/// This owns STT-level model selection, streaming lifecycle, and input padding.
/// Worker threads, clocks, path resolution, and application events stay in the
/// host. Model-specific inference state stays inside `parapper-models` engines.
pub struct AsrExecutionRuntime {
    models: AsrModelRegistry,
    streams: HashMap<AsrStreamingSessionKey, AsrStreamingState>,
    next_model_session_id: u64,
    request_buffers: HashMap<AsrStreamingSessionKey, RequestStreamBuffer>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsrStreamingLifecycleError {
    AlreadyStarted(AsrStreamingSessionKey),
    NotStarted(AsrStreamingSessionKey),
    Backend {
        operation: &'static str,
        message: String,
    },
}

impl std::fmt::Display for AsrStreamingLifecycleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyStarted(key) => write!(formatter, "stream already started: {key:?}"),
            Self::NotStarted(key) => write!(formatter, "stream not started: {key:?}"),
            Self::Backend { operation, message } => {
                write!(formatter, "stream {operation} failed: {message}")
            }
        }
    }
}

impl std::error::Error for AsrStreamingLifecycleError {}

impl AsrExecutionRuntime {
    #[must_use]
    pub fn new(models: AsrModelRegistry) -> Self {
        Self {
            models,
            streams: HashMap::new(),
            next_model_session_id: 1,
            request_buffers: HashMap::new(),
        }
    }

    /// Executes one request without owning a clock or application error sink.
    ///
    /// # Errors
    ///
    /// Returns an error when the requested model was not registered or the
    /// model rejects recognition or an explicit streaming lifecycle operation.
    pub fn execute(
        &mut self,
        config: &SttAsrConfig,
        request: &AsrRequest,
    ) -> Result<AsrTranscript> {
        if is_nemotron_streaming_interim_request(request) {
            self.execute_streaming(config, request)
        } else {
            self.reset_streaming_sessions_for_source(&request.target.source_session);
            if request.route.model().is_nemotron() {
                return Err(anyhow!(
                    "Nemotron streaming models are interim-only and cannot execute completion/offline requests"
                ));
            }
            self.execute_offline(config, request)
        }
    }

    /// Executes at most one streaming model push before returning to the host.
    /// `None` means the same request must be resumed; no result is ready yet.
    ///
    /// # Errors
    /// Returns model or streaming lifecycle failures.
    pub fn execute_step(
        &mut self,
        config: &SttAsrConfig,
        request: &AsrRequest,
    ) -> Result<Option<AsrTranscript>> {
        if is_nemotron_streaming_interim_request(request) {
            self.execute_streaming_step(config, request)
        } else {
            self.execute(config, request).map(Some)
        }
    }

    pub fn reset_streaming_sessions(&mut self) {
        self.request_buffers.clear();
        for (key, state) in std::mem::take(&mut self.streams) {
            if let Ok(engine) = self.models.engine_mut(key.model_config) {
                engine.cancel_stream(state.backend_session);
            }
        }
    }

    /// Cancel only one `SourceSession`'s decoder state.
    pub fn reset_streaming_sessions_for_source(
        &mut self,
        source_session: &crate::SourceSessionKey,
    ) {
        self.request_buffers
            .retain(|key, _| &key.source_session != source_session);
        let keys: Vec<_> = self
            .streams
            .keys()
            .filter(|key| &key.source_session == source_session)
            .cloned()
            .collect();
        for key in keys {
            let Some(state) = self.streams.remove(&key) else {
                continue;
            };
            if let Ok(engine) = self.models.engine_mut(key.model_config) {
                engine.cancel_stream(state.backend_session);
            }
        }
    }

    ///
    /// # Errors
    ///
    /// Returns a structured lifecycle error for duplicate starts or backend
    /// initialization failures.
    pub fn start_stream(
        &mut self,
        key: AsrStreamingSessionKey,
        config: AsrStreamConfig,
    ) -> Result<(), AsrStreamingLifecycleError> {
        if self.streams.contains_key(&key) {
            return Err(AsrStreamingLifecycleError::AlreadyStarted(key));
        }
        let backend_session = self.allocate_backend_session(&key);
        self.models
            .engine_mut(key.model_config)
            .map_err(|error| AsrStreamingLifecycleError::Backend {
                operation: "start",
                message: error.to_string(),
            })?
            .start_stream(backend_session, config)
            .map_err(|error| AsrStreamingLifecycleError::Backend {
                operation: "start",
                message: error.to_string(),
            })?;
        self.streams
            .insert(key, AsrStreamingState { backend_session });
        Ok(())
    }

    ///
    /// # Errors
    ///
    /// Returns a structured lifecycle error when the key is not active or the
    /// backend rejects the audio.
    pub fn push_stream(
        &mut self,
        key: &AsrStreamingSessionKey,
        samples: &[f32],
    ) -> Result<AsrTranscript, AsrStreamingLifecycleError> {
        let state = self
            .streams
            .get(key)
            .copied()
            .ok_or_else(|| AsrStreamingLifecycleError::NotStarted(key.clone()))?;
        self.models
            .engine_mut(key.model_config)
            .map_err(|error| AsrStreamingLifecycleError::Backend {
                operation: "push",
                message: error.to_string(),
            })?
            .push_stream(state.backend_session, samples)
            .map_err(|error| AsrStreamingLifecycleError::Backend {
                operation: "push",
                message: error.to_string(),
            })
    }

    ///
    /// # Errors
    ///
    /// Returns a structured lifecycle error when the key is not active or the
    /// backend cannot finish it.
    pub fn finish_stream(
        &mut self,
        key: &AsrStreamingSessionKey,
    ) -> Result<AsrTranscript, AsrStreamingLifecycleError> {
        let buffer = self.request_buffers.remove(key);
        if let Some(buffer) = &buffer
            && !buffer.audio.is_empty()
        {
            // Explicit finish flushes the real tail without adding silence. Live
            // interim completion uses cancel instead; full audio goes to final ASR.
            self.push_stream(key, &buffer.audio)?;
        }
        let state = self
            .streams
            .remove(key)
            .ok_or_else(|| AsrStreamingLifecycleError::NotStarted(key.clone()))?;
        let mut transcript = self
            .models
            .engine_mut(key.model_config)
            .map_err(|error| AsrStreamingLifecycleError::Backend {
                operation: "finish",
                message: error.to_string(),
            })?
            .finish_stream(state.backend_session)
            .map_err(|error| AsrStreamingLifecycleError::Backend {
                operation: "finish",
                message: error.to_string(),
            })?;
        if let Some(buffer) = buffer {
            maybe_shift_transcript_timestamps_for_leading_padding(
                &mut transcript,
                buffer.leading_padding_samples,
            );
        }
        Ok(transcript)
    }

    ///
    /// # Errors
    ///
    /// Returns a structured lifecycle error when the key is not active or the
    /// backend is unavailable.
    pub fn cancel_stream(
        &mut self,
        key: &AsrStreamingSessionKey,
    ) -> Result<(), AsrStreamingLifecycleError> {
        self.request_buffers.remove(key);
        let Some(state) = self.streams.remove(key) else {
            return Err(AsrStreamingLifecycleError::NotStarted(key.clone()));
        };
        self.models
            .engine_mut(key.model_config)
            .map_err(|error| AsrStreamingLifecycleError::Backend {
                operation: "cancel",
                message: error.to_string(),
            })?
            .cancel_stream(state.backend_session);
        Ok(())
    }

    fn allocate_backend_session(&mut self, key: &AsrStreamingSessionKey) -> StreamingSessionId {
        if key.source_session.source_id.as_str() == crate::SourceId::LEGACY_SINGLE_SOURCE {
            return legacy_model_session_id(key);
        }
        let session_id = StreamingSessionId::new(self.next_model_session_id, None);
        self.next_model_session_id = self.next_model_session_id.saturating_add(1);
        session_id
    }

    fn execute_streaming(
        &mut self,
        config: &SttAsrConfig,
        request: &AsrRequest,
    ) -> Result<AsrTranscript> {
        loop {
            if let Some(transcript) = self.execute_streaming_step(config, request)? {
                return Ok(transcript);
            }
        }
    }

    fn execute_streaming_step(
        &mut self,
        config: &SttAsrConfig,
        request: &AsrRequest,
    ) -> Result<Option<AsrTranscript>> {
        let key = request.streaming_session_key();
        let mut buffer = self.request_buffers.remove(&key).unwrap_or_default();
        if buffer.active_request.is_none() {
            buffer.audio.extend_from_slice(&request.audio);
            buffer.active_request = Some(request.request_id);
        } else if buffer.active_request != Some(request.request_id) {
            self.request_buffers.insert(key, buffer);
            return Err(anyhow!(
                "streaming request must finish before another request on the same stream"
            ));
        }
        let result = self.feed_buffered_nemotron(config, request, &key, &mut buffer);
        if let Err(error) = result {
            let _ = self.cancel_stream(&key);
            return Err(error);
        }
        let finished = result?;
        let transcript = if finished {
            buffer.active_request = None;
            let mut transcript = buffer.transcript.clone();
            maybe_shift_transcript_timestamps_for_leading_padding(
                &mut transcript,
                buffer.leading_padding_samples,
            );
            Some(transcript)
        } else {
            None
        };
        self.request_buffers.insert(key, buffer);
        Ok(transcript)
    }

    fn feed_buffered_nemotron(
        &mut self,
        config: &SttAsrConfig,
        request: &AsrRequest,
        key: &AsrStreamingSessionKey,
        buffer: &mut RequestStreamBuffer,
    ) -> Result<bool> {
        if !self.streams.contains_key(key) {
            let source = if request.source_audio.is_empty() {
                &request.audio
            } else {
                &request.source_audio
            };
            let vads = if request.source_vad_results.is_empty() {
                &request.vad_results
            } else {
                &request.source_vad_results
            };
            let speech = asr_stream_config_for_source_audio(source, vads)
                .speech_range_samples
                .unwrap_or(parapper_models::asr::AsrSpeechRangeSamples {
                    start: 0,
                    end: source.len(),
                });
            // Include the actual VAD pre-roll in the one-time legacy bootstrap.
            // Cutting it to the first 80ms would clamp a later speech onset and
            // turn existing leading silence into newly inserted padding.
            let first_len = (speech.start + NEMOTRON_PUSH_SAMPLES).div_ceil(NEMOTRON_PUSH_SAMPLES)
                * NEMOTRON_PUSH_SAMPLES;
            if buffer.audio.len() < first_len {
                return Ok(true);
            }
            let prepared =
                prepare_nemotron_streaming_bootstrap_for_range(&buffer.audio[..first_len], speech);
            buffer.leading_padding_samples = prepared.leading_padding_samples;
            self.start_stream(
                key.clone(),
                AsrStreamConfig {
                    speech_range_samples: None,
                    language_hint: nemotron_language_hint(config, request.route.model()),
                },
            )?;
            // Prepare the legacy bootstrap once, then yield between every
            // model push, including initial silence/fade audio.
            let prepared_audio = prepared.audio.into_owned();
            buffer.audio.splice(..first_len, prepared_audio);
        }
        let complete_samples = buffer.audio.len().min(NEMOTRON_PUSH_SAMPLES);
        if complete_samples == NEMOTRON_PUSH_SAMPLES {
            buffer.transcript = self.push_stream(key, &buffer.audio[..complete_samples])?;
            buffer.audio.drain(..complete_samples);
        }
        Ok(buffer.audio.len() < NEMOTRON_PUSH_SAMPLES)
    }

    fn execute_offline(
        &mut self,
        config: &SttAsrConfig,
        request: &AsrRequest,
    ) -> Result<AsrTranscript> {
        let prepared = if request.route.model().is_nemotron() {
            prepare_nemotron_input_audio(&request.audio, &request.vad_results)
        } else {
            prepare_asr_input_audio(&request.audio, &request.vad_results)
        };
        let audio =
            normalize_asr_input_audio(config.normalize_input_audio, prepared.audio.as_ref());
        let mut transcript = self
            .models
            .engine_mut(request.route.model_config())?
            .recognize(audio.as_ref())?;
        maybe_shift_transcript_timestamps_for_leading_padding(
            &mut transcript,
            prepared.leading_padding_samples,
        );
        Ok(transcript)
    }
}

fn nemotron_language_hint(config: &SttAsrConfig, streaming_model: AsrModel) -> Option<AsrLanguage> {
    (streaming_model.stream_language() == AsrStreamLanguage::Nemotron35Auto
        && !config.multilingual_enabled
        && config.model.language() == AsrLanguage::Japanese)
        .then_some(AsrLanguage::Japanese)
}

impl Drop for AsrExecutionRuntime {
    fn drop(&mut self) {
        self.reset_streaming_sessions();
    }
}

/// Identifies Nemotron requests that append audio to an open interim stream.
#[must_use]
pub fn is_nemotron_streaming_interim_request(request: &AsrRequest) -> bool {
    request.route.model().is_nemotron()
        && request.kind == AsrTaskKind::InterimDisplay
        && request.close_reason == Some(SegmentCloseReason::InterimChunkReached)
}

fn legacy_model_session_id(session: &AsrStreamingSessionKey) -> StreamingSessionId {
    // This backend key identifies an audio stream. It never participates in Turn
    // allocation or confirmation, including when no Turn has been allocated yet.
    StreamingSessionId::new(
        session.segment_id.map_or(0, |segment| segment.0),
        session.segment_id.map(|segment| segment.0),
    )
}

#[cfg(test)]
#[path = "asr_regression_tests.rs"]
mod tests;
