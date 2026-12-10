use super::super::{ASR_SAMPLE_RATE, AudioChunkEvent, InputLevelEvent};
use crate::{
    audio::{
        resampler::{MonoFastFixedInResampler, validated_vad_interval_ms},
        stream::{InputChunk, peak_level},
    },
    config::{
        MIN_INPUT_VOLUME_DB, NoiseCancellationTarget, ParapperConfig, normalize_input_volume_db,
    },
    error_event::{ErrorSeverity, ParapperErrorType, emit_parapper_error},
    model::noise_cancellation_model_dir,
};
use anyhow::{Result, anyhow};
use parapper_models::nc::{NoiseCancellationEngine, UlUnasNoiseCancellationEngine};
use parapper_stt_engine::SourceId;
use std::collections::VecDeque;
use tauri::{AppHandle, Emitter};

const INPUT_LEVEL_EMIT_CHUNKS: u32 = 3;

pub(crate) struct AudioInputProcessor {
    handle: AppHandle,
    resampler: MonoFastFixedInResampler,
    resampled_chunks: Vec<Vec<f32>>,
    noise_cancellation: Option<NoiseCancellationStage>,
    input_level_emitter: InputLevelEmitter,
    source_sample_rate: u32,
    source_id: Option<String>,
}

pub(crate) struct ProcessedAudioChunk {
    vad_samples: Vec<f32>,
    asr_samples: Option<Vec<f32>>,
}

impl ProcessedAudioChunk {
    pub(crate) fn shared(samples: Vec<f32>) -> Self {
        Self {
            vad_samples: samples,
            asr_samples: None,
        }
    }

    pub(crate) fn split(vad_samples: Vec<f32>, asr_samples: Vec<f32>) -> Self {
        debug_assert_eq!(vad_samples.len(), asr_samples.len());
        Self {
            vad_samples,
            asr_samples: Some(asr_samples),
        }
    }

    pub(crate) fn vad_samples(&self) -> &[f32] {
        &self.vad_samples
    }

    pub(crate) fn into_asr_samples(self) -> Vec<f32> {
        self.asr_samples.unwrap_or(self.vad_samples)
    }
}

pub(super) struct NoiseCancellationStage {
    engine: Box<dyn NoiseCancellationEngine>,
    target: NoiseCancellationTarget,
    delayed_raw_samples: VecDeque<f32>,
}

impl NoiseCancellationStage {
    pub(super) fn new(
        engine: Box<dyn NoiseCancellationEngine>,
        target: NoiseCancellationTarget,
    ) -> Self {
        let output_delay_samples = engine.output_delay_samples();
        Self {
            engine,
            target,
            delayed_raw_samples: VecDeque::from(vec![0.0; output_delay_samples]),
        }
    }

    pub(super) fn process(&mut self, raw_samples: &[f32]) -> Result<ProcessedAudioChunk> {
        if self.target == NoiseCancellationTarget::VadOnly {
            self.delayed_raw_samples.extend(raw_samples.iter().copied());
        }
        let enhanced_samples = self.engine.process(raw_samples)?;
        if self.target == NoiseCancellationTarget::VadAndAsr {
            return Ok(ProcessedAudioChunk::shared(enhanced_samples));
        }
        if enhanced_samples.len() > self.delayed_raw_samples.len() {
            return Err(anyhow!(
                "noise cancellation produced {} samples with only {} aligned raw samples available",
                enhanced_samples.len(),
                self.delayed_raw_samples.len()
            ));
        }
        let aligned_raw_samples = self
            .delayed_raw_samples
            .drain(..enhanced_samples.len())
            .collect();
        Ok(ProcessedAudioChunk::split(
            enhanced_samples,
            aligned_raw_samples,
        ))
    }
}

impl AudioInputProcessor {
    #[cfg(test)]
    pub(crate) fn initialize(
        handle: AppHandle,
        config: &ParapperConfig,
        source_sample_rate: u32,
    ) -> Result<Self> {
        Self::initialize_for_source(handle, config, source_sample_rate, None)
    }

    pub(crate) fn initialize_for_source(
        handle: AppHandle,
        config: &ParapperConfig,
        source_sample_rate: u32,
        source_id: Option<SourceId>,
    ) -> Result<Self> {
        let vad_interval_ms = validated_vad_interval_ms(config.segmentation.vad_interval_ms);
        let resampler = match MonoFastFixedInResampler::new(
            source_sample_rate,
            ASR_SAMPLE_RATE,
            vad_interval_ms,
        ) {
            Ok(resampler) => resampler,
            Err(err) => {
                emit_parapper_error(
                    &handle,
                    ParapperErrorType::Resampler,
                    ErrorSeverity::Fatal,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        };
        let noise_cancellation = match create_noise_cancellation_engine(&handle, config) {
            Ok(noise_cancellation) => noise_cancellation,
            Err(err) => {
                emit_parapper_error(
                    &handle,
                    ParapperErrorType::AudioInput,
                    ErrorSeverity::Fatal,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        };
        let noise_cancellation = noise_cancellation
            .map(|engine| NoiseCancellationStage::new(engine, config.noise_cancellation.target));
        Ok(Self {
            handle,
            resampler,
            resampled_chunks: Vec::with_capacity(1),
            noise_cancellation,
            input_level_emitter: InputLevelEmitter::default(),
            source_sample_rate,
            source_id: source_id.map(|source_id| source_id.to_string()),
        })
    }

    pub(crate) fn process(
        &mut self,
        chunk: &InputChunk,
        config: &ParapperConfig,
        mut on_processed_chunk: impl FnMut(ProcessedAudioChunk),
    ) {
        let input_gain = configured_input_gain(config);
        let Ok(()) = self
            .resampler
            .push_into(&chunk.samples, &mut self.resampled_chunks)
        else {
            emit_parapper_error(
                &self.handle,
                ParapperErrorType::Resampler,
                ErrorSeverity::Warning,
                Some("Failed to resample input audio".to_string()),
            );
            return;
        };
        let mut resampled_chunks = std::mem::take(&mut self.resampled_chunks);
        for mut samples in resampled_chunks.drain(..) {
            let pre_gain_level = peak_level(&samples);
            apply_input_gain(&mut samples, input_gain);
            let processed = if let Some(noise_cancellation) = self.noise_cancellation.as_mut() {
                match noise_cancellation.process(&samples) {
                    Ok(processed) => processed,
                    Err(err) => {
                        emit_parapper_error(
                            &self.handle,
                            ParapperErrorType::AudioInput,
                            ErrorSeverity::Warning,
                            Some(err.to_string()),
                        );
                        continue;
                    }
                }
            } else {
                ProcessedAudioChunk::shared(samples)
            };
            let post_gain_level = peak_level(processed.vad_samples());
            self.input_level_emitter.push_for_source(
                &self.handle,
                pre_gain_level,
                post_gain_level,
                self.source_id.as_deref(),
            );
            let event = AudioChunkEvent {
                source_id: self.source_id.clone(),
                source_sample_rate: self.source_sample_rate,
                sample_rate: ASR_SAMPLE_RATE,
                frames: processed.vad_samples().len(),
                level: post_gain_level,
                pre_gain_level,
            };
            let _ = self.handle.emit("parapper://audio-chunk", event);
            on_processed_chunk(processed);
        }
        self.resampled_chunks = resampled_chunks;
    }
}

fn create_noise_cancellation_engine(
    handle: &AppHandle,
    config: &ParapperConfig,
) -> Result<Option<Box<dyn NoiseCancellationEngine>>> {
    if !config.noise_cancellation.enabled {
        return Ok(None);
    }

    let model_dir = noise_cancellation_model_dir(handle, config.noise_cancellation.model)?;
    Ok(Some(Box::new(UlUnasNoiseCancellationEngine::new(
        &model_dir,
    )?)))
}

pub(super) fn input_volume_db_to_gain(volume_db: f32) -> f32 {
    let volume_db = normalize_input_volume_db(volume_db);
    if volume_db == MIN_INPUT_VOLUME_DB {
        return 0.0;
    }
    10.0_f32.powf(volume_db / 20.0)
}

pub(super) fn configured_input_gain(config: &ParapperConfig) -> f32 {
    // Explicit mute and a resolved 0% profile both gate the samples. This
    // advances the source through VAD with silent frames, allowing any active
    // segment to close deterministically while every other source remains
    // scheduled normally.
    if config.input.muted {
        0.0
    } else {
        input_volume_db_to_gain(config.input.volume_db)
    }
}

pub(super) fn apply_input_gain(samples: &mut [f32], gain: f32) {
    let gain = if gain.is_finite() { gain } else { 1.0 };
    for sample in samples {
        *sample *= gain;
    }
}

#[derive(Default)]
pub(super) struct InputLevelEmitter {
    chunks_since_emit: u32,
    pre_gain_peak_level: f32,
    post_gain_peak_level: f32,
}

impl InputLevelEmitter {
    #[cfg(test)]
    pub(super) fn push(&mut self, handle: &AppHandle, pre_gain_level: f32, post_gain_level: f32) {
        self.push_for_source(handle, pre_gain_level, post_gain_level, None);
    }

    pub(super) fn push_for_source(
        &mut self,
        handle: &AppHandle,
        pre_gain_level: f32,
        post_gain_level: f32,
        source_id: Option<&str>,
    ) {
        self.chunks_since_emit += 1;
        if pre_gain_level.is_finite() {
            self.pre_gain_peak_level = self.pre_gain_peak_level.max(pre_gain_level);
        }
        if post_gain_level.is_finite() {
            self.post_gain_peak_level = self.post_gain_peak_level.max(post_gain_level);
        }

        if self.chunks_since_emit >= INPUT_LEVEL_EMIT_CHUNKS {
            let _ = handle.emit(
                "parapper://input-level",
                InputLevelEvent {
                    source_id: source_id.map(str::to_owned),
                    pre_gain_level: self.pre_gain_peak_level,
                    post_gain_level: self.post_gain_peak_level,
                },
            );
            self.chunks_since_emit = 0;
            self.pre_gain_peak_level = 0.0;
            self.post_gain_peak_level = 0.0;
        }
    }
}
