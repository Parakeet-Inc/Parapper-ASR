use std::{fs, path::Path};

use anyhow::{Context, Result, anyhow, bail};
use rubato::{
    Async, FixedAsync, PolynomialDegree, Resampler,
    audioadapter::{Adapter, AdapterMut},
};

pub(super) const ASR_SAMPLE_RATE: u32 = 16_000;

pub(super) fn add_asr_edge_silence(
    audio: &mut Vec<f32>,
    speech_ranges: &mut [std::ops::Range<usize>],
    edge_silence_ms: u32,
    fade_ms: u32,
) {
    if audio.is_empty() {
        return;
    }
    let edge_silence = frames_for_millis(ASR_SAMPLE_RATE, edge_silence_ms);
    let fade_samples = frames_for_millis(ASR_SAMPLE_RATE, fade_ms);
    if edge_silence == 0 {
        return;
    }

    let original = std::mem::take(audio);
    audio.reserve(edge_silence + original.len() + edge_silence);
    audio.resize(edge_silence, 0.0);
    audio.extend_from_slice(&original);
    audio.resize(edge_silence + original.len() + edge_silence, 0.0);

    let original_start = edge_silence;
    let original_end = original_start + original.len();
    apply_fade_in(&mut audio[original_start..original_end], fade_samples);
    apply_fade_out(&mut audio[original_start..original_end], fade_samples);

    for range in speech_ranges {
        range.start += edge_silence;
        range.end += edge_silence;
    }
}

fn apply_fade_in(audio: &mut [f32], fade_samples: usize) {
    let fade_samples = fade_samples.min(audio.len());
    if fade_samples == 0 {
        return;
    }
    for (index, sample) in audio.iter_mut().take(fade_samples).enumerate() {
        let gain = index as f32 / fade_samples as f32;
        *sample *= gain;
    }
}

fn apply_fade_out(audio: &mut [f32], fade_samples: usize) {
    let fade_samples = fade_samples.min(audio.len());
    if fade_samples == 0 {
        return;
    }
    let start = audio.len() - fade_samples;
    for (index, sample) in audio[start..].iter_mut().enumerate() {
        let gain = (fade_samples - index) as f32 / fade_samples as f32;
        *sample *= gain;
    }
}

#[derive(Debug)]
pub(super) struct WavAudio {
    pub(super) sample_rate: u32,
    pub(super) samples: Vec<f32>,
}

pub(super) fn read_wav_mono_f32(path: &Path) -> Result<WavAudio> {
    let bytes = fs::read(path)?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("Unsupported WAV header: {}", path.display());
    }

    let mut cursor = 12usize;
    let mut channels = None;
    let mut sample_rate = None;
    let mut bits_per_sample = None;
    let mut data = None;

    while cursor + 8 <= bytes.len() {
        let id = [
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ];
        let len = read_le_u32_at(&bytes, cursor + 4, path, "chunk length")? as usize;
        cursor += 8;
        if cursor + len > bytes.len() {
            bail!("Invalid WAV chunk length in {}", path.display());
        }

        match &id {
            b"fmt " => {
                if len < 16 {
                    bail!("Invalid WAV fmt chunk in {}", path.display());
                }
                let audio_format = read_le_u16_at(&bytes, cursor, path, "audio format")?;
                if audio_format != 1 {
                    bail!("Only PCM WAV is supported: {}", path.display());
                }
                channels = Some(read_le_u16_at(&bytes, cursor + 2, path, "channel count")?);
                sample_rate = Some(read_le_u32_at(&bytes, cursor + 4, path, "sample rate")?);
                bits_per_sample = Some(read_le_u16_at(
                    &bytes,
                    cursor + 14,
                    path,
                    "bits per sample",
                )?);
            }
            b"data" => data = Some(bytes[cursor..cursor + len].to_vec()),
            _ => {}
        }

        let padded_len = len
            .checked_add(len % 2)
            .ok_or_else(|| anyhow!("Invalid WAV chunk padding length in {}", path.display()))?;
        cursor = cursor
            .checked_add(padded_len)
            .ok_or_else(|| anyhow!("Invalid WAV cursor overflow in {}", path.display()))?;
        if cursor > bytes.len() {
            bail!("Invalid WAV chunk padding in {}", path.display());
        }
    }

    let channels =
        channels.ok_or_else(|| anyhow!("WAV fmt chunk not found: {}", path.display()))?;
    let sample_rate =
        sample_rate.ok_or_else(|| anyhow!("WAV sample rate not found: {}", path.display()))?;
    let bits_per_sample =
        bits_per_sample.ok_or_else(|| anyhow!("WAV bits not found: {}", path.display()))?;
    if bits_per_sample != 16 {
        bail!("Only 16-bit WAV is supported: {}", path.display());
    }
    let data = data.ok_or_else(|| anyhow!("WAV data chunk not found: {}", path.display()))?;
    if channels == 0 {
        bail!("WAV channel count is zero: {}", path.display());
    }

    let frame_bytes = usize::from(channels) * 2;
    if data.len() % frame_bytes != 0 {
        bail!("WAV data is not aligned to frames: {}", path.display());
    }

    let mut samples = Vec::with_capacity(data.len() / frame_bytes);
    for frame in data.chunks_exact(frame_bytes) {
        let mut sum = 0.0f32;
        for channel in 0..usize::from(channels) {
            let offset = channel * 2;
            let value = i16::from_le_bytes([frame[offset], frame[offset + 1]]);
            sum += f32::from(value) / 32_768.0;
        }
        samples.push(sum / f32::from(channels));
    }

    Ok(WavAudio {
        sample_rate,
        samples,
    })
}

fn read_le_u16_at(bytes: &[u8], offset: usize, path: &Path, field: &str) -> Result<u16> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| anyhow!("Invalid WAV {field} in {}", path.display()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_le_u32_at(bytes: &[u8], offset: usize, path: &Path, field: &str) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| anyhow!("Invalid WAV {field} in {}", path.display()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(super) fn resample_to_asr_rate(samples: &[f32], source_sample_rate: u32) -> Result<Vec<f32>> {
    if source_sample_rate == ASR_SAMPLE_RATE {
        return Ok(samples.to_vec());
    }

    let input_chunk_size = frames_for_millis(source_sample_rate, 100);
    let mut resampler = Async::<f32>::new_poly(
        f64::from(ASR_SAMPLE_RATE) / f64::from(source_sample_rate),
        1.0,
        PolynomialDegree::Cubic,
        input_chunk_size,
        1,
        FixedAsync::Input,
    )
    .context("Failed to create resampler")?;
    let mut output_buffer = vec![0.0; resampler.output_frames_max()];
    let mut output = Vec::new();
    let mut cursor = 0usize;

    while cursor < samples.len() {
        let end = (cursor + input_chunk_size).min(samples.len());
        let mut input = samples[cursor..end].to_vec();
        if input.len() < input_chunk_size {
            input.resize(input_chunk_size, 0.0);
        }

        let input_adapter = SingleChannelInputAdapter::new(&input);
        let mut output_adapter = SingleChannelOutputAdapter::new(&mut output_buffer);
        let (_, written) =
            resampler.process_into_buffer(&input_adapter, &mut output_adapter, None)?;
        output.extend_from_slice(&output_buffer[..written]);
        cursor = end;
    }

    Ok(output)
}

pub(super) fn frames_for_millis(sample_rate: u32, millis: u32) -> usize {
    ((u64::from(sample_rate) * u64::from(millis)) / 1000)
        .try_into()
        .unwrap_or(1)
}

struct SingleChannelInputAdapter<'a> {
    data: &'a [f32],
}

impl<'a> SingleChannelInputAdapter<'a> {
    fn new(data: &'a [f32]) -> Self {
        Self { data }
    }
}

impl<'a> Adapter<'a, f32> for SingleChannelInputAdapter<'a> {
    unsafe fn read_sample_unchecked(&self, channel: usize, frame: usize) -> f32 {
        debug_assert_eq!(channel, 0);
        // SAFETY: rubato calls this adapter with frame < self.frames() and the
        // adapter exposes exactly one channel.
        unsafe { *self.data.get_unchecked(frame) }
    }

    fn channels(&self) -> usize {
        1
    }

    fn frames(&self) -> usize {
        self.data.len()
    }
}

struct SingleChannelOutputAdapter<'a> {
    data: &'a mut [f32],
}

impl<'a> SingleChannelOutputAdapter<'a> {
    fn new(data: &'a mut [f32]) -> Self {
        Self { data }
    }
}

impl<'a> Adapter<'a, f32> for SingleChannelOutputAdapter<'a> {
    unsafe fn read_sample_unchecked(&self, channel: usize, frame: usize) -> f32 {
        debug_assert_eq!(channel, 0);
        // SAFETY: rubato calls this adapter with frame < self.frames() and the
        // adapter exposes exactly one channel.
        unsafe { *self.data.get_unchecked(frame) }
    }

    fn channels(&self) -> usize {
        1
    }

    fn frames(&self) -> usize {
        self.data.len()
    }
}

impl<'a> AdapterMut<'a, f32> for SingleChannelOutputAdapter<'a> {
    unsafe fn write_sample_unchecked(&mut self, channel: usize, frame: usize, value: &f32) -> bool {
        debug_assert_eq!(channel, 0);
        // SAFETY: rubato calls this adapter with frame < self.frames() and the
        // adapter exposes exactly one mutable output channel.
        unsafe {
            *self.data.get_unchecked_mut(frame) = *value;
        }
        false
    }
}
