//! Stream creation shared by capture and playback. CPAL 0.17's Android
//! builder omits the `AAudio` performance request, so configure it here while
//! keeping CPAL's stream ownership, start/stop and device enumeration.
use anyhow::Result;
use cpal::{Device, SizedSample, Stream, StreamConfig};

#[cfg(any(target_os = "android", test))]
pub(super) fn aaudio_device_id(cpal_id: &str) -> Result<Option<i32>> {
    use anyhow::Context;

    match cpal_id.parse::<i32>().context("Invalid AAudio device ID")? {
        // CPAL uses -1 for its default device. AAudio uses 0 for unspecified.
        -1 | 0 => Ok(None),
        id if id > 0 => Ok(Some(id)),
        id => anyhow::bail!("Invalid AAudio device ID: {id}"),
    }
}

pub(super) fn input_config(device: &Device) -> Result<cpal::SupportedStreamConfig> {
    use cpal::traits::DeviceTrait;
    let config = device.default_input_config()?;
    #[cfg(target_os = "android")]
    let config = android::native_config(device, &config, ndk::audio::AudioDirection::Input)?;
    Ok(config)
}

pub(super) fn output_config(device: &Device) -> Result<cpal::SupportedStreamConfig> {
    use cpal::traits::DeviceTrait;
    let config = device.default_output_config()?;
    #[cfg(target_os = "android")]
    let config = android::native_config(device, &config, ndk::audio::AudioDirection::Output)?;
    Ok(config)
}

#[cfg(not(target_os = "android"))]
pub(super) fn input<T: SizedSample>(
    device: &Device,
    config: &StreamConfig,
    mut callback: impl FnMut(&[T]) + Send + 'static,
) -> Result<Stream> {
    use cpal::traits::DeviceTrait;
    Ok(device.build_input_stream(
        config,
        move |data, _| callback(data),
        |error| log::warn!("Audio input stream error: {error}"),
        None,
    )?)
}

#[cfg(not(target_os = "android"))]
pub(super) fn output<T: SizedSample>(
    device: &Device,
    config: &StreamConfig,
    mut callback: impl FnMut(&mut [T]) + Send + 'static,
) -> Result<Stream> {
    use cpal::traits::DeviceTrait;
    Ok(device.build_output_stream(
        config,
        move |data, _| callback(data),
        |error| log::warn!("Audio output stream error: {error}"),
        None,
    )?)
}

#[cfg(target_os = "android")]
mod android {
    use super::{Device, Result, SizedSample, Stream, StreamConfig, aaudio_device_id};
    use anyhow::{Context, ensure};
    use cpal::{
        SampleFormat,
        traits::{DeviceTrait, HostTrait},
    };
    use ndk::audio::{
        AudioCallbackResult, AudioDirection, AudioFormat, AudioPerformanceMode, AudioSharingMode,
        AudioStream, AudioStreamBuilder,
    };
    use std::sync::{Arc, Mutex};

    type NativeStream = <<cpal::platform::AAudioHost as HostTrait>::Device as DeviceTrait>::Stream;

    pub(super) fn native_config(
        device: &Device,
        supported: &cpal::SupportedStreamConfig,
        direction: AudioDirection,
    ) -> Result<cpal::SupportedStreamConfig> {
        // CPAL's default heuristics prefer 44.1 kHz, which need not be the
        // hardware rate. Query AAudio with an unspecified rate before creating
        // the resampler. This probe is closed without ever starting capture.
        let mut config = supported.config();
        config.sample_rate = 0;
        let builder = match supported.sample_format() {
            SampleFormat::I16 => builder::<i16>(device, &config, direction)?,
            SampleFormat::F32 => builder::<f32>(device, &config, direction)?,
            format => anyhow::bail!("Unsupported AAudio sample format: {format:?}"),
        };
        let probe = builder
            .data_callback(Box::new(|_, _, _| AudioCallbackResult::Continue))
            .open_stream()?;
        Ok(cpal::SupportedStreamConfig::new(
            supported.channels(),
            u32::try_from(probe.sample_rate())?,
            *supported.buffer_size(),
            supported.sample_format(),
        ))
    }

    fn builder<T: SizedSample>(
        device: &Device,
        config: &StreamConfig,
        direction: AudioDirection,
    ) -> Result<AudioStreamBuilder> {
        ensure!(config.channels > 0, "AAudio channel count must be positive");
        let format = match T::FORMAT {
            SampleFormat::I16 => AudioFormat::PCM_I16,
            SampleFormat::F32 => AudioFormat::PCM_Float,
            format => anyhow::bail!("Unsupported AAudio sample format: {format:?}"),
        };
        let mut builder = AudioStreamBuilder::new()?.direction(direction);
        if let Some(id) = aaudio_device_id(&device.id()?.1)? {
            builder = builder.device_id(id);
        }
        Ok(builder
            .channel_count(i32::from(config.channels))
            // The caller uses the device's native default rate and resamples
            // outside the callback; never ask AAudio for the ASR's 16 kHz.
            .sample_rate(i32::try_from(config.sample_rate)?)
            .format(format)
            .performance_mode(AudioPerformanceMode::LowLatency)
            .sharing_mode(AudioSharingMode::Exclusive)
            .error_callback(Box::new(|_, error| {
                log::warn!("AAudio stream error: {error}");
            })))
    }

    fn finish(
        stream: AudioStream,
        config: &StreamConfig,
        direction: AudioDirection,
    ) -> Result<Stream> {
        ensure!(
            stream.sample_rate() == i32::try_from(config.sample_rate)?
                && stream.channel_count() == i32::from(config.channels),
            "AAudio changed the requested PCM layout"
        );
        // Output needs two hardware bursts of buffering. Capture callbacks use
        // AAudio's natural burst size without forcing a larger callback block.
        if direction == AudioDirection::Output {
            let requested_frames = stream.frames_per_burst().saturating_mul(2);
            // AAudio returns the applied frame count on success. ndk 0.9 wraps
            // every nonzero return value in AudioError, including that count.
            if let Err(error) = stream.set_buffer_size_in_frames(requested_frames)
                && i32::from(error) < 0
            {
                return Err(error).context("Could not set AAudio output buffer size");
            }
        }
        log::info!(
            "AAudio {direction:?}: performance={:?} sharing={:?} sample_rate={} channels={} frames_per_burst={} buffer_frames={} device_id={}",
            stream.performance_mode(),
            stream.sharing_mode(),
            stream.sample_rate(),
            stream.channel_count(),
            stream.frames_per_burst(),
            stream.buffer_size_in_frames(),
            stream.device_id()
        );
        // CPAL's AAudio Stream provides Send + Sync for this exact ownership
        // layout; its mutex serializes control and close operations.
        #[allow(clippy::arc_with_non_send_sync)]
        let shared = Arc::new(Mutex::new(stream));
        let native = match direction {
            AudioDirection::Input => NativeStream::Input(shared),
            AudioDirection::Output => NativeStream::Output(shared),
            _ => anyhow::bail!("Invalid AAudio direction"),
        };
        Ok(native.into())
    }

    pub(crate) fn input<T: SizedSample>(
        device: &Device,
        config: &StreamConfig,
        mut callback: impl FnMut(&[T]) + Send + 'static,
    ) -> Result<Stream> {
        let channels = usize::from(config.channels);
        let stream = builder::<T>(device, config, AudioDirection::Input)?
            .data_callback(Box::new(move |_, data, frames| {
                let Ok(frames) = usize::try_from(frames) else {
                    return AudioCallbackResult::Continue;
                };
                if frames == 0 || data.is_null() {
                    return AudioCallbackResult::Continue;
                }
                // SAFETY: AAudio supplies frames * configured channels samples
                // of the requested T format, valid only during this callback.
                let samples =
                    unsafe { std::slice::from_raw_parts(data.cast::<T>(), frames * channels) };
                callback(samples);
                AudioCallbackResult::Continue
            }))
            .open_stream()?;
        finish(stream, config, AudioDirection::Input)
    }

    pub(crate) fn output<T: SizedSample>(
        device: &Device,
        config: &StreamConfig,
        mut callback: impl FnMut(&mut [T]) + Send + 'static,
    ) -> Result<Stream> {
        let channels = usize::from(config.channels);
        let stream = builder::<T>(device, config, AudioDirection::Output)?
            .data_callback(Box::new(move |_, data, frames| {
                let Ok(frames) = usize::try_from(frames) else {
                    return AudioCallbackResult::Continue;
                };
                if frames == 0 || data.is_null() {
                    return AudioCallbackResult::Continue;
                }
                // SAFETY: AAudio supplies an exclusive output buffer with the
                // requested PCM format and configured channel count.
                let samples =
                    unsafe { std::slice::from_raw_parts_mut(data.cast::<T>(), frames * channels) };
                callback(samples);
                AudioCallbackResult::Continue
            }))
            .open_stream()?;
        finish(stream, config, AudioDirection::Output)
    }
}

#[cfg(target_os = "android")]
pub(super) use android::{input, output};

#[cfg(test)]
mod tests {
    use super::aaudio_device_id;

    #[test]
    fn aaudio_omits_the_id_only_for_system_defaults_and_preserves_explicit_routes() {
        for (cpal_id, expected) in [("-1", None), ("0", None), ("23", Some(23))] {
            assert_eq!(aaudio_device_id(cpal_id).unwrap(), expected, "{cpal_id}");
        }
        for cpal_id in ["-2", "abc"] {
            assert!(aaudio_device_id(cpal_id).is_err(), "{cpal_id}");
        }
    }
}
