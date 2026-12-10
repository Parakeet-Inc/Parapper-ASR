use crate::config::{CaptureEndpointConfig, ParapperConfig, RecognitionSourceConfig};
use anyhow::{Context, Result};
use cpal::{Stream, traits::StreamTrait};
use parapper_stt_engine::SourceIdentitySnapshot;
use std::{
    sync::{
        Arc,
        mpsc::{Receiver, channel},
    },
    thread::{self, JoinHandle},
};

use super::super::{
    device::{InputDeviceSelection, selected_input_device, selected_input_device_strict},
    stream::{InputChunk, build_input_stream, build_interleaved_input_stream},
};
use super::demux::build_explicit_lanes;
use super::{
    DemuxControl, DemuxRunError, SourceQueueOverrun, run_demux, validate_explicit_channel_layout,
};

pub struct RunningAudioInput {
    stream: Option<Stream>,
    demux_worker: Option<JoinHandle<std::result::Result<(), DemuxRunError>>>,
    demux_control: Option<Arc<DemuxControl>>,
}

pub(crate) struct RunningAudioInputStartup {
    pub(crate) input: RunningAudioInput,
    pub(crate) receiver: Receiver<InputChunk>,
    pub(crate) source_sample_rate: u32,
}

pub(crate) struct ExplicitAudioLaneStartup {
    pub(crate) identity: SourceIdentitySnapshot,
    pub(crate) receiver: Receiver<InputChunk>,
    pub(crate) queue_overrun: Arc<SourceQueueOverrun>,
    /// Native sample rate of the capture endpoint that produced this lane.
    /// Every lane is independently resampled before it joins the shared 16 kHz
    /// scheduler, so endpoints may use different device clocks.
    pub(crate) source_sample_rate: u32,
}

pub(crate) struct PreparedExplicitAudioInput {
    pub(crate) input: RunningAudioInput,
    pub(crate) lanes: Vec<ExplicitAudioLaneStartup>,
}

impl RunningAudioInput {
    pub(crate) fn start(config: &ParapperConfig) -> Result<super::RunningAudioInputStartup> {
        let selection = selected_input_device(config)?;
        let source_sample_rate = selection.stream_config.sample_rate;
        // Intentionally unbounded: recognition quality depends on preserving the
        // exact audio stream, and the CPAL callback must not block or drop chunks.
        // The worker drains this queue before each VAD step.
        let (sender, receiver) = channel();
        let stream = build_input_stream(
            &selection.device,
            &selection.stream_config,
            selection.sample_format,
            sender,
        )?;
        stream.play().context("Failed to start input stream")?;

        Ok(RunningAudioInputStartup {
            input: Self {
                stream: Some(stream),
                demux_worker: None,
                demux_control: None,
            },
            receiver,
            source_sample_rate,
        })
    }

    pub(crate) fn prepare_explicit(config: &ParapperConfig) -> Result<PreparedExplicitAudioInput> {
        let endpoint = config
            .input
            .capture_endpoint
            .as_ref()
            .context("explicit input startup requires capture_endpoint")?;
        if config.input.recognition_sources.is_empty() {
            anyhow::bail!("explicit input startup requires recognition_sources");
        }

        Self::prepare_profile_endpoint(endpoint, &config.input.recognition_sources)
    }

    /// Prepares one physical capture endpoint without starting playback.
    ///
    /// Profile-mode startup calls this once per distinct `(device_host,
    /// device_id)` group, then merges the returned source lanes into one shared
    /// recognition scheduler. Keeping this operation endpoint-scoped preserves
    /// one CPAL stream and one demux worker for profiles that select different
    /// channels of the same audio interface.
    pub(crate) fn prepare_profile_endpoint(
        endpoint: &CaptureEndpointConfig,
        sources: &[RecognitionSourceConfig],
    ) -> Result<PreparedExplicitAudioInput> {
        if sources.is_empty() {
            anyhow::bail!("capture endpoint requires at least one recognition source");
        }

        let selection = selected_input_device_strict(&endpoint.device_host, &endpoint.device_id)?;
        Self::prepare_selected_profile_endpoint(&endpoint.id, &selection, sources)
    }

    /// Like [`Self::prepare_profile_endpoint`], but resolves the operating
    /// system default input device. Profile schema permits this only for a
    /// single profile, so it cannot accidentally make a multi-device session
    /// depend on an ambiguous default device.
    pub(crate) fn prepare_default_profile_endpoint(
        config: &ParapperConfig,
        endpoint_id: &str,
        sources: &[RecognitionSourceConfig],
    ) -> Result<PreparedExplicitAudioInput> {
        if sources.is_empty() {
            anyhow::bail!("default capture endpoint requires at least one recognition source");
        }
        let selection = selected_input_device(config)?;
        Self::prepare_selected_profile_endpoint(endpoint_id, &selection, sources)
    }

    fn prepare_selected_profile_endpoint(
        endpoint_id: &str,
        selection: &InputDeviceSelection,
        sources: &[RecognitionSourceConfig],
    ) -> Result<PreparedExplicitAudioInput> {
        validate_explicit_channel_layout(endpoint_id, sources, selection.stream_config.channels)?;

        let source_sample_rate = selection.stream_config.sample_rate;
        let (demux_lanes, lanes) = build_explicit_lanes(sources, source_sample_rate);
        let (central_sender, central_receiver) = channel();
        let stream = build_interleaved_input_stream(
            &selection.device,
            &selection.stream_config,
            selection.sample_format,
            central_sender,
        )?;
        let demux_control = Arc::new(DemuxControl::default());
        let worker_control = Arc::clone(&demux_control);
        let worker_endpoint_id = endpoint_id.to_owned();
        let demux_worker = thread::Builder::new()
            .name("parapper-audio-demux".to_owned())
            .spawn(move || {
                let result = run_demux(
                    &worker_endpoint_id,
                    central_receiver,
                    demux_lanes,
                    &worker_control,
                );
                if let Err(error) = &result {
                    log::error!("{error}");
                }
                result
            })
            .context("Failed to spawn explicit input demux worker")?;

        Ok(PreparedExplicitAudioInput {
            input: Self {
                stream: Some(stream),
                demux_worker: Some(demux_worker),
                demux_control: Some(demux_control),
            },
            lanes,
        })
    }

    pub(crate) fn play(&self) -> Result<()> {
        self.stream
            .as_ref()
            .context("audio input stream is no longer available")?
            .play()
            .context("Failed to start explicit input stream")
    }

    pub(crate) fn cancel(&mut self) {
        if let Some(control) = &self.demux_control {
            control.cancel();
        }
        self.shutdown_demux();
    }

    fn shutdown_demux(&mut self) {
        // The callback owns the only central sender. Dropping the stream closes it,
        // allowing a graceful worker to drain every chunk already captured.
        drop(self.stream.take());
        if let Some(worker) = self.demux_worker.take() {
            match worker.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => log::error!("{error}"),
                Err(_) => log::error!("Explicit audio input demux worker panicked"),
            }
        }
        self.demux_control = None;
    }
}

impl Drop for RunningAudioInput {
    fn drop(&mut self) {
        self.shutdown_demux();
    }
}
