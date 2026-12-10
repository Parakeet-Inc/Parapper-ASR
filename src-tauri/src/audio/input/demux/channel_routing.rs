use super::super::ExplicitAudioLaneStartup;
use crate::{
    audio::stream::{
        CaptureSequence, ChannelDemuxError, InputChunk, InterleavedPcmChunk,
        demux_selected_channels,
    },
    config::RecognitionSourceConfig,
};
use parapper_stt_engine::{SourceId, SourceIdentitySnapshot};
use std::{
    error::Error,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExplicitChannelLayoutError {
    ZeroChannelCount {
        endpoint_id: String,
    },
    ChannelIndexOutOfRange {
        endpoint_id: String,
        source_id: String,
        channel_index: u16,
        channel_count: u16,
    },
}

impl fmt::Display for ExplicitChannelLayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroChannelCount { endpoint_id } => {
                write!(
                    formatter,
                    "explicit capture endpoint {endpoint_id} has zero channels"
                )
            }
            Self::ChannelIndexOutOfRange {
                endpoint_id,
                source_id,
                channel_index,
                channel_count,
            } => write!(
                formatter,
                "recognition source {source_id} selects channel {channel_index}, outside explicit capture endpoint {endpoint_id} with {channel_count} channels"
            ),
        }
    }
}

impl Error for ExplicitChannelLayoutError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DemuxRunError {
    Structural {
        endpoint_id: String,
        capture_sequence: CaptureSequence,
        source: ChannelDemuxError,
    },
    LaneDisconnected {
        endpoint_id: String,
        source_id: String,
        capture_sequence: CaptureSequence,
    },
}

impl fmt::Display for DemuxRunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Structural {
                endpoint_id,
                capture_sequence,
                source,
            } => write!(
                formatter,
                "explicit capture demux failed for endpoint {endpoint_id} at sequence {}: {source}",
                capture_sequence.0
            ),
            Self::LaneDisconnected {
                endpoint_id,
                source_id,
                capture_sequence,
            } => write!(
                formatter,
                "explicit capture lane {source_id} disconnected from endpoint {endpoint_id} at sequence {}",
                capture_sequence.0
            ),
        }
    }
}

impl Error for DemuxRunError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Structural { source, .. } => Some(source),
            Self::LaneDisconnected { .. } => None,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct DemuxControl {
    cancelled: AtomicBool,
}

impl DemuxControl {
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

pub(crate) struct DemuxLane {
    pub(super) identity: SourceIdentitySnapshot,
    pub(super) channel_index: u16,
    pub(super) sender: BoundedDemuxLaneSender,
}

/// Coalesced producer-side discontinuity state.  The callback/demux thread
/// records overflow atomically; it never waits for scheduler control traffic.
#[derive(Debug, Default)]
pub(crate) struct SourceQueueOverrun {
    epoch: AtomicU64,
    dropped_samples: AtomicU64,
}

impl SourceQueueOverrun {
    pub(crate) fn snapshot(&self) -> (u64, u64) {
        (
            self.epoch.load(Ordering::Acquire),
            self.dropped_samples.load(Ordering::Acquire),
        )
    }

    fn record(&self, samples: usize) {
        self.dropped_samples
            .fetch_add(u64::try_from(samples).unwrap_or(u64::MAX), Ordering::AcqRel);
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundedDemuxSendError {
    Overrun,
    Disconnected,
}

pub(super) struct BoundedDemuxLaneSender {
    pub(super) sender: Sender<InputChunk>,
    pub(super) queued_samples: Arc<AtomicUsize>,
    pub(super) max_queued_samples: usize,
    pub(super) overrun: Arc<SourceQueueOverrun>,
}

impl BoundedDemuxLaneSender {
    fn try_send(
        &self,
        samples: Vec<f32>,
        capture_sequence: CaptureSequence,
    ) -> Result<(), BoundedDemuxSendError> {
        let sample_count = samples.len();
        if self
            .queued_samples
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |queued| {
                queued
                    .checked_add(sample_count)
                    .filter(|next| *next <= self.max_queued_samples)
            })
            .is_err()
        {
            self.overrun.record(sample_count);
            return Err(BoundedDemuxSendError::Overrun);
        }
        let chunk = InputChunk::with_capture_sequence_and_queue_permit(
            samples,
            capture_sequence,
            self.queued_samples.clone(),
        );
        self.sender
            .send(chunk)
            .map_err(|_| BoundedDemuxSendError::Disconnected)
    }
}

// Match the existing WebSocket input budget: it is long enough for normal
// scheduler jitter while bounding retained audio to two seconds per source.
const EXPLICIT_SOURCE_QUEUE_BUDGET_MS: usize = 2_000;

pub(crate) fn validate_explicit_channel_layout(
    endpoint_id: &str,
    sources: &[RecognitionSourceConfig],
    channel_count: u16,
) -> std::result::Result<(), ExplicitChannelLayoutError> {
    if channel_count == 0 {
        return Err(ExplicitChannelLayoutError::ZeroChannelCount {
            endpoint_id: endpoint_id.to_owned(),
        });
    }
    if let Some(source) = sources
        .iter()
        .find(|source| source.channel_index >= channel_count)
    {
        return Err(ExplicitChannelLayoutError::ChannelIndexOutOfRange {
            endpoint_id: endpoint_id.to_owned(),
            source_id: source.source_id.clone(),
            channel_index: source.channel_index,
            channel_count,
        });
    }
    Ok(())
}

pub(in crate::audio::input) fn build_explicit_lanes(
    sources: &[RecognitionSourceConfig],
    source_sample_rate: u32,
) -> (Vec<DemuxLane>, Vec<ExplicitAudioLaneStartup>) {
    sources
        .iter()
        .map(|source| {
            let identity = SourceIdentitySnapshot::new(
                SourceId::from(source.source_id.clone()),
                source.speaker_label.clone(),
                source.capture_endpoint_id.clone(),
                Some(source.channel_index),
            );
            let (sender, receiver) = channel();
            let queue_overrun = Arc::new(SourceQueueOverrun::default());
            let queued_samples = Arc::new(AtomicUsize::new(0));
            let max_queued_samples = usize::try_from(source_sample_rate)
                .unwrap_or(usize::MAX)
                .saturating_mul(EXPLICIT_SOURCE_QUEUE_BUDGET_MS)
                / 1_000;
            (
                DemuxLane {
                    identity: identity.clone(),
                    channel_index: source.channel_index,
                    sender: BoundedDemuxLaneSender {
                        sender,
                        queued_samples,
                        max_queued_samples,
                        overrun: queue_overrun.clone(),
                    },
                },
                ExplicitAudioLaneStartup {
                    identity,
                    receiver,
                    queue_overrun,
                    source_sample_rate,
                },
            )
        })
        .unzip()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the worker owns all lane senders so every receiver closes together on return"
)]
pub(crate) fn run_demux(
    endpoint_id: &str,
    receiver: Receiver<InterleavedPcmChunk>,
    lanes: Vec<DemuxLane>,
    control: &DemuxControl,
) -> std::result::Result<(), DemuxRunError> {
    let selected_channels = lanes
        .iter()
        .map(|lane| lane.channel_index)
        .collect::<Vec<_>>();

    for chunk in receiver {
        if control.is_cancelled() {
            return Ok(());
        }
        let capture_sequence = chunk.capture_sequence;
        let mono_chunks =
            demux_selected_channels(&chunk, &selected_channels).map_err(|source| {
                DemuxRunError::Structural {
                    endpoint_id: endpoint_id.to_owned(),
                    capture_sequence,
                    source,
                }
            })?;

        for (lane, mono_chunk) in lanes.iter().zip(mono_chunks) {
            if control.is_cancelled() {
                return Ok(());
            }
            match lane
                .sender
                .try_send(mono_chunk.samples, mono_chunk.capture_sequence)
            {
                Ok(()) | Err(BoundedDemuxSendError::Overrun) => {}
                Err(BoundedDemuxSendError::Disconnected) => {
                    return Err(DemuxRunError::LaneDisconnected {
                        endpoint_id: endpoint_id.to_owned(),
                        source_id: lane.identity.source_id.to_string(),
                        capture_sequence,
                    });
                }
            }
        }
    }
    Ok(())
}
