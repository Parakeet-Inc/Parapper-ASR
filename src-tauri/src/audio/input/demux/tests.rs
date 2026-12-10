use super::channel_routing::{BoundedDemuxLaneSender, DemuxLane, ExplicitChannelLayoutError};
use super::{
    DemuxControl, DemuxRunError, SourceQueueOverrun, build_explicit_lanes, run_demux,
    validate_explicit_channel_layout,
};
use crate::{
    audio::{
        ASR_SAMPLE_RATE,
        stream::{CaptureSequence, InterleavedPcmChunk},
    },
    config::RecognitionSourceConfig,
};
use parapper_stt_engine::{SourceId, SourceIdentitySnapshot};
use std::{
    sync::{Arc, atomic::AtomicUsize, mpsc},
    time::Duration,
};

#[test]
fn explicit_channel_validation_rejects_out_of_range_before_stream_or_worker_creation() {
    let sources = vec![RecognitionSourceConfig {
        source_id: "speaker-b".to_owned(),
        speaker_label: "Speaker B".to_owned(),
        capture_endpoint_id: "interface-1".to_owned(),
        channel_index: 2,
        asr_route_policy: None,
        delivery_profile_id: None,
    }];

    assert_eq!(
        validate_explicit_channel_layout("interface-1", &sources, 2),
        Err(ExplicitChannelLayoutError::ChannelIndexOutOfRange {
            endpoint_id: "interface-1".to_owned(),
            source_id: "speaker-b".to_owned(),
            channel_index: 2,
            channel_count: 2,
        })
    );
}

#[test]
fn explicit_lane_startup_preserves_config_order_and_identity_snapshot() {
    let sources = vec![
        RecognitionSourceConfig {
            source_id: "speaker-b".to_owned(),
            speaker_label: "Speaker B".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 1,
            asr_route_policy: None,
            delivery_profile_id: None,
        },
        RecognitionSourceConfig {
            source_id: "speaker-a".to_owned(),
            speaker_label: "Speaker A".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 0,
            asr_route_policy: None,
            delivery_profile_id: None,
        },
    ];

    let (demux_lanes, startup_lanes) = build_explicit_lanes(&sources, ASR_SAMPLE_RATE);

    assert_eq!(
        startup_lanes
            .iter()
            .map(|lane| lane.identity.clone())
            .collect::<Vec<_>>(),
        vec![
            SourceIdentitySnapshot::new(
                SourceId::from("speaker-b"),
                "Speaker B".to_owned(),
                "interface-1".to_owned(),
                Some(1),
            ),
            SourceIdentitySnapshot::new(
                SourceId::from("speaker-a"),
                "Speaker A".to_owned(),
                "interface-1".to_owned(),
                Some(0),
            ),
        ]
    );
    assert_eq!(
        demux_lanes
            .iter()
            .map(|lane| lane.channel_index)
            .collect::<Vec<_>>(),
        vec![1, 0]
    );
    assert_eq!(
        startup_lanes
            .iter()
            .map(|lane| lane.source_sample_rate)
            .collect::<Vec<_>>(),
        vec![ASR_SAMPLE_RATE, ASR_SAMPLE_RATE],
        "every lane must retain the native rate of its endpoint so a later multi-device scheduler can resample each source independently"
    );
}

#[test]
fn demux_worker_delivers_identical_samples_and_sequences_to_lanes_sharing_a_channel() {
    let (central_sender, central_receiver) = mpsc::channel();
    central_sender
        .send(InterleavedPcmChunk::new(
            CaptureSequence(41),
            2,
            vec![1.0, 10.0, 2.0, 20.0],
        ))
        .unwrap();
    central_sender
        .send(InterleavedPcmChunk::new(
            CaptureSequence(42),
            2,
            vec![3.0, 30.0],
        ))
        .unwrap();
    drop(central_sender);
    let (speaker_b, first_lane_receiver) = demux_lane("speaker-b", "Speaker B", 1);
    let (speaker_a, second_lane_receiver) = demux_lane("speaker-a", "Speaker A", 0);
    let (speaker_b_comparison, comparison_receiver) =
        demux_lane("speaker-b-comparison", "Speaker B comparison", 1);
    let control = Arc::new(DemuxControl::default());

    run_demux(
        "interface-1",
        central_receiver,
        vec![speaker_b, speaker_a, speaker_b_comparison],
        &control,
    )
    .expect("valid central chunks must drain to every configured lane");

    let speaker_b_chunks = captured_lane_chunks(first_lane_receiver);
    assert_eq!(speaker_b_chunks, captured_lane_chunks(comparison_receiver));
    assert_eq!(
        speaker_b_chunks,
        vec![
            (CaptureSequence(41), vec![10.0, 20.0]),
            (CaptureSequence(42), vec![30.0]),
        ]
    );
    assert_eq!(
        captured_lane_chunks(second_lane_receiver),
        vec![
            (CaptureSequence(41), vec![1.0, 2.0]),
            (CaptureSequence(42), vec![3.0]),
        ]
    );
}

#[test]
fn explicit_lane_queue_overrun_records_discontinuities_without_aborting_capture() {
    let sources = vec![
        RecognitionSourceConfig {
            source_id: "speaker-a".to_owned(),
            speaker_label: "Speaker A".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 0,
            asr_route_policy: None,
            delivery_profile_id: None,
        },
        RecognitionSourceConfig {
            source_id: "speaker-b".to_owned(),
            speaker_label: "Speaker B".to_owned(),
            capture_endpoint_id: "interface-1".to_owned(),
            channel_index: 1,
            asr_route_policy: None,
            delivery_profile_id: None,
        },
    ];
    // At 1 Hz the documented two-second budget admits two one-sample
    // chunks. A third capture payload overruns both full lanes, and its
    // discontinuity is observable rather than silently accepted.
    let (lanes, startups) = build_explicit_lanes(&sources, 1);
    let (central_sender, central_receiver) = mpsc::channel();
    for (sequence, samples) in [
        (1, vec![1.0, 10.0]),
        (2, vec![2.0, 20.0]),
        (3, vec![3.0, 30.0]),
    ] {
        central_sender
            .send(InterleavedPcmChunk::new(
                CaptureSequence(sequence),
                2,
                samples,
            ))
            .unwrap();
    }
    drop(central_sender);

    run_demux(
        "interface-1",
        central_receiver,
        lanes,
        &DemuxControl::default(),
    )
    .expect("one source queue overrun must not terminate the capture endpoint");

    let delivered = startups
        .into_iter()
        .map(|lane| {
            let queue_state = lane.queue_overrun.snapshot();
            let samples = captured_lane_chunks(lane.receiver);
            (samples, queue_state)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        delivered,
        vec![
            (
                vec![
                    (CaptureSequence(1), vec![1.0]),
                    (CaptureSequence(2), vec![2.0]),
                ],
                (1, 1),
            ),
            (
                vec![
                    (CaptureSequence(1), vec![10.0]),
                    (CaptureSequence(2), vec![20.0]),
                ],
                (1, 1),
            ),
        ],
        "each full source queue records its own loss and retains FIFO audio accepted before the discontinuity"
    );
}

#[test]
fn cancelled_demux_discards_central_backlog_without_lane_delivery() {
    let (central_sender, central_receiver) = mpsc::channel();
    central_sender
        .send(InterleavedPcmChunk::new(
            CaptureSequence(41),
            2,
            vec![1.0, 10.0],
        ))
        .unwrap();
    drop(central_sender);
    let (lane, lane_receiver) = demux_lane("speaker-a", "Speaker A", 0);
    let control = Arc::new(DemuxControl::default());
    control.cancel();

    run_demux("interface-1", central_receiver, vec![lane], &control)
        .expect("cancelled demux must drain and close cleanly");

    assert_eq!(captured_lane_chunks(lane_receiver), Vec::new());
}

#[test]
fn disconnected_source_sender_stops_demux_and_closes_every_lane() {
    let (central_sender, central_receiver) = mpsc::channel();
    central_sender
        .send(InterleavedPcmChunk::new(
            CaptureSequence(41),
            2,
            vec![1.0, 10.0],
        ))
        .unwrap();
    drop(central_sender);
    let (disconnected, disconnected_receiver) = demux_lane("speaker-a", "Speaker A", 0);
    let (other, other_receiver) = demux_lane("speaker-b", "Speaker B", 1);
    drop(disconnected_receiver);

    assert_eq!(
        run_demux(
            "interface-1",
            central_receiver,
            vec![disconnected, other],
            &DemuxControl::default(),
        ),
        Err(DemuxRunError::LaneDisconnected {
            endpoint_id: "interface-1".to_owned(),
            source_id: "speaker-a".to_owned(),
            capture_sequence: CaptureSequence(41),
        })
    );
    assert!(
        other_receiver.recv().is_err(),
        "one disconnected source must terminate demux and close every remaining sender"
    );
}

fn demux_lane(
    source_id: &str,
    speaker_label: &str,
    channel_index: u16,
) -> (DemuxLane, mpsc::Receiver<crate::audio::InputChunk>) {
    let (sender, receiver) = mpsc::channel();
    (
        DemuxLane {
            identity: SourceIdentitySnapshot::new(
                SourceId::from(source_id),
                speaker_label.to_owned(),
                "interface-1".to_owned(),
                Some(channel_index),
            ),
            channel_index,
            sender: BoundedDemuxLaneSender {
                sender,
                queued_samples: Arc::new(AtomicUsize::new(0)),
                max_queued_samples: ASR_SAMPLE_RATE as usize * 2,
                overrun: Arc::new(SourceQueueOverrun::default()),
            },
        },
        receiver,
    )
}

fn captured_lane_chunks(
    receiver: mpsc::Receiver<crate::audio::InputChunk>,
) -> Vec<(CaptureSequence, Vec<f32>)> {
    receiver
        .into_iter()
        .map(|chunk| {
            (
                chunk
                    .capture_sequence
                    .expect("explicit lane chunk must retain capture sequence"),
                chunk.samples,
            )
        })
        .collect()
}
