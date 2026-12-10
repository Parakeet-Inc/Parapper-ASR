use super::super::{ManualAsrHandle, vad};
use crate::transcription::task::AsrTaskKind;
use crate::{RecognitionDriver, SttEngineConfig, VadResult};

pub(super) fn replay_vad_frames_for_runtime(
    runtime: &mut RecognitionDriver,
    config: &SttEngineConfig,
    frames: impl IntoIterator<Item = (Vec<f32>, VadResult)>,
) {
    runtime.update_runtime_parameters(config.runtime_parameters());
    for (samples, vad_result) in frames {
        runtime.push_vad_frame(&samples, vad_result);
        runtime.step();
    }
}

pub(super) fn push_silence_chunks(
    runtime: &mut RecognitionDriver,
    config: &SttEngineConfig,
    sample_rate: u32,
    chunks: usize,
) {
    let chunk_len = frames_for_millis(sample_rate, config.segmentation.vad_interval_ms);
    let silence = vec![0.0; chunk_len];
    for _ in 0..chunks {
        runtime.push_vad_frame(&silence, vad(false));
        runtime.step();
    }
}

pub(super) fn frames_for_millis(sample_rate: u32, millis: u32) -> usize {
    usize::try_from((u64::from(sample_rate) * u64::from(millis)).div_ceil(1000))
        .expect("test sample count should fit usize")
}

pub(super) fn finish_submitted_interim_before_completion(
    runtime: &mut RecognitionDriver,
    asr: &ManualAsrHandle,
) {
    // End silence drops queued deltas, but the already submitted interim returns first.
    if runtime
        .requests
        .in_flight_request
        .as_ref()
        .is_some_and(|request| request.kind == AsrTaskKind::InterimDisplay)
    {
        asr.complete_next_with_text("interim tail");
        runtime.step();
        runtime.step();
    }
}
