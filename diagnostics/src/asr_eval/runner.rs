use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use parapper_models::asr::AsrModel;
use parapper_stt_engine::{OfflineTranscriptionRequest, SAMPLE_RATE_HZ};
use sha2::{Digest, Sha256};

use super::{
    CanonicalWav, EvalRecordV1, EvalRunSummary, EvalTranscriber, RunnerManifestV1, RunnerSampleV1,
    decode_canonical_pcm16_wav, records::write_record,
};

/// Runs a preflighted issue #30 manifest one file at a time.
///
/// The model session is owned by `service` and reused across every utterance.
/// Audio buffers are read, verified, inferred, serialized, and dropped in
/// manifest order, so a 1,000-item subset is never cached in memory. Each JSONL
/// record is flushed before the next item and failures are recorded, not skipped.
///
/// # Errors
///
/// Returns an error only when the JSONL output cannot be written. Per-sample
/// audio and inference errors become `failed` records and remain in the summary.
pub fn run_manifest<W: Write, T: EvalTranscriber + ?Sized>(
    manifest_path: &Path,
    manifest: &RunnerManifestV1,
    model: AsrModel,
    service: &mut T,
    writer: &mut W,
) -> Result<EvalRunSummary> {
    let manifest_root = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut summary = EvalRunSummary {
        total: manifest.samples.len(),
        completed: 0,
        failed: 0,
    };

    for sample in &manifest.samples {
        let record = process_sample(manifest_root, sample, model, service);
        write_record(writer, &record)?;
        match record {
            EvalRecordV1::Completed { .. } => summary.completed += 1,
            EvalRecordV1::Failed { .. } => summary.failed += 1,
        }
    }

    Ok(summary)
}

fn process_sample<T: EvalTranscriber + ?Sized>(
    manifest_root: &Path,
    sample: &RunnerSampleV1,
    model: AsrModel,
    service: &mut T,
) -> EvalRecordV1 {
    let wav = match load_preflighted_audio(manifest_root, sample) {
        Ok(wav) => wav,
        Err(record) => return record,
    };
    let started = Instant::now();
    let result = service.transcribe(OfflineTranscriptionRequest {
        job_id: sample.utterance_id.clone(),
        model,
        sample_rate_hz: SAMPLE_RATE_HZ,
        samples: wav.samples,
    });
    let inference_elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    match result {
        Ok(result) => EvalRecordV1::completed(
            &sample.utterance_id,
            &sample.reference.normalized,
            result.transcript.text,
            result.source_duration_samples,
            inference_elapsed_ms,
        ),
        Err(error) => EvalRecordV1::failed(&sample.utterance_id, "inference", error.to_string()),
    }
}

pub(super) fn load_preflighted_audio(
    manifest_root: &Path,
    sample: &RunnerSampleV1,
) -> std::result::Result<CanonicalWav, EvalRecordV1> {
    let audio_path = manifest_root.join(&sample.audio.relative_path);
    let bytes = match fs::read(&audio_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Err(EvalRecordV1::failed(
                &sample.utterance_id,
                "audio_read",
                format!("{}: {error}", audio_path.display()),
            ));
        }
    };
    let actual_sha256 = format!("{:x}", Sha256::digest(&bytes));
    if actual_sha256 != sample.audio.sha256 {
        return Err(EvalRecordV1::failed(
            &sample.utterance_id,
            "audio_preflight",
            format!(
                "SHA-256 mismatch: expected {}, got {actual_sha256}",
                sample.audio.sha256
            ),
        ));
    }
    let wav = match decode_canonical_pcm16_wav(&bytes) {
        Ok(wav) => wav,
        Err(error) => {
            return Err(EvalRecordV1::failed(
                &sample.utterance_id,
                "audio_preflight",
                error.to_string(),
            ));
        }
    };
    if wav.samples.len() as u64 != sample.audio.duration_samples {
        return Err(EvalRecordV1::failed(
            &sample.utterance_id,
            "audio_preflight",
            format!(
                "duration_samples mismatch: expected {}, got {}",
                sample.audio.duration_samples,
                wav.samples.len()
            ),
        ));
    }
    Ok(wav)
}
