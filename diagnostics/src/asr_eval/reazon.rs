use std::io::Write;
use std::path::Path;

use anyhow::{Result, bail};
use parapper_models::asr::{AsrModel, backend::reazon_ort::ReazonDecodingStrategy};
use parapper_stt_engine::prepare_offline_model_input_audio;

use crate::asr_eval::{
    CachedReazonTranscriber, EvalRecordV1, EvalRunSummary, RunnerManifestV1, records::write_record,
    runner::load_preflighted_audio,
};

/// Runs several `ReazonSpeech` search strategies from one encoder output per
/// utterance.
///
/// This path is deliberately accuracy-only. Every completed JSONL record uses
/// `inference_elapsed_ms = 0.0` because encoder work and predictor cache entries
/// are shared across conditions and cannot produce comparable latency values.
///
/// # Errors
///
/// Returns an error for a strategy/output cardinality mismatch or when any
/// output JSONL cannot be written. Audio, encoder, and decoder failures remain
/// terminal records in every affected condition.
pub fn run_reazon_accuracy_sweep<T: CachedReazonTranscriber + ?Sized>(
    manifest_path: &Path,
    manifest: &RunnerManifestV1,
    transcriber: &mut T,
    strategies: &[ReazonDecodingStrategy],
    outputs: &mut [&mut dyn Write],
) -> Result<Vec<EvalRunSummary>> {
    if strategies.is_empty() || strategies.len() != outputs.len() {
        bail!(
            "Reazon accuracy sweep requires one output per strategy (strategies={}, outputs={})",
            strategies.len(),
            outputs.len()
        );
    }
    let manifest_root = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut summaries = vec![
        EvalRunSummary {
            total: manifest.samples.len(),
            completed: 0,
            failed: 0,
        };
        strategies.len()
    ];

    for sample in &manifest.samples {
        let wav = match load_preflighted_audio(manifest_root, sample) {
            Ok(wav) => wav,
            Err(record) => {
                for (output, summary) in outputs.iter_mut().zip(&mut summaries) {
                    write_record(*output, &record)?;
                    summary.failed += 1;
                }
                continue;
            }
        };
        let model_input =
            prepare_offline_model_input_audio(AsrModel::ReazonSpeechK2V2, &wav.samples);
        let encoded = match transcriber.encode(model_input.as_ref()) {
            Ok(encoded) => encoded,
            Err(error) => {
                let record =
                    EvalRecordV1::failed(&sample.utterance_id, "encoder", error.to_string());
                for (output, summary) in outputs.iter_mut().zip(&mut summaries) {
                    write_record(*output, &record)?;
                    summary.failed += 1;
                }
                continue;
            }
        };

        for ((strategy, output), summary) in strategies
            .iter()
            .zip(outputs.iter_mut())
            .zip(&mut summaries)
        {
            let record = match transcriber.decode_encoded(&encoded, *strategy) {
                Ok(transcript) => EvalRecordV1::completed(
                    &sample.utterance_id,
                    &sample.reference.normalized,
                    transcript.text,
                    wav.samples.len() as u64,
                    0.0,
                ),
                Err(error) => {
                    EvalRecordV1::failed(&sample.utterance_id, "decoder", error.to_string())
                }
            };
            write_record(*output, &record)?;
            match record {
                EvalRecordV1::Completed { .. } => summary.completed += 1,
                EvalRecordV1::Failed { .. } => summary.failed += 1,
            }
        }
    }

    Ok(summaries)
}
