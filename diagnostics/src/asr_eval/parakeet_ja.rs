use std::io::Write;
use std::path::Path;

use anyhow::{Result, bail};
use parapper_models::asr::AsrModel;
use parapper_stt_engine::prepare_offline_model_input_audio;

use super::{
    CachedParakeetJaTranscriber, EvalRecordV1, EvalRunSummary, ParakeetJaDecodingStrategy,
    RunnerManifestV1, records::write_record, runner::load_preflighted_audio,
};

/// Runs the CTC and TDT heads from one shared Japanese Parakeet encoder output.
///
/// This path is accuracy-only: its completed records use zero elapsed time
/// because the encoder is intentionally shared. End-to-end latency must be
/// measured by running each configured branch through [`super::run_manifest`].
///
/// # Errors
///
/// Returns an error for a strategy/output cardinality mismatch or an output
/// write failure. Per-sample audio and inference errors remain terminal JSONL
/// records for every affected branch.
pub fn run_parakeet_ja_accuracy_sweep<T: CachedParakeetJaTranscriber + ?Sized>(
    manifest_path: &Path,
    manifest: &RunnerManifestV1,
    transcriber: &mut T,
    strategies: &[ParakeetJaDecodingStrategy],
    outputs: &mut [&mut dyn Write],
) -> Result<Vec<EvalRunSummary>> {
    if strategies.is_empty() || strategies.len() != outputs.len() {
        bail!(
            "Parakeet ja accuracy sweep requires one output per strategy (strategies={}, outputs={})",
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
    let model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;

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
        let model_input = prepare_offline_model_input_audio(model, &wav.samples);
        let encoded = match transcriber.encode_parakeet_ja(model_input.as_ref()) {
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
            let record = match transcriber.decode_parakeet_ja(&encoded, *strategy) {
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
