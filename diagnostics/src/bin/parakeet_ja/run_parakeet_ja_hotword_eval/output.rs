use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result};
use parapper_diagnostics::asr_eval::EvalRecordV1;
use parapper_models::asr::{AsrTranscript, decoder::hotword::HotwordTokenPath};

use super::args::{Args, CandidatePolicy, PathSet};

pub(super) struct ConditionOutput {
    pub(super) beam_size: usize,
    pub(super) paths: Vec<HotwordTokenPath>,
    pub(super) multiplier: f32,
    pub(super) gate_threshold: Option<f32>,
    pub(super) candidate_policy: CandidatePolicy,
    pub(super) writers: Vec<RerankOutput>,
    pub(super) retained_entries_total: usize,
    pub(super) zero_entry_utterances: usize,
}

pub(super) struct RerankOutput {
    pub(super) static_weight: f32,
    pub(super) writer: BufWriter<File>,
}

pub(super) fn create_outputs(
    args: &Args,
    path_sets: &[(PathSet, Vec<HotwordTokenPath>)],
) -> Result<Vec<ConditionOutput>> {
    let mut outputs = Vec::new();
    let thresholds = args.ctc_gate_thresholds.as_deref().map_or_else(
        || vec![None],
        |values| values.iter().copied().map(Some).collect(),
    );
    for (path_set, paths) in path_sets {
        for &beam_size in &args.beam_sizes {
            for &multiplier in &args.multipliers {
                for &gate_threshold in &thresholds {
                    let multiplier_label = float_label(multiplier);
                    let policy_suffix = args.candidate_policy.output_suffix();
                    let gate_suffix = gate_threshold.map_or_else(String::new, |threshold| {
                        format!(
                            "-ctcgate-{}-gap{}",
                            float_label(threshold),
                            args.ctc_max_gap_frames,
                        )
                    });
                    let mut writers = Vec::new();
                    for &static_weight in &args.static_weights {
                        let static_suffix = if static_weight == 0.0 {
                            String::new()
                        } else {
                            format!("-ctcanchor-staticw{}", float_label(static_weight))
                        };
                        let output = args.output_dir.join(format!(
                            "parakeet-tdt-fp32-dag-argmax-beam{beam_size}{policy_suffix}-hotword-paths-{}-x{multiplier_label}{gate_suffix}{static_suffix}.jsonl",
                            path_set.label()
                        ));
                        writers.push(RerankOutput {
                            static_weight,
                            writer: create_new(&output)?,
                        });
                    }
                    outputs.push(ConditionOutput {
                        beam_size,
                        paths: paths.clone(),
                        multiplier,
                        gate_threshold,
                        candidate_policy: args.candidate_policy,
                        writers,
                        retained_entries_total: 0,
                        zero_entry_utterances: 0,
                    });
                }
            }
        }
    }
    Ok(outputs)
}

fn float_label(value: f32) -> String {
    value.to_string().replace('-', "m").replace('.', "p")
}

fn create_new(path: &Path) -> Result<BufWriter<File>> {
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map(BufWriter::new)
        .with_context(|| format!("failed to create {}", path.display()))
}

pub(super) fn write_result(
    writer: &mut BufWriter<File>,
    sample: &parapper_diagnostics::asr_eval::RunnerSampleV1,
    duration_samples: u64,
    inference_elapsed_ms: f64,
    result: Result<AsrTranscript>,
) -> Result<()> {
    let record = match result {
        Ok(transcript) => EvalRecordV1::completed(
            &sample.utterance_id,
            &sample.reference.normalized,
            transcript.text,
            duration_samples,
            inference_elapsed_ms,
        ),
        Err(error) => EvalRecordV1::failed(&sample.utterance_id, "decoder", error.to_string()),
    };
    serde_json::to_writer(&mut *writer, &record)?;
    writer.write_all(b"\n")?;
    Ok(())
}

pub(super) fn write_all_failed(
    outputs: &mut [ConditionOutput],
    utterance_id: &str,
    stage: &str,
    error: &anyhow::Error,
) -> Result<()> {
    let record = EvalRecordV1::failed(utterance_id, stage, error.to_string());
    for condition in outputs {
        for output in &mut condition.writers {
            serde_json::to_writer(&mut output.writer, &record)?;
            output.writer.write_all(b"\n")?;
        }
    }
    Ok(())
}

pub(super) fn write_condition_failed(
    condition: &mut ConditionOutput,
    utterance_id: &str,
    stage: &str,
    error: &anyhow::Error,
) -> Result<()> {
    let record = EvalRecordV1::failed(utterance_id, stage, error.to_string());
    for output in &mut condition.writers {
        serde_json::to_writer(&mut output.writer, &record)?;
        output.writer.write_all(b"\n")?;
    }
    Ok(())
}
