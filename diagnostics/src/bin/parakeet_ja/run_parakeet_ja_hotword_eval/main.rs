mod args;
mod fixture;
mod output;

#[cfg(test)]
mod tests;

use std::{collections::HashMap, fs, io::Write, path::Path, time::Instant};

use anyhow::{Context, Result, bail};
use parapper_diagnostics::asr_eval::{
    FusedTdtDagConfig, FusedTdtDurationExpansion, HybridParakeetJaOrtEngine,
    ParakeetJaDecodingStrategy, RunnerManifestV1, ctc_gate_hotword_paths,
    decode_canonical_pcm16_wav, select_ctc_anchor_candidate,
};
use parapper_models::asr::{
    AsrModel, backend::JapaneseStaticEmbeddingModel, decoder::hotword::HotwordContextGraph,
};
use parapper_stt_engine::prepare_offline_model_input_audio;
use sha2::{Digest, Sha256};

use args::{Args, CandidatePolicy, USAGE};
use fixture::{HotwordFixture, build_hotword_paths};
use output::{create_outputs, write_all_failed, write_condition_failed, write_result};

const MODEL: AsrModel = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;

fn main() -> Result<()> {
    let Some(args) = Args::parse(std::env::args().skip(1))? else {
        println!("{USAGE}");
        return Ok(());
    };
    run(&args)
}

#[allow(
    clippy::too_many_lines,
    reason = "manifest preflight, shared encoding, and the diagnostic matrix stay auditable together"
)]
fn run(args: &Args) -> Result<()> {
    let manifest_bytes = fs::read(&args.manifest)
        .with_context(|| format!("failed to read {}", args.manifest.display()))?;
    let manifest = RunnerManifestV1::parse(&manifest_bytes)
        .with_context(|| format!("failed to preflight {}", args.manifest.display()))?;
    if manifest.split_id != args.split_id {
        bail!(
            "split ID mismatch: CLI requested {:?}, manifest contains {:?}",
            args.split_id,
            manifest.split_id
        );
    }
    let fixture: HotwordFixture = serde_json::from_slice(
        &fs::read(&args.hotword_config)
            .with_context(|| format!("failed to read {}", args.hotword_config.display()))?,
    )
    .with_context(|| format!("failed to parse {}", args.hotword_config.display()))?;
    if fixture.version != 1 {
        bail!("unsupported hotword fixture version {}", fixture.version);
    }
    let corpus = fixture
        .corpora
        .get(&args.corpus)
        .with_context(|| format!("hotword fixture has no corpus {:?}", args.corpus))?;
    let path_sets = args
        .path_sets
        .iter()
        .copied()
        .map(|path_set| Ok((path_set, build_hotword_paths(corpus, path_set)?)))
        .collect::<Result<Vec<_>>>()?;
    if path_sets.iter().any(|(_, paths)| paths.is_empty()) || corpus.oracle_by_utterance.is_empty()
    {
        bail!("hotword corpus must contain fixed and oracle entries");
    }
    if !args.ort_dylib.is_file() {
        bail!(
            "ONNX Runtime library does not exist: {}",
            args.ort_dylib.display()
        );
    }
    fs::create_dir_all(&args.output_dir)
        .with_context(|| format!("failed to create {}", args.output_dir.display()))?;
    let mut outputs = create_outputs(args, &path_sets)?;

    // SAFETY: this diagnostic is single-threaded and has not called ORT yet.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", &args.ort_dylib) };
    let mut engine = HybridParakeetJaOrtEngine::new(
        &args.fused_model_dir,
        args.encoder_threads,
        args.decoder_threads,
        ParakeetJaDecodingStrategy::TdtVariableDag(dag_config(1)),
    )?;
    let static_embedding = args
        .static_embedding_dir
        .as_deref()
        .map(JapaneseStaticEmbeddingModel::load)
        .transpose()?;
    let needs_ctc = args.ctc_gate_thresholds.is_some()
        || args.static_weights.iter().any(|&weight| weight > 0.0);
    let root = args.manifest.parent().unwrap_or_else(|| Path::new("."));
    let selected = manifest
        .samples
        .iter()
        .filter(|sample| {
            !args.target_only
                || corpus
                    .oracle_by_utterance
                    .contains_key(&sample.utterance_id)
        })
        .take(args.limit.unwrap_or(usize::MAX))
        .collect::<Vec<_>>();
    if selected.is_empty() {
        bail!("no manifest samples matched the requested hotword evaluation");
    }

    for sample in &selected {
        let wav = match load_audio(root, sample) {
            Ok(wav) => wav,
            Err(error) => {
                write_all_failed(&mut outputs, &sample.utterance_id, "audio", &error)?;
                continue;
            }
        };
        let model_input = prepare_offline_model_input_audio(MODEL, &wav);
        let encoder_started = Instant::now();
        let encoded = match engine.encode(model_input.as_ref()) {
            Ok(encoded) => encoded,
            Err(error) => {
                write_all_failed(&mut outputs, &sample.utterance_id, "encoder", &error)?;
                continue;
            }
        };
        let encoder_elapsed_ms = encoder_started.elapsed().as_secs_f64() * 1_000.0;
        let ctc_started = Instant::now();
        let ctc_output = if needs_ctc {
            match engine.ctc_output(&encoded) {
                Ok(output) => Some(output),
                Err(error) => {
                    write_all_failed(&mut outputs, &sample.utterance_id, "ctc", &error)?;
                    continue;
                }
            }
        } else {
            None
        };
        let anchor_embedding = if args.static_weights.iter().any(|&weight| weight > 0.0) {
            let transcript = match engine.decode_ctc_output(
                ctc_output
                    .as_ref()
                    .expect("static reranking requested CTC output"),
            ) {
                Ok(transcript) => transcript,
                Err(error) => {
                    write_all_failed(&mut outputs, &sample.utterance_id, "ctc", &error)?;
                    continue;
                }
            };
            let model = static_embedding
                .as_ref()
                .expect("positive static weight validated embedding model");
            match model.sentence_embedding(&transcript.text) {
                Ok(embedding) => Some(embedding),
                Err(error) => {
                    write_all_failed(&mut outputs, &sample.utterance_id, "static", &error)?;
                    continue;
                }
            }
        } else {
            None
        };
        let shared_elapsed_ms = encoder_elapsed_ms
            + if needs_ctc {
                ctc_started.elapsed().as_secs_f64() * 1_000.0
            } else {
                0.0
            };

        for condition in &mut outputs {
            let decoder_started = Instant::now();
            let config = dag_config(condition.beam_size);
            let active_paths = if let Some(threshold) = condition.gate_threshold {
                ctc_gate_hotword_paths(
                    ctc_output.as_ref().expect("CTC gate requested CTC output"),
                    &condition.paths,
                    threshold,
                    args.ctc_max_gap_frames,
                )
            } else {
                Ok(condition.paths.clone())
            };
            let active_paths = match active_paths {
                Ok(paths) => paths,
                Err(error) => {
                    write_condition_failed(condition, &sample.utterance_id, "ctc_gate", &error)?;
                    continue;
                }
            };
            let retained_entries = active_paths
                .iter()
                .map(|path| path.entry_id)
                .collect::<std::collections::HashSet<_>>()
                .len();
            condition.retained_entries_total += retained_entries;
            condition.zero_entry_utterances += usize::from(retained_entries == 0);
            let hotwords = match HotwordContextGraph::from_token_paths_with_phrase_multiplier(
                active_paths,
                condition.multiplier,
            ) {
                Ok(graph) => graph,
                Err(error) => {
                    write_condition_failed(condition, &sample.utterance_id, "hotword", &error)?;
                    continue;
                }
            };
            let candidates = match engine.decode_encoded_tdt_dag_hotword_candidates(
                &encoded,
                config,
                &hotwords,
                condition.candidate_policy.decoder_policy(),
            ) {
                Ok(candidates) => candidates,
                Err(error) => {
                    write_condition_failed(condition, &sample.utterance_id, "decoder", &error)?;
                    continue;
                }
            };
            let acoustic_scores = candidates
                .iter()
                .map(|candidate| candidate.acoustic_score)
                .collect::<Vec<_>>();
            let decoder_elapsed_ms =
                shared_elapsed_ms + decoder_started.elapsed().as_secs_f64() * 1_000.0;
            let static_started = Instant::now();
            let similarities = if condition
                .writers
                .iter()
                .any(|output| output.static_weight > 0.0)
            {
                let model = static_embedding
                    .as_ref()
                    .expect("positive static weight validated embedding model");
                let anchor = anchor_embedding
                    .as_ref()
                    .expect("positive static weight requested CTC anchor");
                let values = candidates
                    .iter()
                    .map(|candidate| {
                        let embedding = model.sentence_embedding(&candidate.transcript.text)?;
                        JapaneseStaticEmbeddingModel::cosine_similarity(anchor, &embedding)
                    })
                    .collect::<Result<Vec<_>>>();
                match values {
                    Ok(values) => Some(values),
                    Err(error) => {
                        write_condition_failed(condition, &sample.utterance_id, "static", &error)?;
                        continue;
                    }
                }
            } else {
                None
            };
            let static_elapsed_ms = static_started.elapsed().as_secs_f64() * 1_000.0;
            for output in &mut condition.writers {
                let selected = if output.static_weight == 0.0 {
                    Ok(0)
                } else {
                    select_ctc_anchor_candidate(
                        &acoustic_scores,
                        similarities
                            .as_ref()
                            .expect("positive static weight computed similarities"),
                        output.static_weight,
                    )
                };
                let result = selected.and_then(|index| {
                    candidates
                        .get(index)
                        .map(|candidate| candidate.transcript.clone())
                        .ok_or_else(|| anyhow::anyhow!("static reranker selected no candidate"))
                });
                write_result(
                    &mut output.writer,
                    sample,
                    wav.len() as u64,
                    decoder_elapsed_ms
                        + if output.static_weight > 0.0 {
                            static_elapsed_ms
                        } else {
                            0.0
                        },
                    result,
                )?;
            }
        }
    }
    for condition in &mut outputs {
        for output in &mut condition.writers {
            output.writer.flush()?;
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "schema_version": 1,
            "split_id": manifest.split_id,
            "corpus": args.corpus,
            "beam_sizes": args.beam_sizes,
            "phrase_multipliers": args.multipliers,
            "path_sets": args.path_sets.iter().map(|path_set| path_set.label()).collect::<Vec<_>>(),
            "candidate_policy": args.candidate_policy.label(),
            "acoustic_top_k": match args.candidate_policy {
                CandidatePolicy::InjectedAll => None,
                CandidatePolicy::DirectPreTopK { acoustic_top_k } => Some(acoustic_top_k),
            },
            "ctc_gate_thresholds": args.ctc_gate_thresholds,
            "ctc_max_gap_frames": args.ctc_max_gap_frames,
            "static_embedding_dir": args.static_embedding_dir,
            "static_weights": args.static_weights,
            "duration_expansion": "argmax",
            "target_only": args.target_only,
            "limit": args.limit,
            "selected_samples": selected.len(),
            "fixed_hotwords": corpus.fixed_hotwords.len(),
            "token_paths": path_sets.iter().map(|(path_set, paths)| (path_set.label(), paths.len())).collect::<HashMap<_, _>>(),
            "encoder_threads": args.encoder_threads,
            "decoder_threads": args.decoder_threads,
            "gate_retention": outputs.iter().map(|condition| serde_json::json!({
                "beam_size": condition.beam_size,
                "multiplier": condition.multiplier,
                "threshold": condition.gate_threshold,
                "retained_entries_total": condition.retained_entries_total,
                "zero_entry_utterances": condition.zero_entry_utterances,
            })).collect::<Vec<_>>(),
            "timing_scope": if needs_ctc {
                "shared_encoder_ctc_elapsed_plus_condition_decoder_and_rerank_elapsed"
            } else {
                "shared_encoder_elapsed_plus_condition_decoder_elapsed"
            },
            "encoder_runs_per_utterance": 1,
            "ctc_runs_per_utterance": usize::from(needs_ctc),
        })
    );
    Ok(())
}

fn dag_config(beam_size: usize) -> FusedTdtDagConfig {
    FusedTdtDagConfig {
        beam_size,
        max_symbols_per_step: 10,
        duration_expansion: FusedTdtDurationExpansion::Argmax,
    }
}

fn load_audio(
    root: &Path,
    sample: &parapper_diagnostics::asr_eval::RunnerSampleV1,
) -> Result<Vec<f32>> {
    let path = root.join(&sample.audio.relative_path);
    let bytes = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
    let hash = format!("{:x}", Sha256::digest(&bytes));
    if hash != sample.audio.sha256 {
        bail!("SHA-256 mismatch for {}", path.display());
    }
    let wav = decode_canonical_pcm16_wav(&bytes)?;
    if wav.samples.len() as u64 != sample.audio.duration_samples {
        bail!("duration mismatch for {}", path.display());
    }
    Ok(wav.samples)
}
