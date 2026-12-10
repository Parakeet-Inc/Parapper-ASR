use super::contract::{
    BLANK_ID, TransducerContract, kanaria_contract, load_tokens, reazon_contract, validate_contract,
};

use std::{collections::HashMap, fs, path::Path};

use anyhow::{Context, Result, anyhow, bail};
use protobuf::Message;

use crate::asr::backend::onnx_proto::onnx::ModelProto;
use ort::{
    editor::{Graph, Model, Node, ONNX_DOMAIN, Opset},
    operator::Attribute,
    session::{HasSelectedOutputs, OutputSelector, RunOptions, Session, builder::SessionBuilder},
    value::{Outlet, Shape, SymbolicDimensions, Tensor, TensorElementType, ValueType},
};

use crate::asr::contracts::KANARIA;
use crate::decoder::{
    hotword::{HotwordContextGraph, HotwordEntry, HotwordTokenPath},
    reazon,
    reazon_hotword::{
        DEFAULT_HOTWORD_PHRASE_MULTIPLIER, FRAME_SHIFT_MS, tokenize_reazon_hotword_entries,
        transcript_from_tokens_with_hotwords,
    },
    rnnt::modified_beam_search_stateless_with_hotwords_and_search_options,
};
use crate::{
    AsrEngine, AsrModel, AsrPrecision, AsrTranscript,
    decoder::rnnt::{
        StatelessRnntBeamConfig, StatelessRnntCompactScores, StatelessRnntGreedy,
        StatelessRnntHypothesis, StatelessRnntLengthNormalization, StatelessRnntNetwork,
        StatelessRnntPruning, StatelessRnntScoreNormalization, StatelessRnntSearchProfile,
        StatelessRnntTopTokenAlgorithm,
        modified_beam_search_stateless_profiled_with_search_options,
        modified_beam_search_stateless_with_config_and_search_options, unique_context_layout,
    },
    frontend::KaldiFbankFrontend,
    init_onnx_runtime,
};

use crate::asr::backend::reazon_rerank::{
    EvidenceSeed, STATIC_EMBEDDING_DIR_NAME, StaticEmbeddingModel, select_one_splice_candidate,
};
use crate::asr::backend::{
    ReazonBeamAblation, ReazonBeamPruning, ReazonInitialContext, ReazonNetworkBatching,
};

const ENCODER_DIM: usize = KANARIA.projection_width;
const MEL_BINS: usize = KANARIA.feature_bins;
/// One encoder frame of every k2 stateless-transducer export this backend
/// loads (40 ms, 25 Hz).
const FRAME_SECONDS: f32 = FRAME_SHIFT_MS as f32 / 1_000.0;
const RAW_JOINER_OUTPUT: &str = KANARIA.joiner_output;
const LOG_PROBABILITY_JOINER_OUTPUT: &str = "log_probability";
const TOP_K_VALUES_OUTPUT: &str = "top_k_values";
const TOP_K_INDICES_OUTPUT: &str = "top_k_indices";
const TOP_K_COUNT_INPUT: &str = "top_k_count";
const REQUESTED_TOKEN_IDS_INPUT: &str = "requested_token_ids";
const REQUESTED_SCORES_OUTPUT: &str = "requested_scores";

/// What the decoders need to know about the loaded export at every step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TransducerDims {
    label: &'static str,
    vocab_size: usize,
    initial_context: [i64; 2],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReazonDecodingStrategy {
    #[default]
    Greedy,
    ModifiedBeam {
        beam_size: usize,
    },
    OneSpliceRerank {
        beam_size: usize,
        retained_candidates: usize,
    },
    ModifiedBeamAblation {
        config: ReazonBeamAblation,
    },
}

/// Encoder output that can be decoded repeatedly with different `ReazonSpeech`
/// search strategies.
///
/// Values are kept private so callers cannot construct an output whose frame
/// count disagrees with the pinned encoder dimension.
#[derive(Debug, Clone)]
pub struct ReazonEncodedAudio {
    values: Vec<f32>,
    frames: usize,
}

/// One full-prefix seed for product one-splice reranking.
#[derive(Debug, Clone, PartialEq)]
struct ReazonNBestCandidate {
    raw_score: f32,
    token_ids: Vec<usize>,
    timestamps: Vec<f32>,
}

#[derive(Default)]
pub(super) struct PredictorCache {
    outputs: HashMap<[i64; 2], Vec<f32>>,
}

impl PredictorCache {
    pub(super) fn get_or_try_insert_with<F>(
        &mut self,
        context: [i64; 2],
        mut compute: F,
    ) -> Result<&[f32]>
    where
        F: FnMut([i64; 2]) -> Result<Vec<f32>>,
    {
        match self.outputs.entry(context) {
            std::collections::hash_map::Entry::Occupied(entry) => Ok(entry.into_mut()),
            std::collections::hash_map::Entry::Vacant(entry) => Ok(entry.insert(compute(context)?)),
        }
    }
}

pub struct ReazonSpeechOrtAsrEngine {
    contract: TransducerContract,
    dims: TransducerDims,
    unknown_id: usize,
    encoder: Session,
    decoder: Session,
    joiner: Session,
    frontend: KaldiFbankFrontend,
    encoder_run_options: RunOptions<HasSelectedOutputs>,
    tokens: Vec<String>,
    decoding: ReazonDecodingStrategy,
    predictor_cache: PredictorCache,
    joiner_output_name: &'static str,
    joiner_run_options: RunOptions<HasSelectedOutputs>,
    compact_joiner_run_options: Option<RunOptions<HasSelectedOutputs>>,
    static_embedding: Option<StaticEmbeddingModel>,
    hotwords: Vec<HotwordEntry>,
}

impl ReazonSpeechOrtAsrEngine {
    /// Loads the pinned `ReazonSpeech` K2 V2 export.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported model configuration, missing or invalid model
    /// artifacts, or an ONNX Runtime session initialization failure.
    pub fn new(
        model_dir: &Path,
        model: AsrModel,
        precision: AsrPrecision,
        num_threads: i32,
    ) -> Result<Self> {
        Self::new_with_decoding(
            model_dir,
            model,
            precision,
            num_threads,
            ReazonDecodingStrategy::Greedy,
        )
    }

    /// Loads the pinned `ReazonSpeech` K2 V2 export with an explicit decoder.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid beam size, unsupported model
    /// configuration, invalid artifacts, or ONNX Runtime initialization
    /// failure.
    pub fn new_with_decoding(
        model_dir: &Path,
        model: AsrModel,
        precision: AsrPrecision,
        num_threads: i32,
        decoding: ReazonDecodingStrategy,
    ) -> Result<Self> {
        Self::new_with_decoding_and_hotwords(
            model_dir,
            model,
            precision,
            num_threads,
            decoding,
            &[],
        )
    }

    /// Loads `ReazonSpeech` with engine-owned hotwords. Hotwords are applied by
    /// the production `recognize()` path. One-splice decoding is intentionally
    /// kept as an explicit future integration: hotword decoding currently uses
    /// the configured beam width. In one-splice mode the hotword-biased seeds
    /// are passed through the existing static-embedding reranker before the
    /// surface replacement step.
    ///
    /// # Errors
    ///
    /// Returns an error when model loading, hotword validation, or ONNX Runtime
    /// session initialization fails.
    pub fn new_with_decoding_and_hotwords(
        model_dir: &Path,
        model: AsrModel,
        precision: AsrPrecision,
        num_threads: i32,
        decoding: ReazonDecodingStrategy,
        hotwords: &[HotwordEntry],
    ) -> Result<Self> {
        let contract = match model {
            AsrModel::ReazonSpeechK2V2 => reazon_contract(precision),
            AsrModel::KanariaJaLocal => {
                if precision != AsrPrecision::Int8Float32 {
                    bail!("Kanaria requires an int8 encoder and fp32 decoder and joiner");
                }
                if matches!(decoding, ReazonDecodingStrategy::OneSpliceRerank { .. }) {
                    bail!("Kanaria supports modified beam search without reranking");
                }
                kanaria_contract()
            }
            _ => bail!("the K2 transducer backend does not support {model:?}"),
        };
        Self::load(model_dir, contract, num_threads, decoding, hotwords)
    }

    /// Loads any export that satisfies `contract` with engine-owned hotwords.
    ///
    /// # Errors
    ///
    /// Returns an error when an artifact is missing or violates the contract,
    /// hotword validation fails, or an ONNX Runtime session cannot be created.
    #[allow(
        clippy::too_many_lines,
        reason = "sessions, token table, joiner extension and run options are validated together"
    )]
    fn load(
        model_dir: &Path,
        contract: TransducerContract,
        num_threads: i32,
        decoding: ReazonDecodingStrategy,
        hotwords: &[HotwordEntry],
    ) -> Result<Self> {
        let label = contract.label;
        validate_decoding_strategy(decoding, label)?;
        let threads = usize::try_from(num_threads)
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| anyhow!("ASR thread count must be greater than zero"))?;
        init_onnx_runtime();
        let encoder = load_session(
            &model_dir.join(contract.encoder_file),
            threads,
            &format!("{label} encoder"),
        )?;
        let decoder = load_session(
            &model_dir.join(contract.decoder_file),
            1,
            &format!("{label} decoder"),
        )?;
        let token_table = load_tokens(&model_dir.join(contract.tokens_file), contract)?;
        let dims = TransducerDims {
            label,
            vocab_size: token_table.tokens.len(),
            initial_context: contract.initial_context,
        };
        let joiner_path = model_dir.join(contract.joiner_file);
        let joiner_label = format!("{label} joiner");
        let append_log_softmax = !matches!(decoding, ReazonDecodingStrategy::Greedy);
        let compact_output = matches!(
            decoding,
            ReazonDecodingStrategy::ModifiedBeam { .. }
                | ReazonDecodingStrategy::OneSpliceRerank { .. }
        );
        let (joiner, joiner_output_name) = if append_log_softmax {
            (
                load_joiner_with_log_softmax(
                    &joiner_path,
                    1,
                    &joiner_label,
                    compact_output,
                    dims.vocab_size,
                )?,
                LOG_PROBABILITY_JOINER_OUTPUT,
            )
        } else {
            (
                load_session(&joiner_path, 1, &joiner_label)?,
                RAW_JOINER_OUTPUT,
            )
        };
        // `ort` rc.12 snapshots I/O metadata before an editable session is
        // finalized, so an in-memory extension still reports the original
        // output here. Inference explicitly selects the actual updated output.
        let reported_joiner_output = if append_log_softmax {
            RAW_JOINER_OUTPUT
        } else {
            joiner_output_name
        };
        validate_contract(
            &encoder,
            &decoder,
            &joiner,
            reported_joiner_output,
            contract,
            dims.vocab_size,
        )?;
        let encoder_run_options = RunOptions::new()
            .map_err(|error| anyhow!("failed to create {label} encoder run options: {error}"))?
            .with_outputs(
                OutputSelector::no_default()
                    .with(KANARIA.encoder_output)
                    .with(KANARIA.encoder_length_output),
            );
        let joiner_run_options = RunOptions::new()
            .map_err(|error| anyhow!("failed to create {label} joiner run options: {error}"))?
            .with_outputs(OutputSelector::no_default().with(joiner_output_name));
        let compact_joiner_run_options = compact_output
            .then(|| {
                RunOptions::new()
                    .map(|options| {
                        options.with_outputs(
                            OutputSelector::no_default()
                                .with(TOP_K_VALUES_OUTPUT)
                                .with(TOP_K_INDICES_OUTPUT)
                                .with(REQUESTED_SCORES_OUTPUT),
                        )
                    })
                    .map_err(|error| {
                        anyhow!("failed to create {label} compact joiner options: {error}")
                    })
            })
            .transpose()?;
        let static_embedding = matches!(decoding, ReazonDecodingStrategy::OneSpliceRerank { .. })
            .then(|| StaticEmbeddingModel::load(&model_dir.join(STATIC_EMBEDDING_DIR_NAME)))
            .transpose()?;
        Ok(Self {
            contract,
            dims,
            unknown_id: token_table.unknown_id,
            encoder,
            decoder,
            joiner,
            frontend: KaldiFbankFrontend::new(),
            encoder_run_options,
            tokens: token_table.tokens,
            decoding,
            predictor_cache: PredictorCache::default(),
            joiner_output_name,
            joiner_run_options,
            compact_joiner_run_options,
            static_embedding,
            hotwords: hotwords.to_vec(),
        })
    }

    /// Runs the frontend and encoder once so the output can be shared by
    /// several decoder strategies.
    ///
    /// # Errors
    ///
    /// Returns an error when feature extraction or encoder inference fails, or
    /// when the pinned encoder output contract has changed.
    pub fn encode(&mut self, samples: &[f32]) -> Result<ReazonEncodedAudio> {
        let label = self.contract.label;
        let features = self.frontend.process(samples)?;
        if features.frames == 0 {
            return Ok(ReazonEncodedAudio {
                values: Vec::new(),
                frames: 0,
            });
        }
        let signal = Tensor::from_array((
            vec![1_i64, features.frames as i64, MEL_BINS as i64],
            features.values,
        ))?;
        let length = Tensor::from_array((vec![1_i64], vec![features.frames as i64]))?;
        let outputs = self.encoder.run_with_options(
            ort::inputs![KANARIA.feature_input => signal, KANARIA.feature_length_input => length],
            &self.encoder_run_options,
        )?;
        let (shape, encoded) = outputs
            .get(KANARIA.encoder_output)
            .ok_or_else(|| anyhow!("{label} encoder did not return encoder_out"))?
            .try_extract_tensor::<f32>()?;
        if shape.len() != 3 || shape[0] != 1 || shape[2] != ENCODER_DIM as i64 {
            bail!("unexpected {label} encoder shape: {shape:?}");
        }
        let all_frames =
            usize::try_from(shape[1]).with_context(|| format!("invalid {label} output frames"))?;
        let frames = outputs
            .get(KANARIA.encoder_length_output)
            .ok_or_else(|| anyhow!("{label} encoder did not return lengths"))?
            .try_extract_tensor::<i64>()?
            .1
            .first()
            .copied()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| anyhow!("invalid {label} encoded length"))?;
        if frames > all_frames {
            bail!("{label} encoded length exceeds output");
        }
        let values = encoded.to_vec();
        drop(outputs);
        Ok(ReazonEncodedAudio { values, frames })
    }

    /// Decodes a previously encoded utterance without running the frontend or
    /// encoder again.
    ///
    /// Predictor outputs are cached by the two-token stateless context for the
    /// lifetime of this engine and therefore shared across utterances and beam
    /// widths when cached-unique batching is selected.
    ///
    /// # Errors
    ///
    /// Returns an error when decoder or joiner inference fails, the requested
    /// beam configuration is invalid, or an ONNX output contract has changed.
    pub fn decode_encoded(
        &mut self,
        encoded: &ReazonEncodedAudio,
        strategy: ReazonDecodingStrategy,
    ) -> Result<AsrTranscript> {
        if !self.hotwords.is_empty() {
            if let ReazonDecodingStrategy::OneSpliceRerank {
                beam_size,
                retained_candidates,
            } = strategy
            {
                let paths = self.tokenize_hotword_entries(&self.hotwords)?;
                let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
                    paths,
                    DEFAULT_HOTWORD_PHRASE_MULTIPLIER,
                )?;
                return self.decode_one_splice_reranked_with_hotwords(
                    encoded,
                    beam_size,
                    retained_candidates,
                    Some(&graph),
                );
            }
            let beam_size = match strategy {
                ReazonDecodingStrategy::ModifiedBeam { beam_size }
                | ReazonDecodingStrategy::OneSpliceRerank { beam_size, .. } => beam_size,
                ReazonDecodingStrategy::ModifiedBeamAblation { config } => config.beam_size,
                ReazonDecodingStrategy::Greedy => {
                    bail!(
                        "{} hotwords require a beam decoding strategy",
                        self.dims.label
                    )
                }
            };
            let hotwords = self.hotwords.clone();
            return self.decode_encoded_with_hotword_entries_phrase_multiplier(
                encoded,
                beam_size,
                &hotwords,
                DEFAULT_HOTWORD_PHRASE_MULTIPLIER,
            );
        }
        self.decode_encoded_internal(encoded, strategy, None)
    }

    /// Decodes cached encoder output with per-token context bias for hotwords.
    ///
    /// The configured strings are converted with the pinned `ReazonSpeech`
    /// character token table. Unknown characters are rejected rather than
    /// silently becoming `<unk>`. This method requires an engine constructed
    /// with a beam strategy so the compact LogSoftmax/TopK/Gather outputs are
    /// available.
    ///
    /// # Errors
    ///
    /// Returns an error for a zero beam, an empty or out-of-vocabulary hotword,
    /// an invalid score, a greedy-only joiner session, or inference failure.
    pub fn decode_encoded_with_hotwords(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        hotwords: &[String],
        token_score: f32,
    ) -> Result<AsrTranscript> {
        let entries = hotwords
            .iter()
            .map(|surface| HotwordEntry {
                surface: surface.clone(),
                readings: Vec::new(),
                phrase_score: None,
            })
            .collect::<Vec<_>>();
        self.decode_encoded_with_hotword_entries(encoded, beam_size, &entries, token_score)
    }

    /// Decodes cached encoder output with surface and reading-aware hotwords.
    /// Reading paths are normalized to hiragana and both hiragana and
    /// katakana token paths are added to the context graph. A completed
    /// reading is rewritten to its configured surface after beam search.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid hotwords, unsupported beam configuration,
    /// missing compact joiner outputs, or model inference failure.
    pub fn decode_encoded_with_hotword_entries(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        hotwords: &[HotwordEntry],
        token_score: f32,
    ) -> Result<AsrTranscript> {
        if beam_size == 0 {
            bail!("{} hotword beam size must be positive", self.dims.label);
        }
        if hotwords.is_empty() {
            bail!("{} hotwords must not be empty", self.dims.label);
        }
        let token_paths = self.tokenize_hotword_entries(hotwords)?;
        let graph = HotwordContextGraph::from_token_paths(token_paths, token_score)?;
        self.decode_encoded_with_hotword_graph(encoded, beam_size, &graph)
    }

    /// Decodes cached encoder output while assigning every completed hotword
    /// one phrase-level likelihood multiplier, independent of token length.
    /// The log multiplier is distributed over the known path length while the
    /// prefix is active, then corrected to the exact phrase total at completion.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid hotwords, a non-positive multiplier,
    /// unsupported beam configuration, or model inference failure.
    pub fn decode_encoded_with_hotwords_phrase_multiplier(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        hotwords: &[String],
        phrase_multiplier: f32,
    ) -> Result<AsrTranscript> {
        if beam_size == 0 {
            bail!("{} hotword beam size must be positive", self.dims.label);
        }
        if hotwords.is_empty() {
            bail!("{} hotwords must not be empty", self.dims.label);
        }
        let entries = hotwords
            .iter()
            .map(|surface| HotwordEntry {
                surface: surface.clone(),
                readings: Vec::new(),
                phrase_score: None,
            })
            .collect::<Vec<_>>();
        self.decode_encoded_with_hotword_entries_phrase_multiplier(
            encoded,
            beam_size,
            &entries,
            phrase_multiplier,
        )
    }

    /// Decodes cached encoder output with surface/reading hotwords and one
    /// phrase-level likelihood multiplier per completed path.
    ///
    /// Unlike the string-only wrapper, a neutral multiplier still performs
    /// reading-to-surface rendering when the acoustic result already contains
    /// a registered reading.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid entries, a non-positive multiplier,
    /// unsupported beam configuration, or model inference failure.
    pub fn decode_encoded_with_hotword_entries_phrase_multiplier(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        hotwords: &[HotwordEntry],
        phrase_multiplier: f32,
    ) -> Result<AsrTranscript> {
        if beam_size == 0 {
            bail!("{} hotword beam size must be positive", self.dims.label);
        }
        if hotwords.is_empty() {
            bail!("{} hotwords must not be empty", self.dims.label);
        }
        let token_paths = self.tokenize_hotword_entries(hotwords)?;
        let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
            token_paths,
            phrase_multiplier,
        )?;
        self.decode_encoded_with_hotword_graph(encoded, beam_size, &graph)
    }

    fn decode_encoded_with_hotword_graph(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        graph: &HotwordContextGraph,
    ) -> Result<AsrTranscript> {
        if encoded.frames == 0 {
            return Ok(AsrTranscript::from_text(""));
        }
        let compact_options = self.compact_joiner_run_options.as_ref().ok_or_else(|| {
            anyhow!(
                "{} hotwords require an engine constructed with beam decoding",
                self.dims.label
            )
        })?;
        let mut network = ReazonBeamNetwork {
            dims: self.dims,
            decoder: &mut self.decoder,
            joiner: &mut self.joiner,
            predictor_cache: &mut self.predictor_cache,
            batching: ReazonNetworkBatching::CachedUnique,
            joiner_output_name: self.joiner_output_name,
            joiner_run_options: &self.joiner_run_options,
            compact_joiner_run_options: Some(compact_options),
        };
        let config = reazon::beam_config(beam_size, self.dims.initial_context, true);
        let best = modified_beam_search_stateless_with_hotwords_and_search_options(
            &mut network,
            &encoded.values,
            encoded.frames,
            ENCODER_DIM,
            self.dims.vocab_size,
            BLANK_ID,
            config,
            graph,
            StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
            StatelessRnntScoreNormalization::PrecomputedLogProbabilities,
        )?
        .into_iter()
        .next()
        .ok_or_else(|| {
            anyhow!(
                "{} hotword beam search returned no hypotheses",
                self.dims.label
            )
        })?;
        Ok(reazon::transcript(
            &self.tokens,
            &best.token_ids,
            &best.timestamps,
            Some(graph),
        ))
    }

    fn tokenize_hotword_entries(&self, entries: &[HotwordEntry]) -> Result<Vec<HotwordTokenPath>> {
        let token_ids = self
            .tokens
            .iter()
            .enumerate()
            .map(|(token_id, token)| (token.as_str(), token_id))
            .collect::<HashMap<_, _>>();
        tokenize_reazon_hotword_entries(entries, &token_ids, self.dims.label)
    }

    fn decode_encoded_nbest_with_hotwords(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        search_length_normalization: StatelessRnntLengthNormalization,
        hotwords: Option<&HotwordContextGraph>,
    ) -> Result<Vec<ReazonNBestCandidate>> {
        if beam_size == 0 {
            bail!("{} N-best beam size must be positive", self.dims.label);
        }
        if encoded.frames == 0 {
            return Ok(vec![ReazonNBestCandidate {
                raw_score: 0.0,
                token_ids: Vec::new(),
                timestamps: Vec::new(),
            }]);
        }
        let mut config = ablation_decoder_config(
            ReazonBeamAblation::production(beam_size),
            self.unknown_id,
            self.dims.initial_context,
        );
        config.pruning = StatelessRnntPruning::FullPrefix;
        config.search_length_normalization = search_length_normalization;
        config.final_length_normalization = search_length_normalization;
        let score_normalization = self.default_score_normalization();
        let hypotheses = search_modified_beam(
            self.dims,
            &mut self.decoder,
            &mut self.joiner,
            &mut self.predictor_cache,
            self.joiner_output_name,
            &self.joiner_run_options,
            self.compact_joiner_run_options.as_ref(),
            &encoded.values,
            encoded.frames,
            config,
            ReazonNetworkBatching::CachedUnique,
            score_normalization,
            None,
            hotwords,
        )?;
        Ok(hypotheses
            .into_iter()
            .map(|hypothesis| ReazonNBestCandidate {
                raw_score: hypothesis.score,
                token_ids: hypothesis.token_ids,
                timestamps: hypothesis
                    .timestamps
                    .into_iter()
                    .map(|frame| frame as f32 * FRAME_SECONDS)
                    .collect(),
            })
            .collect())
    }

    /// Decodes one cached encoder output and records search sub-stage timings.
    ///
    /// This diagnostic entry point accepts modified beam search only. The
    /// ordinary decoder remains clock-free.
    ///
    /// # Errors
    ///
    /// Returns an error for greedy decoding, an invalid beam, model inference
    /// failure, or an ONNX output contract change.
    #[cfg(feature = "real-asr-tests")]
    pub fn decode_encoded_with_search_profile(
        &mut self,
        encoded: &ReazonEncodedAudio,
        strategy: ReazonDecodingStrategy,
        profile: &mut StatelessRnntSearchProfile,
    ) -> Result<AsrTranscript> {
        if !matches!(
            strategy,
            ReazonDecodingStrategy::ModifiedBeam { .. }
                | ReazonDecodingStrategy::ModifiedBeamAblation { .. }
        ) {
            bail!(
                "{} search profiling requires modified beam decoding",
                self.dims.label
            );
        }
        // Match production recognize(): predictor entries are shared inside
        // one utterance but never leak into the next measured utterance.
        self.predictor_cache.outputs.clear();
        self.decode_encoded_internal(encoded, strategy, Some(profile))
    }

    fn decode_encoded_internal(
        &mut self,
        encoded: &ReazonEncodedAudio,
        strategy: ReazonDecodingStrategy,
        mut profile: Option<&mut StatelessRnntSearchProfile>,
    ) -> Result<AsrTranscript> {
        if encoded.frames == 0 {
            return Ok(AsrTranscript::from_text(""));
        }
        if let ReazonDecodingStrategy::OneSpliceRerank {
            beam_size,
            retained_candidates,
        } = strategy
        {
            return self.decode_one_splice_reranked(encoded, beam_size, retained_candidates);
        }
        if matches!(
            strategy,
            ReazonDecodingStrategy::ModifiedBeam { beam_size: 0 }
        ) || matches!(
            strategy,
            ReazonDecodingStrategy::ModifiedBeamAblation {
                config: ReazonBeamAblation { beam_size: 0, .. }
            }
        ) {
            bail!("{} beam size must be positive", self.dims.label);
        }
        let score_normalization = self.default_score_normalization();

        let (token_ids, timestamp_frames) = match strategy {
            ReazonDecodingStrategy::Greedy => decode_greedy(
                self.dims,
                &mut self.decoder,
                &mut self.predictor_cache,
                &mut GreedyJoiner {
                    session: &mut self.joiner,
                    output_name: self.joiner_output_name,
                    run_options: &self.joiner_run_options,
                    compact: self.compact_joiner_run_options.is_some(),
                },
                &encoded.values,
                encoded.frames,
            )?,
            ReazonDecodingStrategy::ModifiedBeam { beam_size } => {
                let config = ReazonBeamAblation::production(beam_size);
                decode_modified_beam(
                    self.dims,
                    &mut self.decoder,
                    &mut self.joiner,
                    &mut self.predictor_cache,
                    self.joiner_output_name,
                    &self.joiner_run_options,
                    self.compact_joiner_run_options.as_ref(),
                    &encoded.values,
                    encoded.frames,
                    reazon::beam_config(beam_size, self.dims.initial_context, false),
                    config.network_batching,
                    score_normalization,
                    profile.as_deref_mut(),
                )?
            }
            ReazonDecodingStrategy::ModifiedBeamAblation { config } => decode_modified_beam(
                self.dims,
                &mut self.decoder,
                &mut self.joiner,
                &mut self.predictor_cache,
                self.joiner_output_name,
                &self.joiner_run_options,
                self.compact_joiner_run_options.as_ref(),
                &encoded.values,
                encoded.frames,
                ablation_decoder_config(config, self.unknown_id, self.dims.initial_context),
                config.network_batching,
                score_normalization,
                profile,
            )?,
            ReazonDecodingStrategy::OneSpliceRerank { .. } => {
                unreachable!("one-splice reranking returns before acoustic decoding")
            }
        };
        Ok(reazon::transcript(
            &self.tokens,
            &token_ids,
            &timestamp_frames,
            None,
        ))
    }

    fn decode_one_splice_reranked(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        retained_candidates: usize,
    ) -> Result<AsrTranscript> {
        self.decode_one_splice_reranked_with_hotwords(encoded, beam_size, retained_candidates, None)
    }

    fn decode_one_splice_reranked_with_hotwords(
        &mut self,
        encoded: &ReazonEncodedAudio,
        beam_size: usize,
        retained_candidates: usize,
        hotwords: Option<&HotwordContextGraph>,
    ) -> Result<AsrTranscript> {
        let seeds = self.decode_encoded_nbest_with_hotwords(
            encoded,
            beam_size,
            StatelessRnntLengthNormalization::Raw,
            hotwords,
        )?;
        let evidence = seeds
            .iter()
            .map(|seed| EvidenceSeed {
                raw_score: seed.raw_score,
                token_ids: &seed.token_ids,
            })
            .collect::<Vec<_>>();
        let tokens = &self.tokens;
        let static_embedding = self.static_embedding.as_mut().ok_or_else(|| {
            anyhow!(
                "{} one-splice reranking has no static embedding model",
                self.dims.label
            )
        })?;
        let selection =
            select_one_splice_candidate(&evidence, retained_candidates, |candidate_token_ids| {
                let text = candidate_token_ids
                    .iter()
                    .map(|&id| tokens[id].as_str())
                    .collect::<String>();
                static_embedding.piece_mean(&text)
            })?;
        let token_texts = selection
            .token_ids
            .iter()
            .map(|&id| self.tokens[id].clone())
            .collect::<Vec<_>>();
        let timestamps = selection
            .source_seed
            .and_then(|index| seeds.get(index))
            .map(|seed| seed.timestamps.as_slice());
        if let Some(graph) = hotwords {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "timestamps are generated from bounded nonnegative frame indices"
            )]
            let timestamp_frames = selection
                .source_seed
                .and_then(|index| seeds.get(index))
                .map(|seed| {
                    seed.timestamps
                        .iter()
                        .map(|&timestamp| (timestamp / FRAME_SECONDS).round() as usize)
                        .collect::<Vec<_>>()
                });
            Ok(transcript_from_tokens_with_hotwords(
                &self.tokens,
                &selection.token_ids,
                timestamp_frames.as_deref(),
                graph,
            ))
        } else {
            Ok(AsrTranscript::from_parts(
                token_texts.concat(),
                token_texts,
                timestamps,
                None,
            ))
        }
    }

    fn default_score_normalization(&self) -> StatelessRnntScoreNormalization {
        if self.joiner_output_name == RAW_JOINER_OUTPUT {
            StatelessRnntScoreNormalization::SparseLogNormalizer
        } else {
            StatelessRnntScoreNormalization::PrecomputedLogProbabilities
        }
    }
}

impl AsrEngine for ReazonSpeechOrtAsrEngine {
    fn recognize(&mut self, samples: &[f32]) -> Result<AsrTranscript> {
        self.predictor_cache.outputs.clear();
        let encoded = self.encode(samples)?;
        self.decode_encoded(&encoded, self.decoding)
    }
}

fn validate_decoding_strategy(decoding: ReazonDecodingStrategy, label: &str) -> Result<()> {
    if matches!(
        decoding,
        ReazonDecodingStrategy::ModifiedBeam { beam_size: 0 }
            | ReazonDecodingStrategy::OneSpliceRerank { beam_size: 0, .. }
    ) || matches!(
        decoding,
        ReazonDecodingStrategy::ModifiedBeamAblation {
            config: ReazonBeamAblation { beam_size: 0, .. }
        }
    ) {
        bail!("{label} beam size must be positive");
    }
    if matches!(
        decoding,
        ReazonDecodingStrategy::OneSpliceRerank {
            retained_candidates: 0,
            ..
        }
    ) {
        bail!("{label} one-splice retained width must be positive");
    }
    Ok(())
}

fn ablation_decoder_config(
    config: ReazonBeamAblation,
    unknown_id: usize,
    initial_context: [i64; 2],
) -> StatelessRnntBeamConfig {
    StatelessRnntBeamConfig {
        beam_size: config.beam_size,
        initial_context: match config.initial_context {
            ReazonInitialContext::ModelReference => initial_context,
            ReazonInitialContext::Sherpa => [-1, BLANK_ID as i64],
        },
        additional_non_emitting_id: config.unknown_is_non_emitting.then_some(unknown_id),
        pruning: match config.pruning {
            ReazonBeamPruning::StateDominance => StatelessRnntPruning::StateDominance,
            ReazonBeamPruning::FullPrefix => StatelessRnntPruning::FullPrefix,
            ReazonBeamPruning::Sherpa => StatelessRnntPruning::Sherpa,
        },
        deduplicate_contexts: config.network_batching == ReazonNetworkBatching::CachedUnique,
        search_length_normalization: StatelessRnntLengthNormalization::Raw,
        final_length_normalization: StatelessRnntLengthNormalization::PerToken,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "the diagnostic profile sink is optional while model sessions and dimensions stay explicit"
)]
fn decode_modified_beam(
    dims: TransducerDims,
    decoder: &mut Session,
    joiner: &mut Session,
    predictor_cache: &mut PredictorCache,
    joiner_output_name: &'static str,
    joiner_run_options: &RunOptions<HasSelectedOutputs>,
    compact_joiner_run_options: Option<&RunOptions<HasSelectedOutputs>>,
    encoded: &[f32],
    frames: usize,
    config: StatelessRnntBeamConfig,
    batching: ReazonNetworkBatching,
    score_normalization: StatelessRnntScoreNormalization,
    profile: Option<&mut StatelessRnntSearchProfile>,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let search_results = search_modified_beam(
        dims,
        decoder,
        joiner,
        predictor_cache,
        joiner_output_name,
        joiner_run_options,
        compact_joiner_run_options,
        encoded,
        frames,
        config,
        batching,
        score_normalization,
        profile,
        None,
    )?;
    let best = search_results
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("{} beam search returned no hypotheses", dims.label))?;
    Ok((best.token_ids, best.timestamps))
}

#[allow(
    clippy::too_many_arguments,
    reason = "the diagnostic N-best path shares the explicit model sessions and dimensions"
)]
fn search_modified_beam(
    dims: TransducerDims,
    decoder: &mut Session,
    joiner: &mut Session,
    predictor_cache: &mut PredictorCache,
    joiner_output_name: &'static str,
    joiner_run_options: &RunOptions<HasSelectedOutputs>,
    compact_joiner_run_options: Option<&RunOptions<HasSelectedOutputs>>,
    encoded: &[f32],
    frames: usize,
    config: StatelessRnntBeamConfig,
    batching: ReazonNetworkBatching,
    score_normalization: StatelessRnntScoreNormalization,
    profile: Option<&mut StatelessRnntSearchProfile>,
    hotwords: Option<&HotwordContextGraph>,
) -> Result<Vec<StatelessRnntHypothesis>> {
    let mut network = ReazonBeamNetwork {
        dims,
        decoder,
        joiner,
        predictor_cache,
        batching,
        joiner_output_name,
        joiner_run_options,
        compact_joiner_run_options,
    };
    if let Some(profile) = profile {
        if hotwords.is_some() {
            bail!("profiled hotword N-best search is not supported");
        }
        modified_beam_search_stateless_profiled_with_search_options(
            &mut network,
            encoded,
            frames,
            ENCODER_DIM,
            dims.vocab_size,
            BLANK_ID,
            config,
            StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
            score_normalization,
            profile,
        )
    } else {
        match hotwords {
            Some(hotwords) => modified_beam_search_stateless_with_hotwords_and_search_options(
                &mut network,
                encoded,
                frames,
                ENCODER_DIM,
                dims.vocab_size,
                BLANK_ID,
                config,
                hotwords,
                StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
                score_normalization,
            ),
            None => modified_beam_search_stateless_with_config_and_search_options(
                &mut network,
                encoded,
                frames,
                ENCODER_DIM,
                dims.vocab_size,
                BLANK_ID,
                config,
                StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
                score_normalization,
            ),
        }
    }
}

struct GreedyJoiner<'a> {
    session: &'a mut Session,
    output_name: &'static str,
    run_options: &'a RunOptions<HasSelectedOutputs>,
    compact: bool,
}

fn decode_greedy(
    dims: TransducerDims,
    decoder: &mut Session,
    predictor_cache: &mut PredictorCache,
    joiner: &mut GreedyJoiner<'_>,
    encoded: &[f32],
    frames: usize,
) -> Result<(Vec<usize>, Vec<usize>)> {
    // The icefall ReazonSpeech ONNX reference initializes every predictor
    // context slot with blank. sherpa-onnx 1.13.3 instead uses [-1, 0];
    // keep the model-producing Python reference authoritative here.
    let mut search = StatelessRnntGreedy::new(dims.initial_context, BLANK_ID, dims.vocab_size);
    let mut decoder_output = predictor_cache
        .get_or_try_insert_with(search.context(), |context| {
            run_decoder(dims, decoder, context)
        })?
        .to_vec();
    for frame in 0..frames {
        let encoder_frame = &encoded[frame * ENCODER_DIM..(frame + 1) * ENCODER_DIM];
        let encoder_input =
            Tensor::from_array((vec![1_i64, ENCODER_DIM as i64], encoder_frame.to_vec()))?;
        let decoder_input =
            Tensor::from_array((vec![1_i64, ENCODER_DIM as i64], decoder_output.clone()))?;
        let joiner_outputs = if joiner.compact {
            let requested_input = Tensor::from_array((vec![1_i64, 1_i64], vec![BLANK_ID as i64]))?;
            let top_k_input = Tensor::from_array(([1_i64], vec![1_i64]))?;
            joiner.session.run_with_options(
                ort::inputs![
                    KANARIA.encoder_output => encoder_input,
                    KANARIA.predictor_output => decoder_input,
                    REQUESTED_TOKEN_IDS_INPUT => requested_input,
                    TOP_K_COUNT_INPUT => top_k_input,
                ],
                joiner.run_options,
            )?
        } else {
            joiner.session.run_with_options(
                ort::inputs![
                    KANARIA.encoder_output => encoder_input,
                    KANARIA.predictor_output => decoder_input,
                ],
                joiner.run_options,
            )?
        };
        let (_, logits) = joiner_outputs
            .get(joiner.output_name)
            .ok_or_else(|| {
                anyhow!(
                    "{} joiner did not return {}",
                    dims.label,
                    joiner.output_name
                )
            })?
            .try_extract_tensor::<f32>()?;
        let emitted = search.push_logits(logits)?;
        drop(joiner_outputs);
        if emitted {
            decoder_output = predictor_cache
                .get_or_try_insert_with(search.context(), |context| {
                    run_decoder(dims, decoder, context)
                })?
                .to_vec();
        }
    }
    Ok(search.finish())
}

struct ReazonBeamNetwork<'a> {
    dims: TransducerDims,
    decoder: &'a mut Session,
    joiner: &'a mut Session,
    predictor_cache: &'a mut PredictorCache,
    batching: ReazonNetworkBatching,
    joiner_output_name: &'static str,
    joiner_run_options: &'a RunOptions<HasSelectedOutputs>,
    compact_joiner_run_options: Option<&'a RunOptions<HasSelectedOutputs>>,
}

impl StatelessRnntNetwork for ReazonBeamNetwork<'_> {
    fn supports_compact_log_probabilities(&self) -> bool {
        self.compact_joiner_run_options.is_some()
    }

    fn logits(&mut self, encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        let (unique_contexts, context_rows) = match self.batching {
            ReazonNetworkBatching::CachedUnique => unique_context_layout(contexts),
            ReazonNetworkBatching::Sherpa => {
                (contexts.to_vec(), (0..contexts.len()).collect::<Vec<_>>())
            }
        };
        let unique_batch = unique_contexts.len();
        let decoder_values = match self.batching {
            ReazonNetworkBatching::CachedUnique => {
                // Predictor output is a pure function of the two-token context. Run
                // every new context with the same batch-1 contract as direct greedy,
                // then cache it. Some INT8 kernels change rounding with batch shape;
                // canonical batch-1 values keep results independent of which other
                // hypotheses happened to be active at the same frame.
                let mut values = Vec::with_capacity(unique_batch * ENCODER_DIM);
                for context in unique_contexts.iter().copied() {
                    values.extend_from_slice(
                        self.predictor_cache
                            .get_or_try_insert_with(context, |context| {
                                run_decoder(self.dims, self.decoder, context)
                            })?,
                    );
                }
                values
            }
            ReazonNetworkBatching::Sherpa => {
                run_decoder_batch(self.dims, self.decoder, &unique_contexts)?
            }
        };

        let encoder_values = (0..unique_batch)
            .flat_map(|_| encoder_frame.iter().copied())
            .collect::<Vec<_>>();
        let encoder_input = Tensor::from_array((
            vec![unique_batch as i64, ENCODER_DIM as i64],
            encoder_values,
        ))?;
        let decoder_input = Tensor::from_array((
            vec![unique_batch as i64, ENCODER_DIM as i64],
            decoder_values,
        ))?;
        let joiner_outputs = self.joiner.run_with_options(
            ort::inputs![
                KANARIA.encoder_output => encoder_input,
                KANARIA.predictor_output => decoder_input,
            ],
            self.joiner_run_options,
        )?;
        let (_, logits) = joiner_outputs
            .get(self.joiner_output_name)
            .ok_or_else(|| {
                anyhow!(
                    "{} joiner did not return {}",
                    self.dims.label,
                    self.joiner_output_name
                )
            })?
            .try_extract_tensor::<f32>()?;
        let vocab_size = self.dims.vocab_size;
        if logits.len() != unique_batch * vocab_size {
            bail!("{} batched joiner vocabulary changed", self.dims.label);
        }
        let mut expanded = Vec::with_capacity(contexts.len() * vocab_size);
        for row in context_rows {
            expanded.extend_from_slice(&logits[row * vocab_size..(row + 1) * vocab_size]);
        }
        Ok(expanded)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the compact session call validates three coordinated dynamic outputs"
    )]
    fn compact_log_probabilities(
        &mut self,
        encoder_frame: &[f32],
        contexts: &[[i64; 2]],
        requested_token_ids: &[Vec<usize>],
        emitting_limit: usize,
        blank_id: usize,
        additional_non_emitting_id: Option<usize>,
    ) -> Result<Option<StatelessRnntCompactScores>> {
        let Some(run_options) = self.compact_joiner_run_options else {
            return Ok(None);
        };
        if contexts.len() != requested_token_ids.len() {
            bail!("{} compact request row count changed", self.dims.label);
        }
        let batch = contexts.len();
        let decoder_values = match self.batching {
            ReazonNetworkBatching::CachedUnique => {
                let mut values = Vec::with_capacity(batch * ENCODER_DIM);
                for context in contexts.iter().copied() {
                    values.extend_from_slice(
                        self.predictor_cache
                            .get_or_try_insert_with(context, |context| {
                                run_decoder(self.dims, self.decoder, context)
                            })?,
                    );
                }
                values
            }
            ReazonNetworkBatching::Sherpa => run_decoder_batch(self.dims, self.decoder, contexts)?,
        };
        let encoder_values = (0..batch)
            .flat_map(|_| encoder_frame.iter().copied())
            .collect::<Vec<_>>();
        let requested_width = requested_token_ids.iter().map(Vec::len).max().unwrap_or(1);
        let raw_top_k = emitting_limit
            .saturating_add(1 + usize::from(additional_non_emitting_id.is_some()))
            .min(self.dims.vocab_size);
        let mut requested_values = Vec::with_capacity(batch * requested_width);
        for row in requested_token_ids {
            requested_values.extend(row.iter().map(|&token| token as i64));
            requested_values.resize(requested_values.len() + requested_width - row.len(), 0);
        }
        let encoder_input =
            Tensor::from_array((vec![batch as i64, ENCODER_DIM as i64], encoder_values))?;
        let decoder_input =
            Tensor::from_array((vec![batch as i64, ENCODER_DIM as i64], decoder_values))?;
        let requested_input =
            Tensor::from_array((vec![batch as i64, requested_width as i64], requested_values))?;
        let top_k_input = Tensor::from_array(([1_i64], vec![raw_top_k as i64]))?;
        let outputs = self.joiner.run_with_options(
            ort::inputs![
                KANARIA.encoder_output => encoder_input,
                KANARIA.predictor_output => decoder_input,
                REQUESTED_TOKEN_IDS_INPUT => requested_input,
                TOP_K_COUNT_INPUT => top_k_input,
            ],
            run_options,
        )?;
        let (_, top_values) = outputs
            .get(TOP_K_VALUES_OUTPUT)
            .ok_or_else(|| anyhow!("{} joiner did not return ORT TopK values", self.dims.label))?
            .try_extract_tensor::<f32>()?;
        let (_, top_indices) = outputs
            .get(TOP_K_INDICES_OUTPUT)
            .ok_or_else(|| anyhow!("{} joiner did not return ORT TopK indices", self.dims.label))?
            .try_extract_tensor::<i64>()?;
        let (_, requested_scores) = outputs
            .get(REQUESTED_SCORES_OUTPUT)
            .ok_or_else(|| anyhow!("{} joiner did not return gathered scores", self.dims.label))?
            .try_extract_tensor::<f32>()?;
        if top_values.len() != batch * raw_top_k
            || top_indices.len() != top_values.len()
            || requested_scores.len() != batch * requested_width
        {
            bail!("{} compact joiner output shape changed", self.dims.label);
        }
        let mut top_tokens = Vec::with_capacity(batch);
        for row in 0..batch {
            let offset = row * raw_top_k;
            let mut emitting = Vec::with_capacity(emitting_limit);
            for column in 0..raw_top_k {
                let token_id = usize::try_from(top_indices[offset + column]).map_err(|_| {
                    anyhow!("{} ORT TopK returned a negative token ID", self.dims.label)
                })?;
                if token_id == blank_id || additional_non_emitting_id == Some(token_id) {
                    continue;
                }
                emitting.push((token_id, top_values[offset + column]));
                if emitting.len() == emitting_limit {
                    break;
                }
            }
            top_tokens.push(emitting);
        }
        let gathered = requested_token_ids
            .iter()
            .enumerate()
            .map(|(row, tokens)| {
                let offset = row * requested_width;
                requested_scores[offset..offset + tokens.len()].to_vec()
            })
            .collect::<Vec<_>>();
        Ok(Some(StatelessRnntCompactScores {
            top_tokens,
            requested_scores: gathered,
            network_output_bytes: std::mem::size_of_val(top_values)
                + std::mem::size_of_val(requested_scores)
                + std::mem::size_of_val(top_indices),
        }))
    }
}

fn run_decoder(dims: TransducerDims, decoder: &mut Session, context: [i64; 2]) -> Result<Vec<f32>> {
    run_decoder_batch(dims, decoder, &[context])
}

fn run_decoder_batch(
    dims: TransducerDims,
    decoder: &mut Session,
    contexts: &[[i64; 2]],
) -> Result<Vec<f32>> {
    let batch = contexts.len();
    let values = contexts.iter().flatten().copied().collect::<Vec<_>>();
    let input = Tensor::from_array((vec![batch as i64, 2], values))?;
    let outputs = decoder.run(ort::inputs![KANARIA.predictor_input => input])?;
    let (_, values) = outputs
        .get(KANARIA.predictor_output)
        .ok_or_else(|| anyhow!("{} decoder did not return decoder_out", dims.label))?
        .try_extract_tensor::<f32>()?;
    if values.len() != batch * ENCODER_DIM {
        bail!("{} decoder dimension changed", dims.label);
    }
    Ok(values.to_vec())
}

fn load_session(path: &Path, threads: usize, label: &str) -> Result<Session> {
    if !path.is_file() {
        bail!("{label} file not found: {}", path.display());
    }
    session_builder(threads, label)?
        .commit_from_file(path)
        .map_err(|error| anyhow!("failed to load {label} {}: {error}", path.display()))
}

fn session_builder(threads: usize, label: &str) -> Result<SessionBuilder> {
    Session::builder()
        .map_err(|error| anyhow!("failed to create {label} session builder: {error}"))?
        .with_intra_threads(threads)
        .map_err(|error| anyhow!("failed to configure {label} intra-op threads: {error}"))?
        .with_inter_threads(1)
        .map_err(|error| anyhow!("failed to configure {label} inter-op threads: {error}"))
}

#[allow(
    clippy::too_many_lines,
    reason = "the in-memory ONNX extension declares and connects all score outputs together"
)]
fn load_joiner_with_log_softmax(
    path: &Path,
    threads: usize,
    label: &str,
    compact_output: bool,
    vocab_size: usize,
) -> Result<Session> {
    if !path.is_file() {
        bail!("{label} file not found: {}", path.display());
    }
    let mut graph = Graph::new()
        .map_err(|error| anyhow!("failed to create {label} extension graph: {error}"))?;
    let float_tensor_type = |width: i64| ValueType::Tensor {
        ty: TensorElementType::Float32,
        shape: Shape::new([-1, width]),
        dimension_symbols: SymbolicDimensions::empty(2),
    };
    let integer_tensor_type = |width: i64| ValueType::Tensor {
        ty: TensorElementType::Int64,
        shape: Shape::new([-1, width]),
        dimension_symbols: SymbolicDimensions::empty(2),
    };
    let mut inputs = vec![
        Outlet::new(
            KANARIA.encoder_output,
            float_tensor_type(ENCODER_DIM as i64),
        ),
        Outlet::new(
            KANARIA.predictor_output,
            float_tensor_type(ENCODER_DIM as i64),
        ),
    ];
    if compact_output {
        inputs.push(Outlet::new(
            REQUESTED_TOKEN_IDS_INPUT,
            integer_tensor_type(-1),
        ));
        inputs.push(Outlet::new(
            TOP_K_COUNT_INPUT,
            ValueType::Tensor {
                ty: TensorElementType::Int64,
                shape: Shape::new([1]),
                dimension_symbols: SymbolicDimensions::empty(1),
            },
        ));
    }
    graph
        .set_inputs(inputs)
        .map_err(|error| anyhow!("failed to set {label} extension input: {error}"))?;
    let mut outputs = vec![Outlet::new(
        LOG_PROBABILITY_JOINER_OUTPUT,
        float_tensor_type(vocab_size as i64),
    )];
    if compact_output {
        outputs.extend([
            Outlet::new(TOP_K_VALUES_OUTPUT, float_tensor_type(-1)),
            Outlet::new(TOP_K_INDICES_OUTPUT, integer_tensor_type(-1)),
            Outlet::new(REQUESTED_SCORES_OUTPUT, float_tensor_type(-1)),
        ]);
    }
    graph
        .set_outputs(outputs)
        .map_err(|error| anyhow!("failed to set {label} extension output: {error}"))?;
    let axis = Attribute::new("axis", -1_i64)
        .map_err(|error| anyhow!("failed to configure {label} LogSoftmax: {error}"))?;
    let log_softmax = Node::new(
        "LogSoftmax",
        ONNX_DOMAIN,
        "parapper.log_softmax",
        [RAW_JOINER_OUTPUT],
        [LOG_PROBABILITY_JOINER_OUTPUT],
        [axis],
    )
    .map_err(|error| anyhow!("failed to create {label} LogSoftmax: {error}"))?;
    graph
        .add_node(log_softmax)
        .map_err(|error| anyhow!("failed to add {label} LogSoftmax: {error}"))?;
    if compact_output {
        let top_k_node = Node::new(
            "TopK",
            ONNX_DOMAIN,
            "parapper.top_k",
            [LOG_PROBABILITY_JOINER_OUTPUT, TOP_K_COUNT_INPUT],
            [TOP_K_VALUES_OUTPUT, TOP_K_INDICES_OUTPUT],
            [
                Attribute::new("axis", -1_i64)
                    .map_err(|error| anyhow!("failed to configure {label} TopK axis: {error}"))?,
                Attribute::new("largest", 1_i64).map_err(|error| {
                    anyhow!("failed to configure {label} TopK ordering: {error}")
                })?,
                Attribute::new("sorted", 1_i64).map_err(|error| {
                    anyhow!("failed to configure {label} TopK sorting: {error}")
                })?,
            ],
        )
        .map_err(|error| anyhow!("failed to create {label} TopK: {error}"))?;
        graph
            .add_node(top_k_node)
            .map_err(|error| anyhow!("failed to add {label} TopK: {error}"))?;
        let gather = Node::new(
            "GatherElements",
            ONNX_DOMAIN,
            "parapper.gather_requested_scores",
            [LOG_PROBABILITY_JOINER_OUTPUT, REQUESTED_TOKEN_IDS_INPUT],
            [REQUESTED_SCORES_OUTPUT],
            [Attribute::new("axis", 1_i64)
                .map_err(|error| anyhow!("failed to configure {label} GatherElements: {error}"))?],
        )
        .map_err(|error| anyhow!("failed to create {label} GatherElements: {error}"))?;
        graph
            .add_node(gather)
            .map_err(|error| anyhow!("failed to add {label} GatherElements: {error}"))?;
    }
    let mut extension =
        Model::new([Opset::new(ONNX_DOMAIN, default_domain_opset(path, label)?)
            .map_err(|error| anyhow!("failed to declare {label} ONNX opset: {error}"))?])
        .map_err(|error| anyhow!("failed to create {label} extension model: {error}"))?;
    extension
        .add_graph(graph)
        .map_err(|error| anyhow!("failed to attach {label} extension graph: {error}"))?;

    let mut builder = session_builder(threads, label)?;
    let mut editable = builder
        .edit_from_file(path)
        .map_err(|error| anyhow!("failed to edit {label} {}: {error}", path.display()))?;
    editable
        .apply_model(&extension)
        .map_err(|error| anyhow!("failed to append {label} LogSoftmax: {error}"))?;
    editable
        .into_session()
        .map_err(|error| anyhow!("failed to finalize {label} {}: {error}", path.display()))
}

/// Version of the default ONNX domain the joiner graph imports.
///
/// ORT refuses to merge an extension that declares another version of the same
/// domain, so the appended LogSoftmax/TopK/GatherElements nodes (unchanged
/// since opset 13) declare whatever the export was written with: 13 for
/// `ReazonSpeech`, 18 for Kanaria.
pub(super) fn default_domain_opset(path: &Path, label: &str) -> Result<u32> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read {label} {}", path.display()))?;
    let model = ModelProto::parse_from_bytes(&bytes)
        .with_context(|| format!("failed to parse {label} ONNX: {}", path.display()))?;
    let version = model
        .opset_import
        .iter()
        .find(|opset| opset.domain.is_empty() || opset.domain == "ai.onnx")
        .map(|opset| opset.version)
        .ok_or_else(|| anyhow!("{label} does not import the default ONNX domain"))?;
    u32::try_from(version).with_context(|| format!("invalid {label} ONNX opset {version}"))
}
