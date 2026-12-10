use super::network::{
    StatelessRnntBeamConfig, StatelessRnntCompactScores, StatelessRnntHypothesis,
    StatelessRnntLengthNormalization, StatelessRnntNetwork, StatelessRnntPruning,
    StatelessRnntScoreNormalization, StatelessRnntSearchProfile, StatelessRnntTopTokenAlgorithm,
    token_context_id,
};
use crate::decoder::hotword::HotwordContextGraph;
use anyhow::{Result, anyhow, bail};
use std::{collections::BinaryHeap, time::Instant};

#[derive(Debug, Clone, Copy)]
pub(super) struct ActiveStatelessHypothesis {
    pub(super) score: f32,
    pub(super) prefix_id: usize,
    pub(super) alignment_id: usize,
    pub(super) hotword_state: usize,
}

#[derive(Debug)]
pub(super) struct TokenPrefixNode {
    parent: Option<usize>,
    token_id: Option<usize>,
    token_count: usize,
    pub(super) context: [i64; 2],
    children: Vec<(usize, usize)>,
}

#[derive(Debug)]
pub(super) struct TokenPrefixArena {
    pub(super) nodes: Vec<TokenPrefixNode>,
}

impl TokenPrefixArena {
    pub(super) fn new(initial_context: [i64; 2]) -> Self {
        Self {
            nodes: vec![TokenPrefixNode {
                parent: None,
                token_id: None,
                token_count: 0,
                context: initial_context,
                children: Vec::new(),
            }],
        }
    }

    fn child(&self, parent: usize, token_id: usize) -> Option<usize> {
        self.nodes[parent]
            .children
            .iter()
            .find_map(|&(token, child)| (token == token_id).then_some(child))
    }

    fn intern_child(&mut self, parent: usize, token_id: usize) -> usize {
        if let Some(child) = self.child(parent, token_id) {
            return child;
        }
        let token_count = self.nodes[parent].token_count + 1;
        let context = [self.nodes[parent].context[1], token_context_id(token_id)];
        let child = self.nodes.len();
        self.nodes.push(TokenPrefixNode {
            parent: Some(parent),
            token_id: Some(token_id),
            token_count,
            context,
            children: Vec::new(),
        });
        self.nodes[parent].children.push((token_id, child));
        child
    }

    fn token_ids(&self, mut prefix_id: usize) -> Vec<usize> {
        let mut token_ids = Vec::with_capacity(self.nodes[prefix_id].token_count);
        while let Some(parent) = self.nodes[prefix_id].parent {
            token_ids.push(
                self.nodes[prefix_id]
                    .token_id
                    .expect("non-root prefix has a token"),
            );
            prefix_id = parent;
        }
        token_ids.reverse();
        token_ids
    }
}

#[derive(Debug)]
struct AlignmentNode {
    parent: Option<usize>,
    frame: Option<usize>,
}

#[derive(Debug)]
pub(super) struct AlignmentArena {
    nodes: Vec<AlignmentNode>,
}

impl AlignmentArena {
    pub(super) fn new() -> Self {
        Self {
            nodes: vec![AlignmentNode {
                parent: None,
                frame: None,
            }],
        }
    }

    fn push(&mut self, parent: usize, frame: usize) -> usize {
        let child = self.nodes.len();
        self.nodes.push(AlignmentNode {
            parent: Some(parent),
            frame: Some(frame),
        });
        child
    }

    fn timestamps(&self, mut alignment_id: usize) -> Vec<usize> {
        let mut timestamps = Vec::new();
        while let Some(parent) = self.nodes[alignment_id].parent {
            timestamps.push(
                self.nodes[alignment_id]
                    .frame
                    .expect("non-root alignment has a frame"),
            );
            alignment_id = parent;
        }
        timestamps.reverse();
        timestamps
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PendingPrefix {
    Existing(usize),
    New { parent: usize, token_id: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StatelessSearchState {
    token_count: usize,
    context: [i64; 2],
    hotword_state: usize,
}

#[derive(Debug, Clone, Copy)]
struct PendingStatelessHypothesis {
    prefix: PendingPrefix,
    state: StatelessSearchState,
    score: f32,
    best_path_score: f32,
    source_alignment_id: usize,
    emitted_frame: Option<usize>,
    source_index: usize,
    token_id: usize,
}

/// Runs frame-synchronous modified beam search for a stateless two-token RNN-T.
///
/// At most one non-blank symbol is emitted from each encoder frame. Identical
/// token sequences are recombined with log-add-exp, then top-1-equivalent
/// states are dominated by `(emitted token count, last two tokens)`. Only the
/// active leaves are kept in the beam; full tokens and timestamps are restored
/// from shared parent arenas after the last frame. The returned hypotheses are
/// ordered by the configured final length score. The model-reference config
/// matches the sherpa/icefall convention: raw-score pruning and final
/// per-token normalization, while keeping the model-producing reference's
/// `[blank, blank]` initial context.
///
/// State dominance is intentionally a top-1 optimization. A future N-best
/// candidate generator must retain multiple transcript backpointers per state.
///
/// # Errors
///
/// Returns an error for invalid dimensions, a zero beam, or a model inference
/// failure.
pub fn modified_beam_search_stateless<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    vocab_size: usize,
    blank_id: usize,
    beam_size: usize,
) -> Result<Vec<StatelessRnntHypothesis>> {
    modified_beam_search_stateless_with_config(
        network,
        encoder,
        frames,
        encoder_dim,
        vocab_size,
        blank_id,
        StatelessRnntBeamConfig::model_reference(beam_size, blank_id),
    )
}

/// Runs modified beam search with explicit diagnostic compatibility controls.
///
/// # Errors
///
/// Returns an error for invalid dimensions, token IDs, context values, a zero
/// beam, or a model inference failure.
pub fn modified_beam_search_stateless_with_config<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
) -> Result<Vec<StatelessRnntHypothesis>> {
    modified_beam_search_stateless_internal(
        network,
        encoder,
        frames,
        encoder_dim,
        vocab_size,
        blank_id,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::SparseLogNormalizer,
        None,
        None,
    )
}

/// Runs unprofiled modified beam search with explicit token-selection and
/// score-normalization implementations.
///
/// # Errors
///
/// Returns an error for invalid dimensions or beam configuration, or when the
/// network fails.
#[allow(
    clippy::too_many_arguments,
    reason = "the diagnostic search options keep model dimensions explicit"
)]
pub fn modified_beam_search_stateless_with_config_and_search_options<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
    top_token_algorithm: StatelessRnntTopTokenAlgorithm,
    score_normalization: StatelessRnntScoreNormalization,
) -> Result<Vec<StatelessRnntHypothesis>> {
    modified_beam_search_stateless_internal(
        network,
        encoder,
        frames,
        encoder_dim,
        vocab_size,
        blank_id,
        config,
        top_token_algorithm,
        score_normalization,
        None,
        None,
    )
}

/// Runs modified beam search with a finite-state hotword context graph.
///
/// Hotword continuations are requested in addition to the acoustic Top-K so a
/// biased token can enter the beam even when it falls just below the ordinary
/// per-context cutoff. Unfinished matches are rolled back at final ranking.
///
/// # Errors
///
/// Returns an error for invalid search dimensions, a sherpa-compatible pruning
/// configuration, or a model inference failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the hotword search mirrors the explicit model and decoder contracts"
)]
pub fn modified_beam_search_stateless_with_hotwords_and_search_options<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
    hotwords: &HotwordContextGraph,
    top_token_algorithm: StatelessRnntTopTokenAlgorithm,
    score_normalization: StatelessRnntScoreNormalization,
) -> Result<Vec<StatelessRnntHypothesis>> {
    modified_beam_search_stateless_internal(
        network,
        encoder,
        frames,
        encoder_dim,
        vocab_size,
        blank_id,
        config,
        top_token_algorithm,
        score_normalization,
        Some(hotwords),
        None,
    )
}

/// Runs the same search while accumulating diagnostic sub-stage timings.
///
/// # Errors
///
/// Returns the same validation and model inference errors as
/// [`modified_beam_search_stateless_with_config`].
#[allow(
    clippy::too_many_arguments,
    reason = "the profiled diagnostic entry point mirrors the model and search contracts"
)]
pub fn modified_beam_search_stateless_with_config_and_profile<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
    profile: &mut StatelessRnntSearchProfile,
) -> Result<Vec<StatelessRnntHypothesis>> {
    modified_beam_search_stateless_internal(
        network,
        encoder,
        frames,
        encoder_dim,
        vocab_size,
        blank_id,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::SparseLogNormalizer,
        None,
        Some(profile),
    )
}

/// Profiles explicit top-token and score-normalization implementations.
///
/// # Errors
///
/// Returns the same validation and inference errors as normal modified beam
/// search.
#[allow(
    clippy::too_many_arguments,
    reason = "the search ablation mirrors the model, token selection, normalization, and profile contracts"
)]
pub fn modified_beam_search_stateless_profiled_with_search_options<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
    top_token_algorithm: StatelessRnntTopTokenAlgorithm,
    score_normalization: StatelessRnntScoreNormalization,
    profile: &mut StatelessRnntSearchProfile,
) -> Result<Vec<StatelessRnntHypothesis>> {
    modified_beam_search_stateless_internal(
        network,
        encoder,
        frames,
        encoder_dim,
        vocab_size,
        blank_id,
        config,
        top_token_algorithm,
        score_normalization,
        None,
        Some(profile),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "the shared search keeps the model dimensions and optional diagnostic sink explicit"
)]
fn modified_beam_search_stateless_internal<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
    top_token_algorithm: StatelessRnntTopTokenAlgorithm,
    score_normalization: StatelessRnntScoreNormalization,
    hotwords: Option<&HotwordContextGraph>,
    mut profile: Option<&mut StatelessRnntSearchProfile>,
) -> Result<Vec<StatelessRnntHypothesis>> {
    let beam_size = config.beam_size;
    if beam_size == 0 {
        bail!("RNNT beam size must be positive");
    }
    if frames == 0 || encoder_dim == 0 || encoder.len() != frames * encoder_dim {
        bail!("invalid stateless RNNT encoder shape");
    }
    if vocab_size == 0 || blank_id >= vocab_size {
        bail!("invalid stateless RNNT vocabulary");
    }
    if config
        .initial_context
        .iter()
        .any(|&token| token < -1 || usize::try_from(token).is_ok_and(|token| token >= vocab_size))
    {
        bail!("invalid stateless RNNT initial context");
    }
    if config
        .additional_non_emitting_id
        .is_some_and(|token| token >= vocab_size || token == blank_id)
    {
        bail!("invalid stateless RNNT additional non-emitting token");
    }
    if config.pruning == StatelessRnntPruning::Sherpa
        && config.search_length_normalization != StatelessRnntLengthNormalization::Raw
    {
        bail!("sherpa-compatible pruning supports raw search ranking only");
    }
    if hotwords.is_some() && config.pruning == StatelessRnntPruning::Sherpa {
        bail!("hotword context bias requires refill-capable beam pruning");
    }

    let mut prefix_arena = TokenPrefixArena::new(config.initial_context);
    let mut alignment_arena = AlignmentArena::new();
    let mut beam = vec![ActiveStatelessHypothesis {
        score: 0.0,
        prefix_id: 0,
        alignment_id: 0,
        hotword_state: hotwords.map_or(0, HotwordContextGraph::root),
    }];
    for (frame_index, encoder_frame) in encoder.chunks_exact(encoder_dim).enumerate() {
        beam = expand_stateless_frame(
            network,
            encoder_frame,
            frame_index,
            vocab_size,
            blank_id,
            config,
            &beam,
            &mut prefix_arena,
            &mut alignment_arena,
            top_token_algorithm,
            score_normalization,
            hotwords,
            profile.as_deref_mut(),
        )?;
    }

    let hypotheses =
        rank_stateless_hypotheses(beam, &prefix_arena, &alignment_arena, config, hotwords);
    Ok(hypotheses)
}

pub(super) fn rank_stateless_hypotheses(
    mut beam: Vec<ActiveStatelessHypothesis>,
    prefix_arena: &TokenPrefixArena,
    alignment_arena: &AlignmentArena,
    config: StatelessRnntBeamConfig,
    hotwords: Option<&HotwordContextGraph>,
) -> Vec<StatelessRnntHypothesis> {
    beam.sort_by(|left, right| {
        active_ranking_score(
            right,
            prefix_arena,
            config.final_length_normalization,
            hotwords,
        )
        .total_cmp(&active_ranking_score(
            left,
            prefix_arena,
            config.final_length_normalization,
            hotwords,
        ))
        .then_with(|| {
            finalized_hotword_score(right, hotwords)
                .total_cmp(&finalized_hotword_score(left, hotwords))
        })
        .then_with(|| left.prefix_id.cmp(&right.prefix_id))
    });
    beam.into_iter()
        .map(|hypothesis| StatelessRnntHypothesis {
            score: finalized_hotword_score(&hypothesis, hotwords),
            token_ids: prefix_arena.token_ids(hypothesis.prefix_id),
            timestamps: alignment_arena.timestamps(hypothesis.alignment_id),
        })
        .collect()
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "frame expansion keeps model dimensions and both immutable-history arenas explicit"
)]
pub(super) fn expand_stateless_frame<N: StatelessRnntNetwork>(
    network: &mut N,
    encoder_frame: &[f32],
    frame_index: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
    beam: &[ActiveStatelessHypothesis],
    prefix_arena: &mut TokenPrefixArena,
    alignment_arena: &mut AlignmentArena,
    top_token_algorithm: StatelessRnntTopTokenAlgorithm,
    score_normalization: StatelessRnntScoreNormalization,
    hotwords: Option<&HotwordContextGraph>,
    mut profile: Option<&mut StatelessRnntSearchProfile>,
) -> Result<Vec<ActiveStatelessHypothesis>> {
    let beam_size = config.beam_size;
    let contexts = beam
        .iter()
        .map(|hypothesis| prefix_arena.nodes[hypothesis.prefix_id].context)
        .collect::<Vec<_>>();
    let (network_contexts, context_rows) = if config.deduplicate_contexts {
        unique_context_layout(&contexts)
    } else {
        (contexts, (0..beam.len()).collect())
    };
    if let Some(profile) = profile.as_deref_mut() {
        profile.frames += 1;
        profile.network_context_rows += network_contexts.len();
    }

    let active_prefixes = beam
        .iter()
        .enumerate()
        .map(|(index, hypothesis)| (hypothesis.prefix_id, index))
        .collect::<Vec<_>>();
    let compact_enabled = network.supports_compact_log_probabilities()
        && score_normalization == StatelessRnntScoreNormalization::PrecomputedLogProbabilities
        && config.pruning != StatelessRnntPruning::Sherpa;
    let requested_token_ids = if compact_enabled {
        compact_score_requests(
            beam,
            prefix_arena,
            &context_rows,
            network_contexts.len(),
            &active_prefixes,
            blank_id,
            config.additional_non_emitting_id,
            hotwords,
        )
    } else {
        Vec::new()
    };
    let expected = network_contexts
        .len()
        .checked_mul(vocab_size)
        .ok_or_else(|| anyhow!("stateless RNNT logit shape overflow"))?;
    let mut compact_scores = if compact_enabled {
        network.compact_log_probabilities(
            encoder_frame,
            &network_contexts,
            &requested_token_ids,
            beam_size,
            blank_id,
            config.additional_non_emitting_id,
        )?
    } else {
        None
    };
    let mut logits = if compact_scores.is_none() {
        network.logits(encoder_frame, &network_contexts)?
    } else {
        Vec::new()
    };
    if compact_scores.is_none() && logits.len() != expected {
        bail!(
            "stateless RNNT logits length {} does not match [{}, {vocab_size}]",
            logits.len(),
            network_contexts.len()
        );
    }
    if let Some(scores) = compact_scores.as_ref() {
        validate_compact_scores(
            scores,
            &requested_token_ids,
            network_contexts.len(),
            vocab_size,
            beam_size,
            blank_id,
            config.additional_non_emitting_id,
        )?;
    }
    if let Some(profile) = profile.as_deref_mut() {
        profile.logit_values += expected;
        profile.network_output_bytes += compact_scores
            .as_ref()
            .map_or(logits.len() * std::mem::size_of::<f32>(), |scores| {
                scores.network_output_bytes
            });
    }

    let mut compact_requested_scores = None;
    let (top_tokens, row_log_normalizers) = match score_normalization {
        StatelessRnntScoreNormalization::FullLogSoftmax => {
            let softmax_started = profile.is_some().then(Instant::now);
            for row in logits.chunks_exact_mut(vocab_size) {
                log_softmax_in_place(row);
            }
            if let (Some(profile), Some(started)) = (profile.as_deref_mut(), softmax_started) {
                profile.log_softmax += started.elapsed();
                profile.scalar_exp_terms_evaluated += logits.len();
            }
            if config.pruning == StatelessRnntPruning::Sherpa {
                return expand_full_prefix_frame(
                    frame_index,
                    vocab_size,
                    blank_id,
                    config,
                    beam,
                    &context_rows,
                    prefix_arena,
                    alignment_arena,
                    &logits,
                    None,
                );
            }
            let top_tokens_started = profile.is_some().then(Instant::now);
            let top_tokens = logits
                .chunks_exact(vocab_size)
                .map(|row| {
                    top_emitting_tokens(
                        row,
                        blank_id,
                        config.additional_non_emitting_id,
                        beam_size,
                        top_token_algorithm,
                    )
                })
                .collect::<Vec<_>>();
            if let (Some(profile), Some(started)) = (profile.as_deref_mut(), top_tokens_started) {
                profile.top_token_selection += started.elapsed();
            }
            (top_tokens, None)
        }
        StatelessRnntScoreNormalization::SparseLogNormalizer
        | StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e8
        | StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e7
        | StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e6 => {
            let epsilon = match score_normalization {
                StatelessRnntScoreNormalization::SparseLogNormalizer => None,
                StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e8 => Some(1.0e-8),
                StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e7 => Some(1.0e-7),
                StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e6 => Some(1.0e-6),
                _ => unreachable!("the outer match accepts only sparse normalizers here"),
            };
            if config.pruning == StatelessRnntPruning::Sherpa {
                let softmax_started = profile.is_some().then(Instant::now);
                let (row_log_normalizers, evaluated, skipped) =
                    row_log_normalizers(&logits, vocab_size, epsilon, None);
                if let (Some(profile), Some(started)) = (profile.as_deref_mut(), softmax_started) {
                    profile.log_softmax += started.elapsed();
                    profile.scalar_exp_terms_evaluated += evaluated;
                    profile.scalar_exp_terms_skipped += skipped;
                }
                return expand_full_prefix_frame(
                    frame_index,
                    vocab_size,
                    blank_id,
                    config,
                    beam,
                    &context_rows,
                    prefix_arena,
                    alignment_arena,
                    &logits,
                    Some(&row_log_normalizers),
                );
            }
            let top_tokens_started = profile.is_some().then(Instant::now);
            let analyses = logits
                .chunks_exact(vocab_size)
                .map(|row| {
                    top_emitting_tokens_and_maximum(
                        row,
                        blank_id,
                        config.additional_non_emitting_id,
                        beam_size,
                        top_token_algorithm,
                    )
                })
                .collect::<Vec<_>>();
            if let (Some(profile), Some(started)) = (profile.as_deref_mut(), top_tokens_started) {
                profile.top_token_selection += started.elapsed();
            }
            let softmax_started = profile.is_some().then(Instant::now);
            let maxima = analyses
                .iter()
                .map(|analysis| analysis.maximum)
                .collect::<Vec<_>>();
            let (row_log_normalizers, evaluated, skipped) =
                row_log_normalizers(&logits, vocab_size, epsilon, Some(&maxima));
            if let (Some(profile), Some(started)) = (profile.as_deref_mut(), softmax_started) {
                profile.log_softmax += started.elapsed();
                profile.scalar_exp_terms_evaluated += evaluated;
                profile.scalar_exp_terms_skipped += skipped;
            }
            (
                analyses
                    .into_iter()
                    .map(|analysis| analysis.top_tokens)
                    .collect(),
                Some(row_log_normalizers),
            )
        }
        StatelessRnntScoreNormalization::PrecomputedLogProbabilities => {
            if config.pruning == StatelessRnntPruning::Sherpa {
                return expand_full_prefix_frame(
                    frame_index,
                    vocab_size,
                    blank_id,
                    config,
                    beam,
                    &context_rows,
                    prefix_arena,
                    alignment_arena,
                    &logits,
                    None,
                );
            }
            if let Some(scores) = compact_scores.take() {
                compact_requested_scores = Some(scores.requested_scores);
                (scores.top_tokens, None)
            } else {
                let top_tokens_started = profile.is_some().then(Instant::now);
                let top_tokens = logits
                    .chunks_exact(vocab_size)
                    .map(|row| {
                        top_emitting_tokens(
                            row,
                            blank_id,
                            config.additional_non_emitting_id,
                            beam_size,
                            top_token_algorithm,
                        )
                    })
                    .collect::<Vec<_>>();
                if let (Some(profile), Some(started)) = (profile.as_deref_mut(), top_tokens_started)
                {
                    profile.top_token_selection += started.elapsed();
                }
                (top_tokens, None)
            }
        }
    };

    let frame_scores = compact_requested_scores.as_ref().map_or_else(
        || FrameLogProbabilities::Dense {
            logits: &logits,
            row_log_normalizers: row_log_normalizers.as_deref(),
            vocab_size,
        },
        |scores| FrameLogProbabilities::Compact {
            requested_token_ids: &requested_token_ids,
            requested_scores: scores,
        },
    );
    let mut candidates = Vec::with_capacity(beam.len() * (beam_size + 1));
    for (source_index, hypothesis) in beam.iter().enumerate() {
        let source_prefix = &prefix_arena.nodes[hypothesis.prefix_id];
        let source_row = context_rows[source_index];
        let blank_log_prob = frame_scores.get(source_row, blank_id)?;
        let blank = blank_candidate(
            hypothesis,
            source_prefix,
            source_index,
            blank_log_prob,
            frame_index,
            &frame_scores,
            beam,
            &context_rows,
            &active_prefixes,
            blank_id,
            config.additional_non_emitting_id,
            hotwords,
        )?;
        candidates.push(blank);

        // A row's top N non-blank tokens already occupy N distinct next
        // states. Any lower token from that row therefore cannot enter the
        // global top N states. This is the exact form of score-floor pruning;
        // it avoids materializing H*V prefix candidates.
        let mut emitting_tokens = top_tokens[source_row].clone();
        if let Some(graph) = hotwords {
            for &token_id in graph.continuation_tokens(hypothesis.hotword_state) {
                if token_id == blank_id
                    || config.additional_non_emitting_id == Some(token_id)
                    || emitting_tokens
                        .iter()
                        .any(|&(existing, _)| existing == token_id)
                {
                    continue;
                }
                emitting_tokens.push((token_id, frame_scores.get(source_row, token_id)?));
            }
        }
        for &(token_id, token_score) in &emitting_tokens {
            if prefix_arena
                .child(hypothesis.prefix_id, token_id)
                .is_some_and(|child| active_prefix_index(&active_prefixes, child).is_some())
            {
                // The active child's blank candidate owns this exact-prefix
                // merge, including its representative alignment.
                continue;
            }
            let (prefix, state, emitted_frame, hotword_score) = pending_transition(
                prefix_arena,
                hypothesis,
                source_prefix,
                token_id,
                blank_id,
                frame_index,
                hotwords,
            );
            let token_log_prob = if top_tokens[source_row]
                .iter()
                .any(|&(existing, _)| existing == token_id)
            {
                row_log_normalizers
                    .as_deref()
                    .map_or(token_score, |normalizers| {
                        token_score - normalizers[source_row]
                    })
            } else {
                token_score
            };
            candidates.push(PendingStatelessHypothesis {
                prefix,
                state,
                score: hypothesis.score + token_log_prob + hotword_score,
                best_path_score: hypothesis.score + token_log_prob + hotword_score,
                source_alignment_id: hypothesis.alignment_id,
                emitted_frame,
                source_index,
                token_id,
            });
        }
    }
    if let Some(profile) = profile {
        profile.candidates_generated += candidates.len();
    }

    if config.pruning == StatelessRnntPruning::FullPrefix {
        candidates.sort_unstable_by(|left, right| {
            pending_ranking_order(left, right, config.search_length_normalization)
        });
        candidates.truncate(beam_size);
        return materialize_survivors(candidates, prefix_arena, alignment_arena);
    }

    // Different transcripts with the same state have identical continuations
    // and denominator. Keep the maximum without combining their probability.
    candidates.sort_unstable_by(|left, right| {
        left.state
            .token_count
            .cmp(&right.state.token_count)
            .then_with(|| left.state.context.cmp(&right.state.context))
            .then_with(|| pending_ranking_order(left, right, config.search_length_normalization))
    });
    let mut survivors = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        if survivors
            .last()
            .is_some_and(|previous: &PendingStatelessHypothesis| previous.state == candidate.state)
        {
            continue;
        }
        survivors.push(candidate);
    }

    survivors.sort_unstable_by(|left, right| {
        pending_ranking_order(left, right, config.search_length_normalization)
    });
    survivors.truncate(beam_size);

    materialize_survivors(survivors, prefix_arena, alignment_arena)
}

#[derive(Debug, Clone, Copy)]
struct RawPrefixCandidate {
    score: f32,
    token_count: usize,
    source_index: usize,
    token_id: usize,
}

#[allow(
    clippy::too_many_arguments,
    reason = "full-prefix expansion keeps search semantics and immutable arenas explicit"
)]
fn expand_full_prefix_frame(
    frame_index: usize,
    vocab_size: usize,
    blank_id: usize,
    config: StatelessRnntBeamConfig,
    beam: &[ActiveStatelessHypothesis],
    context_rows: &[usize],
    prefix_arena: &mut TokenPrefixArena,
    alignment_arena: &mut AlignmentArena,
    logits: &[f32],
    row_log_normalizers: Option<&[f32]>,
) -> Result<Vec<ActiveStatelessHypothesis>> {
    debug_assert_eq!(config.pruning, StatelessRnntPruning::Sherpa);
    let premerge_limit = config.beam_size;
    let mut candidates = Vec::with_capacity(beam.len() * premerge_limit);
    for (source_index, hypothesis) in beam.iter().enumerate() {
        let row_index = context_rows[source_index];
        let row = &logits[row_index * vocab_size..(row_index + 1) * vocab_size];
        for (token_id, token_score) in top_tokens(row, premerge_limit) {
            let token_log_prob = row_log_normalizers.map_or(token_score, |normalizers| {
                token_score - normalizers[row_index]
            });
            candidates.push(RawPrefixCandidate {
                score: hypothesis.score + token_log_prob,
                token_count: prefix_arena.nodes[hypothesis.prefix_id].token_count
                    + usize::from(
                        token_id != blank_id && config.additional_non_emitting_id != Some(token_id),
                    ),
                source_index,
                token_id,
            });
        }
    }
    candidates.sort_unstable_by(|left, right| {
        raw_prefix_ranking_order(left, right, config.search_length_normalization)
    });
    candidates.truncate(premerge_limit);

    // Candidates are score ordered, so the first representative of an exact
    // prefix also owns its stable alignment while all selected path mass is
    // combined into the prefix score.
    let mut merged = Vec::<ActiveStatelessHypothesis>::with_capacity(candidates.len());
    for candidate in candidates {
        let source = beam[candidate.source_index];
        let non_emitting = candidate.token_id == blank_id
            || config.additional_non_emitting_id == Some(candidate.token_id);
        let prefix_id = if non_emitting {
            source.prefix_id
        } else {
            prefix_arena.intern_child(source.prefix_id, candidate.token_id)
        };
        if let Some(existing) = merged
            .iter_mut()
            .find(|hypothesis| hypothesis.prefix_id == prefix_id)
        {
            existing.score = log_add_exp(existing.score, candidate.score);
            continue;
        }
        let alignment_id = if non_emitting {
            source.alignment_id
        } else {
            alignment_arena.push(source.alignment_id, frame_index)
        };
        merged.push(ActiveStatelessHypothesis {
            score: candidate.score,
            prefix_id,
            alignment_id,
            hotword_state: 0,
        });
    }
    if merged.is_empty() {
        bail!("stateless RNNT beam search produced no hypotheses");
    }
    Ok(merged)
}

fn raw_prefix_ranking_order(
    left: &RawPrefixCandidate,
    right: &RawPrefixCandidate,
    normalization: StatelessRnntLengthNormalization,
) -> std::cmp::Ordering {
    ranking_score(right.score, right.token_count, normalization)
        .total_cmp(&ranking_score(left.score, left.token_count, normalization))
        .then_with(|| right.score.total_cmp(&left.score))
        .then_with(|| left.source_index.cmp(&right.source_index))
        .then_with(|| left.token_id.cmp(&right.token_id))
}

pub(crate) fn unique_context_layout(contexts: &[[i64; 2]]) -> (Vec<[i64; 2]>, Vec<usize>) {
    let mut unique = Vec::new();
    let mut rows = Vec::with_capacity(contexts.len());
    for &context in contexts {
        let row = unique
            .iter()
            .position(|&existing| existing == context)
            .unwrap_or_else(|| {
                let row = unique.len();
                unique.push(context);
                row
            });
        rows.push(row);
    }
    (unique, rows)
}

#[allow(
    clippy::too_many_arguments,
    reason = "compact requests encode blank, optional unknown, and exact-prefix dependencies"
)]
fn compact_score_requests(
    beam: &[ActiveStatelessHypothesis],
    prefix_arena: &TokenPrefixArena,
    context_rows: &[usize],
    network_rows: usize,
    active_prefixes: &[(usize, usize)],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    hotwords: Option<&HotwordContextGraph>,
) -> Vec<Vec<usize>> {
    let mut requested = (0..network_rows)
        .map(|_| {
            let mut tokens = vec![blank_id];
            if let Some(token_id) = additional_non_emitting_id {
                tokens.push(token_id);
            }
            tokens
        })
        .collect::<Vec<_>>();
    for (hypothesis_index, hypothesis) in beam.iter().enumerate() {
        let source = &prefix_arena.nodes[hypothesis.prefix_id];
        if let (Some(parent_prefix), Some(last_token)) = (source.parent, source.token_id)
            && let Some(parent_index) = active_prefix_index(active_prefixes, parent_prefix)
        {
            requested[context_rows[parent_index]].push(last_token);
        }
        if let Some(graph) = hotwords {
            requested[context_rows[hypothesis_index]]
                .extend_from_slice(graph.continuation_tokens(hypothesis.hotword_state));
        }
    }
    for tokens in &mut requested {
        tokens.sort_unstable();
        tokens.dedup();
    }
    requested
}

fn validate_compact_scores(
    scores: &StatelessRnntCompactScores,
    requested_token_ids: &[Vec<usize>],
    rows: usize,
    vocab_size: usize,
    emitting_limit: usize,
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
) -> Result<()> {
    if scores.top_tokens.len() != rows
        || scores.requested_scores.len() != rows
        || requested_token_ids.len() != rows
    {
        bail!("stateless RNNT compact score row count changed");
    }
    let excluded = 1 + usize::from(additional_non_emitting_id.is_some());
    let expected_top = emitting_limit.min(vocab_size.saturating_sub(excluded));
    for (row, requested_tokens) in requested_token_ids.iter().enumerate().take(rows) {
        if scores.top_tokens[row].len() != expected_top
            || scores.requested_scores[row].len() != requested_tokens.len()
        {
            bail!("stateless RNNT compact score width changed at row {row}");
        }
        if scores.top_tokens[row].iter().any(|&(token_id, _)| {
            token_id >= vocab_size
                || token_id == blank_id
                || additional_non_emitting_id == Some(token_id)
        }) {
            bail!("stateless RNNT compact TopK returned a non-emitting token");
        }
        if scores.top_tokens[row]
            .windows(2)
            .any(|pair| token_order(&pair[0], &pair[1]).is_gt())
        {
            bail!("stateless RNNT compact TopK ordering changed");
        }
    }
    Ok(())
}

enum FrameLogProbabilities<'a> {
    Dense {
        logits: &'a [f32],
        row_log_normalizers: Option<&'a [f32]>,
        vocab_size: usize,
    },
    Compact {
        requested_token_ids: &'a [Vec<usize>],
        requested_scores: &'a [Vec<f32>],
    },
}

impl FrameLogProbabilities<'_> {
    fn get(&self, row: usize, token_id: usize) -> Result<f32> {
        match self {
            Self::Dense {
                logits,
                row_log_normalizers,
                vocab_size,
            } => Ok(log_probability(
                logits,
                *row_log_normalizers,
                *vocab_size,
                row,
                token_id,
            )),
            Self::Compact {
                requested_token_ids,
                requested_scores,
            } => requested_token_ids[row]
                .iter()
                .position(|&requested| requested == token_id)
                .map(|column| requested_scores[row][column])
                .ok_or_else(|| {
                    anyhow!("stateless RNNT compact scores omitted token {token_id} at row {row}")
                }),
        }
    }
}

fn active_prefix_index(active_prefixes: &[(usize, usize)], prefix_id: usize) -> Option<usize> {
    active_prefixes
        .iter()
        .find_map(|&(prefix, index)| (prefix == prefix_id).then_some(index))
}

#[allow(
    clippy::too_many_arguments,
    reason = "exact-prefix blank merge needs both active-leaf and model-row identities"
)]
fn blank_candidate(
    hypothesis: &ActiveStatelessHypothesis,
    source_prefix: &TokenPrefixNode,
    source_index: usize,
    blank_log_prob: f32,
    frame_index: usize,
    frame_scores: &FrameLogProbabilities<'_>,
    beam: &[ActiveStatelessHypothesis],
    context_rows: &[usize],
    active_prefixes: &[(usize, usize)],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    hotwords: Option<&HotwordContextGraph>,
) -> Result<PendingStatelessHypothesis> {
    let blank_score = hypothesis.score + blank_log_prob;
    let mut candidate = PendingStatelessHypothesis {
        prefix: PendingPrefix::Existing(hypothesis.prefix_id),
        state: StatelessSearchState {
            token_count: source_prefix.token_count,
            context: source_prefix.context,
            hotword_state: hypothesis.hotword_state,
        },
        score: blank_score,
        best_path_score: blank_score,
        source_alignment_id: hypothesis.alignment_id,
        emitted_frame: None,
        source_index,
        token_id: blank_id,
    };
    if let (Some(parent_prefix), Some(last_token)) = (source_prefix.parent, source_prefix.token_id)
        && let Some(parent_index) = active_prefix_index(active_prefixes, parent_prefix)
    {
        let parent_row = context_rows[parent_index];
        let hotword_score = hotwords.map_or(0.0, |graph| {
            graph
                .forward(beam[parent_index].hotword_state, last_token)
                .0
        });
        let emitted_score =
            beam[parent_index].score + frame_scores.get(parent_row, last_token)? + hotword_score;
        candidate.score = log_add_exp(candidate.score, emitted_score);
        if emitted_score > candidate.best_path_score
            || (emitted_score.total_cmp(&candidate.best_path_score).is_eq()
                && (parent_index, last_token) < (candidate.source_index, candidate.token_id))
        {
            candidate.best_path_score = emitted_score;
            candidate.source_alignment_id = beam[parent_index].alignment_id;
            candidate.emitted_frame = Some(frame_index);
            candidate.source_index = parent_index;
            candidate.token_id = last_token;
        }
    }
    if let Some(token_id) = additional_non_emitting_id {
        let source_row = context_rows[source_index];
        let non_emitting_score = hypothesis.score + frame_scores.get(source_row, token_id)?;
        candidate.score = log_add_exp(candidate.score, non_emitting_score);
        if non_emitting_score > candidate.best_path_score
            || (non_emitting_score
                .total_cmp(&candidate.best_path_score)
                .is_eq()
                && (source_index, token_id) < (candidate.source_index, candidate.token_id))
        {
            candidate.best_path_score = non_emitting_score;
            candidate.source_alignment_id = hypothesis.alignment_id;
            candidate.emitted_frame = None;
            candidate.source_index = source_index;
            candidate.token_id = token_id;
        }
    }
    Ok(candidate)
}

pub(super) fn top_emitting_tokens(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
    algorithm: StatelessRnntTopTokenAlgorithm,
) -> Vec<(usize, f32)> {
    match algorithm {
        StatelessRnntTopTokenAlgorithm::BinarySearch => {
            top_emitting_tokens_binary_search(row, blank_id, additional_non_emitting_id, limit)
        }
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch => {
            top_emitting_tokens_cutoff_binary_search(
                row,
                blank_id,
                additional_non_emitting_id,
                limit,
            )
        }
        StatelessRnntTopTokenAlgorithm::WorstFirstHeap => {
            top_emitting_tokens_worst_first_heap(row, blank_id, additional_non_emitting_id, limit)
        }
    }
}

struct TokenRowAnalysis {
    maximum: f32,
    top_tokens: Vec<(usize, f32)>,
}

fn top_emitting_tokens_and_maximum(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
    algorithm: StatelessRnntTopTokenAlgorithm,
) -> TokenRowAnalysis {
    match algorithm {
        StatelessRnntTopTokenAlgorithm::BinarySearch => {
            analyze_emitting_tokens_binary_search(row, blank_id, additional_non_emitting_id, limit)
        }
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch => {
            analyze_emitting_tokens_cutoff_binary_search(
                row,
                blank_id,
                additional_non_emitting_id,
                limit,
            )
        }
        StatelessRnntTopTokenAlgorithm::WorstFirstHeap => analyze_emitting_tokens_worst_first_heap(
            row,
            blank_id,
            additional_non_emitting_id,
            limit,
        ),
    }
}

fn analyze_emitting_tokens_binary_search(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
) -> TokenRowAnalysis {
    let mut maximum = f32::NEG_INFINITY;
    let mut top = Vec::<(usize, f32)>::with_capacity(limit);
    for (token_id, &score) in row.iter().enumerate() {
        if score.total_cmp(&maximum).is_gt() {
            maximum = score;
        }
        if token_id == blank_id || additional_non_emitting_id == Some(token_id) {
            continue;
        }
        let candidate = (token_id, score);
        let position = top
            .binary_search_by(|existing| token_order(existing, &candidate))
            .unwrap_or_else(|position| position);
        if position < limit {
            top.insert(position, candidate);
            top.truncate(limit);
        }
    }
    TokenRowAnalysis {
        maximum,
        top_tokens: top,
    }
}

fn analyze_emitting_tokens_cutoff_binary_search(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
) -> TokenRowAnalysis {
    let mut maximum = f32::NEG_INFINITY;
    let mut top = Vec::<(usize, f32)>::with_capacity(limit);
    for (token_id, &score) in row.iter().enumerate() {
        if score.total_cmp(&maximum).is_gt() {
            maximum = score;
        }
        if token_id == blank_id || additional_non_emitting_id == Some(token_id) {
            continue;
        }
        if limit == 0 {
            continue;
        }
        let candidate = (token_id, score);
        if top.len() == limit
            && !token_order(&candidate, top.last().expect("a full top list has a floor")).is_lt()
        {
            continue;
        }
        let position = top
            .binary_search_by(|existing| token_order(existing, &candidate))
            .unwrap_or_else(|position| position);
        top.insert(position, candidate);
        top.truncate(limit);
    }
    TokenRowAnalysis {
        maximum,
        top_tokens: top,
    }
}

#[derive(Debug, Clone, Copy)]
struct WorstFirstToken {
    token_id: usize,
    score: f32,
}

impl PartialEq for WorstFirstToken {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for WorstFirstToken {}

impl PartialOrd for WorstFirstToken {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WorstFirstToken {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        token_order(&(self.token_id, self.score), &(other.token_id, other.score))
    }
}

fn analyze_emitting_tokens_worst_first_heap(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
) -> TokenRowAnalysis {
    let mut maximum = f32::NEG_INFINITY;
    let mut top = BinaryHeap::<WorstFirstToken>::with_capacity(limit);
    for (token_id, &score) in row.iter().enumerate() {
        if score.total_cmp(&maximum).is_gt() {
            maximum = score;
        }
        if token_id == blank_id || additional_non_emitting_id == Some(token_id) {
            continue;
        }
        if limit == 0 {
            continue;
        }
        let candidate = WorstFirstToken { token_id, score };
        if top.len() < limit {
            top.push(candidate);
            continue;
        }
        let mut floor = top.peek_mut().expect("a full top heap has a floor");
        if candidate < *floor {
            *floor = candidate;
        }
    }
    let mut sorted = top
        .into_iter()
        .map(|token| (token.token_id, token.score))
        .collect::<Vec<_>>();
    sorted.sort_unstable_by(token_order);
    TokenRowAnalysis {
        maximum,
        top_tokens: sorted,
    }
}

fn top_emitting_tokens_binary_search(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
) -> Vec<(usize, f32)> {
    let mut top = Vec::<(usize, f32)>::with_capacity(limit);
    for (token_id, &score) in row.iter().enumerate() {
        if token_id == blank_id || additional_non_emitting_id == Some(token_id) {
            continue;
        }
        let candidate = (token_id, score);
        let position = top
            .binary_search_by(|existing| token_order(existing, &candidate))
            .unwrap_or_else(|position| position);
        if position < limit {
            top.insert(position, candidate);
            top.truncate(limit);
        }
    }
    top
}

fn top_emitting_tokens_cutoff_binary_search(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
) -> Vec<(usize, f32)> {
    if limit == 0 {
        return Vec::new();
    }
    let mut top = Vec::<(usize, f32)>::with_capacity(limit);
    for (token_id, &score) in row.iter().enumerate() {
        if token_id == blank_id || additional_non_emitting_id == Some(token_id) {
            continue;
        }
        let candidate = (token_id, score);
        if top.len() == limit
            && !token_order(&candidate, top.last().expect("a full top list has a floor")).is_lt()
        {
            continue;
        }
        let position = top
            .binary_search_by(|existing| token_order(existing, &candidate))
            .unwrap_or_else(|position| position);
        top.insert(position, candidate);
        top.truncate(limit);
    }
    top
}

fn top_emitting_tokens_worst_first_heap(
    row: &[f32],
    blank_id: usize,
    additional_non_emitting_id: Option<usize>,
    limit: usize,
) -> Vec<(usize, f32)> {
    if limit == 0 {
        return Vec::new();
    }
    let mut top = BinaryHeap::<WorstFirstToken>::with_capacity(limit);
    for (token_id, &score) in row.iter().enumerate() {
        if token_id == blank_id || additional_non_emitting_id == Some(token_id) {
            continue;
        }
        let candidate = WorstFirstToken { token_id, score };
        if top.len() < limit {
            top.push(candidate);
            continue;
        }
        let mut floor = top.peek_mut().expect("a full top heap has a floor");
        if candidate < *floor {
            *floor = candidate;
        }
    }
    let mut sorted = top
        .into_iter()
        .map(|token| (token.token_id, token.score))
        .collect::<Vec<_>>();
    sorted.sort_unstable_by(token_order);
    sorted
}

fn top_tokens(row: &[f32], limit: usize) -> Vec<(usize, f32)> {
    let mut top = Vec::<(usize, f32)>::with_capacity(limit);
    for (token_id, &score) in row.iter().enumerate() {
        let candidate = (token_id, score);
        let position = top
            .binary_search_by(|existing| token_order(existing, &candidate))
            .unwrap_or_else(|position| position);
        if position < limit {
            top.insert(position, candidate);
            top.truncate(limit);
        }
    }
    top
}

fn token_order(left: &(usize, f32), right: &(usize, f32)) -> std::cmp::Ordering {
    right
        .1
        .total_cmp(&left.1)
        .then_with(|| left.0.cmp(&right.0))
}

fn pending_transition(
    prefix_arena: &TokenPrefixArena,
    hypothesis: &ActiveStatelessHypothesis,
    source_prefix: &TokenPrefixNode,
    token_id: usize,
    blank_id: usize,
    frame_index: usize,
    hotwords: Option<&HotwordContextGraph>,
) -> (PendingPrefix, StatelessSearchState, Option<usize>, f32) {
    if token_id == blank_id {
        return (
            PendingPrefix::Existing(hypothesis.prefix_id),
            StatelessSearchState {
                token_count: source_prefix.token_count,
                context: source_prefix.context,
                hotword_state: hypothesis.hotword_state,
            },
            None,
            0.0,
        );
    }
    let (hotword_score, hotword_state) = hotwords.map_or((0.0, 0), |graph| {
        graph.forward(hypothesis.hotword_state, token_id)
    });
    let prefix = prefix_arena.child(hypothesis.prefix_id, token_id).map_or(
        PendingPrefix::New {
            parent: hypothesis.prefix_id,
            token_id,
        },
        PendingPrefix::Existing,
    );
    (
        prefix,
        StatelessSearchState {
            token_count: source_prefix.token_count + 1,
            context: [source_prefix.context[1], token_context_id(token_id)],
            hotword_state,
        },
        Some(frame_index),
        hotword_score,
    )
}

fn materialize_survivors(
    survivors: Vec<PendingStatelessHypothesis>,
    prefix_arena: &mut TokenPrefixArena,
    alignment_arena: &mut AlignmentArena,
) -> Result<Vec<ActiveStatelessHypothesis>> {
    if survivors.is_empty() {
        bail!("stateless RNNT beam search produced no hypotheses");
    }
    Ok(survivors
        .into_iter()
        .map(|candidate| {
            let prefix_id = match candidate.prefix {
                PendingPrefix::Existing(prefix_id) => prefix_id,
                PendingPrefix::New { parent, token_id } => {
                    prefix_arena.intern_child(parent, token_id)
                }
            };
            let alignment_id = candidate
                .emitted_frame
                .map_or(candidate.source_alignment_id, |frame| {
                    alignment_arena.push(candidate.source_alignment_id, frame)
                });
            ActiveStatelessHypothesis {
                score: candidate.score,
                prefix_id,
                alignment_id,
                hotword_state: candidate.state.hotword_state,
            }
        })
        .collect())
}

fn pending_ranking_order(
    left: &PendingStatelessHypothesis,
    right: &PendingStatelessHypothesis,
    normalization: StatelessRnntLengthNormalization,
) -> std::cmp::Ordering {
    ranking_score(right.score, right.state.token_count, normalization)
        .total_cmp(&ranking_score(
            left.score,
            left.state.token_count,
            normalization,
        ))
        .then_with(|| right.score.total_cmp(&left.score))
        .then_with(|| pending_path_order(left, right))
}

fn pending_path_order(
    left: &PendingStatelessHypothesis,
    right: &PendingStatelessHypothesis,
) -> std::cmp::Ordering {
    left.source_index
        .cmp(&right.source_index)
        .then_with(|| left.token_id.cmp(&right.token_id))
}

fn log_softmax_in_place(values: &mut [f32]) {
    let maximum = values
        .iter()
        .copied()
        .max_by(f32::total_cmp)
        .unwrap_or(f32::NEG_INFINITY);
    let log_sum = row_log_normalizer_from_maximum(values, maximum);
    for value in values {
        *value -= log_sum;
    }
}

fn row_log_normalizer_from_maximum(values: &[f32], maximum: f32) -> f32 {
    values
        .iter()
        .map(|value| (*value - maximum).exp())
        .sum::<f32>()
        .ln()
        + maximum
}

fn row_log_normalizers(
    logits: &[f32],
    vocab_size: usize,
    epsilon: Option<f32>,
    maxima: Option<&[f32]>,
) -> (Vec<f32>, usize, usize) {
    let mut evaluated = 0;
    let mut skipped = 0;
    let normalizers = logits
        .chunks_exact(vocab_size)
        .enumerate()
        .map(|(row_index, row)| {
            let maximum = maxima.map_or_else(
                || {
                    row.iter()
                        .copied()
                        .max_by(f32::total_cmp)
                        .unwrap_or(f32::NEG_INFINITY)
                },
                |maxima| maxima[row_index],
            );
            if let Some(epsilon) = epsilon {
                let cutoff = epsilon.ln();
                let mut sum = 0.0_f32;
                for &value in row {
                    let difference = value - maximum;
                    if difference < cutoff {
                        skipped += 1;
                    } else {
                        sum += difference.exp();
                        evaluated += 1;
                    }
                }
                sum.ln() + maximum
            } else {
                evaluated += row.len();
                row_log_normalizer_from_maximum(row, maximum)
            }
        })
        .collect();
    (normalizers, evaluated, skipped)
}

fn log_probability(
    logits: &[f32],
    row_log_normalizers: Option<&[f32]>,
    vocab_size: usize,
    row: usize,
    token: usize,
) -> f32 {
    let score = logits[row * vocab_size + token];
    row_log_normalizers.map_or(score, |normalizers| score - normalizers[row])
}

fn log_add_exp(left: f32, right: f32) -> f32 {
    let maximum = left.max(right);
    if maximum.is_infinite() {
        maximum
    } else {
        maximum + ((left - maximum).exp() + (right - maximum).exp()).ln()
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "bounded transcript lengths are represented in the model's f32 score domain"
)]
fn active_ranking_score(
    hypothesis: &ActiveStatelessHypothesis,
    prefix_arena: &TokenPrefixArena,
    normalization: StatelessRnntLengthNormalization,
    hotwords: Option<&HotwordContextGraph>,
) -> f32 {
    ranking_score(
        finalized_hotword_score(hypothesis, hotwords),
        prefix_arena.nodes[hypothesis.prefix_id].token_count,
        normalization,
    )
}

fn finalized_hotword_score(
    hypothesis: &ActiveStatelessHypothesis,
    hotwords: Option<&HotwordContextGraph>,
) -> f32 {
    hypothesis.score + hotwords.map_or(0.0, |graph| graph.finalize(hypothesis.hotword_state))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "bounded transcript lengths are represented in the model's f32 score domain"
)]
fn ranking_score(
    score: f32,
    token_count: usize,
    normalization: StatelessRnntLengthNormalization,
) -> f32 {
    let exponent_quarters = normalization.exponent_quarters();
    if exponent_quarters == 0 {
        return score;
    }
    let length = (token_count + 2) as f32;
    score / length.powf(f32::from(exponent_quarters) / 4.0)
}
