use super::network::{FusedTdtHypothesis, FusedTdtStep, split_logits};
use crate::decoder::{hotword::HotwordContextGraph, tdt::TDT_DURATIONS};
use anyhow::{Result, bail};
use std::sync::Arc;

/// CPU-oriented sparse frame-bucket TDT beam configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedTdtDagConfig {
    /// Maximum number of merged hypotheses retained in one encoder-frame bucket.
    pub beam_size: usize,
    /// Safety guard for consecutive duration-0 emissions at one frame.
    pub max_symbols_per_step: usize,
    /// Whether every duration is expanded or only the most likely duration is retained.
    pub duration_expansion: FusedTdtDurationExpansion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedTdtDurationExpansion {
    All,
    Argmax,
}

/// Controls how hotword token arcs enter each TDT hypothesis expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedTdtHotwordCandidatePolicy {
    /// Existing diagnostic behavior: retain acoustic top-k and append every
    /// reachable hotword continuation before the frame bucket is pruned.
    InjectedAll,
    /// NeMo-style fixed token width: form a wider acoustic shortlist, add only
    /// direct trie children, apply context scores, then retain `beam_size`
    /// tokens including blank before duration expansion.
    DirectPreTopK { acoustic_top_k: usize },
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::asr::backend::parakeet_ja) struct FusedTdtDagStats {
    pub(in crate::asr::backend::parakeet_ja) generated_candidates: usize,
    pub(in crate::asr::backend::parakeet_ja) max_active_width: usize,
}

/// N-best output from one DAG search.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedTdtDagResult<S> {
    pub hypotheses: Vec<FusedTdtHypothesis<S>>,
    #[cfg(test)]
    pub(in crate::asr::backend::parakeet_ja) stats: FusedTdtDagStats,
}

#[derive(Clone)]
pub(super) struct FusedTdtDagNode<S> {
    pub(super) score: f32,
    pub(super) sequence_hash: u64,
    pub(super) emitted_count: usize,
    pub(super) last_token: Option<usize>,
    pub(super) state: Arc<S>,
    pub(super) frame: usize,
    pub(super) history: Option<usize>,
    pub(super) symbols_since_advance: usize,
    pub(super) hotword_state: usize,
}

struct FusedTdtHistoryNode {
    parent: Option<usize>,
    token: usize,
    timestamp: usize,
    duration: usize,
}

/// Runs a variable-width frame-bucket DAG over the configured TDT durations.
///
/// `beam_size` is a per-bucket upper bound, not a fixed tensor width. Duplicate
/// `(token-sequence hash, frame)` nodes are log-sum-exp merged and a bucket is
/// never refilled after merging. `All` branches every retained non-blank token
/// over all model durations and blank over every positive duration. `Argmax`
/// retains one duration per token candidate; blank uses the best positive
/// duration because blank with duration zero cannot advance the search.
///
/// # Errors
///
/// Returns an error for an invalid encoder/configuration or a fused network
/// failure.
#[allow(
    clippy::too_many_lines,
    reason = "candidate generation, same-frame waves, and future buckets form one search invariant"
)]
pub fn variable_width_dag_fused_tdt<N: FusedTdtStep>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    blank_id: usize,
    config: FusedTdtDagConfig,
) -> Result<FusedTdtDagResult<N::State>> {
    variable_width_dag_fused_tdt_inner(
        network,
        encoder,
        frames,
        encoder_dim,
        blank_id,
        config,
        None,
        FusedTdtHotwordCandidatePolicy::InjectedAll,
    )
}

/// Runs the variable-width TDT DAG while scoring and retaining configured
/// hotword continuations that fall below the normal acoustic token top-k.
///
/// # Errors
///
/// Returns an error for an invalid encoder/configuration or a fused network
/// failure.
pub fn variable_width_dag_fused_tdt_with_hotwords<N: FusedTdtStep>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    blank_id: usize,
    config: FusedTdtDagConfig,
    hotwords: &HotwordContextGraph,
) -> Result<FusedTdtDagResult<N::State>> {
    variable_width_dag_fused_tdt_inner(
        network,
        encoder,
        frames,
        encoder_dim,
        blank_id,
        config,
        Some(hotwords),
        FusedTdtHotwordCandidatePolicy::InjectedAll,
    )
}

/// Runs fixed-width pre-Top-K hotword candidate admission.
///
/// # Errors
///
/// Returns an error for invalid widths, encoder/configuration mismatches, or
/// a fused network failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the diagnostic decoder mirrors the existing tensor-shape API and adds one search policy"
)]
pub fn variable_width_dag_fused_tdt_with_hotword_policy<N: FusedTdtStep>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    blank_id: usize,
    config: FusedTdtDagConfig,
    hotwords: &HotwordContextGraph,
    policy: FusedTdtHotwordCandidatePolicy,
) -> Result<FusedTdtDagResult<N::State>> {
    variable_width_dag_fused_tdt_inner(
        network,
        encoder,
        frames,
        encoder_dim,
        blank_id,
        config,
        Some(hotwords),
        policy,
    )
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "candidate generation, same-frame waves, and future buckets form one search invariant"
)]
fn variable_width_dag_fused_tdt_inner<N: FusedTdtStep>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    blank_id: usize,
    config: FusedTdtDagConfig,
    hotwords: Option<&HotwordContextGraph>,
    hotword_candidate_policy: FusedTdtHotwordCandidatePolicy,
) -> Result<FusedTdtDagResult<N::State>> {
    if frames == 0 || encoder_dim == 0 || encoder.len() != frames * encoder_dim {
        bail!("invalid fused TDT encoder shape");
    }
    if encoder.iter().any(|value| !value.is_finite()) {
        bail!("fused TDT encoder contains a non-finite value");
    }
    if config.beam_size == 0 {
        bail!("fused TDT DAG beam size must be positive");
    }
    if config.max_symbols_per_step == 0 {
        bail!("fused TDT DAG max symbols per step must be positive");
    }
    if let FusedTdtHotwordCandidatePolicy::DirectPreTopK { acoustic_top_k } =
        hotword_candidate_policy
    {
        if hotwords.is_none() {
            bail!("direct pre-Top-K hotword policy requires a context graph");
        }
        if acoustic_top_k < config.beam_size {
            bail!("direct pre-Top-K acoustic width must be at least the retained beam size");
        }
    }

    let root = FusedTdtDagNode {
        score: 0.0,
        sequence_hash: FNV_OFFSET_BASIS,
        emitted_count: 0,
        last_token: None,
        state: Arc::new(network.initial_state()),
        frame: 0,
        history: None,
        symbols_since_advance: 0,
        hotword_state: hotwords.map_or(0, HotwordContextGraph::root),
    };
    let mut buckets = vec![Vec::new(); frames];
    buckets[0].push(root);
    let mut completed = Vec::new();
    let mut history = Vec::new();
    #[cfg(test)]
    let mut stats = FusedTdtDagStats::default();

    for time in 0..frames {
        let mut wave =
            merge_and_prune_dag_nodes(std::mem::take(&mut buckets[time]), config.beam_size);
        while !wave.is_empty() {
            #[cfg(test)]
            {
                stats.max_active_width = stats.max_active_width.max(wave.len());
            }
            let encoder_frames = wave
                .iter()
                .map(|_| {
                    (0..encoder_dim)
                        .map(|feature| encoder[feature * frames + time])
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let tokens = wave
                .iter()
                .map(|node| node.last_token.unwrap_or(blank_id))
                .collect::<Vec<_>>();
            let frontier_states = wave
                .iter()
                .map(|node| node.state.as_ref())
                .collect::<Vec<_>>();
            let outputs = network.step_batch(&encoder_frames, &tokens, &frontier_states)?;
            if outputs.len() != wave.len() {
                bail!("fused TDT batch returned the wrong hypothesis count");
            }

            let mut same_frame = Vec::new();
            for (node, (logits, predicted_state)) in wave.into_iter().zip(outputs) {
                let (token_logits, duration_logits) = split_logits(&logits, blank_id + 1)?;
                let token_log_probs = tdt_log_softmax(token_logits);
                let duration_log_probs = tdt_log_softmax(duration_logits);
                let token_candidates = match hotword_candidate_policy {
                    FusedTdtHotwordCandidatePolicy::InjectedAll => {
                        let mut acoustic =
                            tdt_top_k(&token_log_probs[..blank_id], config.beam_size);
                        if let Some(graph) = hotwords {
                            for &token in graph.continuation_tokens(node.hotword_state) {
                                if token < blank_id
                                    && !acoustic.iter().any(|&(candidate, _)| candidate == token)
                                {
                                    acoustic.push((token, token_log_probs[token]));
                                }
                            }
                        }
                        acoustic
                            .into_iter()
                            .map(|(token, token_score)| {
                                let (hotword_score, hotword_state) = hotwords
                                    .map_or((0.0, node.hotword_state), |graph| {
                                        graph.forward(node.hotword_state, token)
                                    });
                                (token, token_score, hotword_score, hotword_state)
                            })
                            .collect::<Vec<_>>()
                    }
                    FusedTdtHotwordCandidatePolicy::DirectPreTopK { acoustic_top_k } => {
                        let graph = hotwords.expect("validated direct pre-Top-K graph");
                        let mut acoustic = tdt_top_k(&token_log_probs, acoustic_top_k);
                        for token in graph.direct_continuation_tokens(node.hotword_state) {
                            if token < blank_id
                                && !acoustic.iter().any(|&(candidate, _)| candidate == token)
                            {
                                acoustic.push((token, token_log_probs[token]));
                            }
                        }
                        let mut adjusted = acoustic
                            .into_iter()
                            .map(|(token, token_score)| {
                                let (hotword_score, hotword_state) = if token == blank_id {
                                    (0.0, node.hotword_state)
                                } else {
                                    graph.forward(node.hotword_state, token)
                                };
                                (token, token_score, hotword_score, hotword_state)
                            })
                            .collect::<Vec<_>>();
                        adjusted.sort_by(|left, right| {
                            (right.1 + right.2)
                                .total_cmp(&(left.1 + left.2))
                                .then_with(|| left.0.cmp(&right.0))
                        });
                        adjusted.truncate(config.beam_size);
                        adjusted
                    }
                };
                let nonblank_durations =
                    tdt_duration_candidates(&duration_log_probs, config.duration_expansion, true);
                let blank_durations =
                    tdt_duration_candidates(&duration_log_probs, config.duration_expansion, false);
                let predicted_state = Arc::new(predicted_state);

                for (token, token_score, hotword_score, hotword_state) in token_candidates {
                    if token == blank_id {
                        for &(duration_index, duration_score) in &blank_durations {
                            let duration = TDT_DURATIONS[duration_index];
                            let child = FusedTdtDagNode {
                                score: node.score + token_score + duration_score,
                                sequence_hash: node.sequence_hash,
                                emitted_count: node.emitted_count,
                                last_token: node.last_token,
                                state: Arc::clone(&node.state),
                                frame: time + duration,
                                history: node.history,
                                symbols_since_advance: 0,
                                hotword_state: node.hotword_state,
                            };
                            #[cfg(test)]
                            {
                                stats.generated_candidates += 1;
                            }
                            push_dag_child(
                                child,
                                frames,
                                time,
                                &mut same_frame,
                                &mut buckets,
                                &mut completed,
                            );
                        }
                        continue;
                    }
                    for &(duration_index, duration_score) in &nonblank_durations {
                        let duration = TDT_DURATIONS[duration_index];
                        let symbols_since_advance = if duration == 0 {
                            node.symbols_since_advance + 1
                        } else {
                            0
                        };
                        if duration == 0 && symbols_since_advance >= config.max_symbols_per_step {
                            continue;
                        }
                        let next_frame = time + duration;
                        let history_id = history.len();
                        history.push(FusedTdtHistoryNode {
                            parent: node.history,
                            token,
                            timestamp: time,
                            duration,
                        });
                        let child = FusedTdtDagNode {
                            score: node.score + token_score + duration_score + hotword_score,
                            sequence_hash: update_sequence_hash(node.sequence_hash, token),
                            emitted_count: node.emitted_count + 1,
                            last_token: Some(token),
                            state: Arc::clone(&predicted_state),
                            frame: next_frame,
                            history: Some(history_id),
                            symbols_since_advance,
                            hotword_state,
                        };
                        #[cfg(test)]
                        {
                            stats.generated_candidates += 1;
                        }
                        push_dag_child(
                            child,
                            frames,
                            time,
                            &mut same_frame,
                            &mut buckets,
                            &mut completed,
                        );
                    }
                }

                if hotword_candidate_policy == FusedTdtHotwordCandidatePolicy::InjectedAll {
                    for &(duration_index, duration_score) in &blank_durations {
                        let duration = TDT_DURATIONS[duration_index];
                        let child = FusedTdtDagNode {
                            score: node.score + token_log_probs[blank_id] + duration_score,
                            sequence_hash: node.sequence_hash,
                            emitted_count: node.emitted_count,
                            last_token: node.last_token,
                            state: Arc::clone(&node.state),
                            frame: time + duration,
                            history: node.history,
                            symbols_since_advance: 0,
                            hotword_state: node.hotword_state,
                        };
                        #[cfg(test)]
                        {
                            stats.generated_candidates += 1;
                        }
                        push_dag_child(
                            child,
                            frames,
                            time,
                            &mut same_frame,
                            &mut buckets,
                            &mut completed,
                        );
                    }
                }
            }
            wave = merge_and_prune_dag_nodes(same_frame, config.beam_size);
        }
    }

    if let Some(graph) = hotwords {
        for node in &mut completed {
            node.score += graph.finalize(node.hotword_state);
            node.hotword_state = graph.root();
        }
    }
    let mut finalists = merge_and_prune_dag_nodes(completed, config.beam_size);
    finalists.sort_by(|left, right| {
        dag_normalized_score(right)
            .total_cmp(&dag_normalized_score(left))
            .then_with(|| right.score.total_cmp(&left.score))
            .then_with(|| left.sequence_hash.cmp(&right.sequence_hash))
    });
    let hypotheses = finalists
        .iter()
        .map(|node| dag_node_to_hypothesis(node, &history))
        .collect();
    Ok(FusedTdtDagResult {
        hypotheses,
        #[cfg(test)]
        stats,
    })
}

pub(super) const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn update_sequence_hash(hash: u64, token: usize) -> u64 {
    (hash ^ (token as u64).wrapping_add(1)).wrapping_mul(FNV_PRIME)
}

fn push_dag_child<S>(
    child: FusedTdtDagNode<S>,
    frames: usize,
    current_frame: usize,
    same_frame: &mut Vec<FusedTdtDagNode<S>>,
    buckets: &mut [Vec<FusedTdtDagNode<S>>],
    completed: &mut Vec<FusedTdtDagNode<S>>,
) {
    if child.frame == current_frame {
        same_frame.push(child);
    } else if child.frame < frames {
        buckets[child.frame].push(child);
    } else {
        completed.push(child);
    }
}

pub(super) fn merge_and_prune_dag_nodes<S>(
    mut nodes: Vec<FusedTdtDagNode<S>>,
    beam_size: usize,
) -> Vec<FusedTdtDagNode<S>> {
    nodes.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.sequence_hash.cmp(&right.sequence_hash))
            .then_with(|| left.emitted_count.cmp(&right.emitted_count))
            .then_with(|| left.symbols_since_advance.cmp(&right.symbols_since_advance))
    });
    nodes.truncate(beam_size);
    let mut merged: Vec<FusedTdtDagNode<S>> = Vec::with_capacity(nodes.len());
    for node in nodes {
        if let Some(existing) = merged.iter_mut().find(|candidate| {
            candidate.sequence_hash == node.sequence_hash && candidate.frame == node.frame
        }) {
            debug_assert_eq!(existing.emitted_count, node.emitted_count);
            debug_assert_eq!(existing.hotword_state, node.hotword_state);
            existing.score = dag_log_add_exp(existing.score, node.score);
            existing.symbols_since_advance = existing
                .symbols_since_advance
                .min(node.symbols_since_advance);
        } else {
            merged.push(node);
        }
    }
    merged
}

fn dag_node_to_hypothesis<S: Clone>(
    node: &FusedTdtDagNode<S>,
    history: &[FusedTdtHistoryNode],
) -> FusedTdtHypothesis<S> {
    let mut token_ids = Vec::with_capacity(node.emitted_count);
    let mut timestamps = Vec::with_capacity(node.emitted_count);
    let mut durations = Vec::with_capacity(node.emitted_count);
    let mut cursor = node.history;
    while let Some(index) = cursor {
        let edge = &history[index];
        token_ids.push(edge.token);
        timestamps.push(edge.timestamp);
        durations.push(edge.duration);
        cursor = edge.parent;
    }
    token_ids.reverse();
    timestamps.reverse();
    durations.reverse();
    FusedTdtHypothesis {
        score: node.score,
        token_ids,
        timestamps,
        durations,
        state: node.state.as_ref().clone(),
        last_frame: node.frame,
    }
}

fn dag_normalized_score<S>(node: &FusedTdtDagNode<S>) -> f32 {
    node.score / (node.emitted_count + 1) as f32
}

fn dag_log_add_exp(left: f32, right: f32) -> f32 {
    let maximum = left.max(right);
    maximum + ((left - maximum).exp() + (right - maximum).exp()).ln()
}

pub(in crate::asr::backend::parakeet_ja) fn tdt_log_softmax(values: &[f32]) -> Vec<f32> {
    let maximum = values
        .iter()
        .copied()
        .max_by(f32::total_cmp)
        .unwrap_or(f32::NEG_INFINITY);
    let log_sum = values
        .iter()
        .map(|value| (*value - maximum).exp())
        .sum::<f32>()
        .ln()
        + maximum;
    values.iter().map(|value| value - log_sum).collect()
}

fn tdt_top_k(values: &[f32], count: usize) -> Vec<(usize, f32)> {
    let mut indexed = values.iter().copied().enumerate().collect::<Vec<_>>();
    indexed.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    indexed.truncate(count.min(indexed.len()));
    indexed
}

pub(super) fn tdt_duration_candidates(
    log_probs: &[f32],
    expansion: FusedTdtDurationExpansion,
    allow_zero: bool,
) -> Vec<(usize, f32)> {
    let start = usize::from(!allow_zero);
    match expansion {
        FusedTdtDurationExpansion::All => {
            log_probs.iter().copied().enumerate().skip(start).collect()
        }
        FusedTdtDurationExpansion::Argmax => log_probs
            .iter()
            .copied()
            .enumerate()
            .skip(start)
            .max_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| right.0.cmp(&left.0))
            })
            .into_iter()
            .collect(),
    }
}
