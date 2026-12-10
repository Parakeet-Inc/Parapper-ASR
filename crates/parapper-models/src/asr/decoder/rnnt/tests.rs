use anyhow::Result;

use super::super::hotword::HotwordContextGraph;
use super::beam::top_emitting_tokens;

use super::{
    RnntNetwork, StatelessRnntBeamConfig, StatelessRnntCompactScores,
    StatelessRnntLengthNormalization, StatelessRnntNetwork, StatelessRnntPruning,
    StatelessRnntScoreNormalization, StatelessRnntSearchProfile, StatelessRnntTopTokenAlgorithm,
    greedy_rnnt, modified_beam_search_stateless,
    modified_beam_search_stateless_profiled_with_search_options,
    modified_beam_search_stateless_with_config,
    modified_beam_search_stateless_with_config_and_profile,
    modified_beam_search_stateless_with_hotwords_and_search_options,
};

struct Network {
    calls: usize,
    blank_id: usize,
}

impl RnntNetwork for Network {
    type State = usize;
    fn vocabulary_size(&self) -> usize {
        2
    }
    fn initial_state(&self) -> usize {
        0
    }
    fn predictor(&mut self, _token: usize, state: &usize) -> Result<(Vec<f32>, usize)> {
        Ok((vec![0.0], state + 1))
    }
    fn joiner(&mut self, _frame: &[f32], _prediction: &[f32]) -> Result<Vec<f32>> {
        self.calls += 1;
        let best = if self.calls % 2 == 1 {
            1 - self.blank_id
        } else {
            self.blank_id
        };
        let mut logits = vec![1.0; self.vocabulary_size()];
        logits[best] = 2.0;
        Ok(logits)
    }
}

#[test]
fn rnnt_commits_state_only_for_nonblank_and_offsets_streaming_timestamps() {
    for blank_id in [0, 1] {
        let mut network = Network { calls: 0, blank_id };
        let first = greedy_rnnt(&mut network, &[0.0, 0.0], 2, 1, blank_id, 10, None).unwrap();
        assert_eq!(first.token_ids, vec![1 - blank_id; 2]);
        assert_eq!(first.timestamps, vec![0, 1]);
        assert_eq!(first.state, 2);
        let second = greedy_rnnt(&mut network, &[0.0], 1, 1, blank_id, 10, Some(first)).unwrap();
        assert_eq!(second.token_ids, vec![1 - blank_id; 3]);
        assert_eq!(second.timestamps, vec![0, 1, 2]);
        assert_eq!(second.state, 3);
    }
}

struct StatelessNetwork;

impl StatelessRnntNetwork for StatelessNetwork {
    fn logits(&mut self, encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        let first_frame = encoder_frame[0] == 0.0;
        Ok(contexts
            .iter()
            .flat_map(|context| {
                if first_frame {
                    [-10.0, 2.0, 1.8]
                } else if context[1] == 2 {
                    [5.0, 0.0, 0.0]
                } else {
                    [-5.0, -5.0, -5.0]
                }
            })
            .collect())
    }
}

#[test]
fn modified_beam_keeps_a_lower_local_token_when_it_wins_after_the_next_frame() {
    let mut network = StatelessNetwork;
    let hypotheses =
        modified_beam_search_stateless(&mut network, &[0.0, 1.0], 2, 1, 3, 0, 4).unwrap();

    assert_eq!(hypotheses[0].token_ids, vec![2]);
    assert_eq!(hypotheses[0].timestamps, vec![0]);
    assert!(hypotheses[0].score > hypotheses[1].score);
}

#[test]
fn profiled_search_preserves_hypotheses_and_counts_every_scored_logit() {
    let config = StatelessRnntBeamConfig::model_reference(4, 0);
    let mut reference_network = StatelessNetwork;
    let reference = modified_beam_search_stateless_with_config(
        &mut reference_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
    )
    .unwrap();

    let mut profiled_network = StatelessNetwork;
    let mut profile = StatelessRnntSearchProfile::default();
    let profiled = modified_beam_search_stateless_with_config_and_profile(
        &mut profiled_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
        &mut profile,
    )
    .unwrap();

    assert_eq!(profile.frames, 2);
    assert!(profile.network_context_rows > 0);
    assert_eq!(profile.logit_values, profile.network_context_rows * 3);
    assert!(profile.candidates_generated >= profiled.len());
    assert_eq!(profiled, reference);
}

#[test]
fn cutoff_and_heap_top_tokens_preserve_tied_score_beam_hypotheses() {
    let config = StatelessRnntBeamConfig::model_reference(4, 0);
    let mut reference_network = EqualAlignmentNetwork;
    let reference = modified_beam_search_stateless_with_config(
        &mut reference_network,
        &[0.0, 1.0, 2.0],
        3,
        1,
        2,
        0,
        config,
    )
    .unwrap();

    for algorithm in [
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntTopTokenAlgorithm::WorstFirstHeap,
    ] {
        let mut network = EqualAlignmentNetwork;
        let mut profile = StatelessRnntSearchProfile::default();
        let hypotheses = modified_beam_search_stateless_profiled_with_search_options(
            &mut network,
            &[0.0, 1.0, 2.0],
            3,
            1,
            2,
            0,
            config,
            algorithm,
            StatelessRnntScoreNormalization::SparseLogNormalizer,
            &mut profile,
        )
        .unwrap();

        assert_eq!(hypotheses, reference, "algorithm={algorithm:?}");
    }
}

#[test]
fn every_top_token_algorithm_orders_ties_and_excludes_non_emitting_tokens() {
    let row = [100.0, 3.0, 2.0, 3.0, 1.0, 3.0];
    let expected = vec![(1, 3.0), (3, 3.0), (5, 3.0), (4, 1.0)];

    for algorithm in [
        StatelessRnntTopTokenAlgorithm::BinarySearch,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntTopTokenAlgorithm::WorstFirstHeap,
    ] {
        assert_eq!(
            top_emitting_tokens(&row, 0, Some(2), 4, algorithm),
            expected,
            "algorithm={algorithm:?}"
        );
    }
}

#[test]
fn sparse_log_normalizer_preserves_beam_scores_tokens_and_timestamps() {
    let config = StatelessRnntBeamConfig::model_reference(4, 0);
    let mut full_network = StatelessNetwork;
    let mut full_profile = StatelessRnntSearchProfile::default();
    let full = modified_beam_search_stateless_profiled_with_search_options(
        &mut full_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::FullLogSoftmax,
        &mut full_profile,
    )
    .unwrap();

    let mut sparse_network = StatelessNetwork;
    let mut sparse_profile = StatelessRnntSearchProfile::default();
    let sparse = modified_beam_search_stateless_profiled_with_search_options(
        &mut sparse_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::SparseLogNormalizer,
        &mut sparse_profile,
    )
    .unwrap();

    assert_eq!(sparse, full);
}

#[test]
fn precomputed_log_probabilities_skip_scalar_normalization_and_preserve_search() {
    let config = StatelessRnntBeamConfig::model_reference(4, 0);
    let mut reference_network = StatelessNetwork;
    let mut reference_profile = StatelessRnntSearchProfile::default();
    let reference = modified_beam_search_stateless_profiled_with_search_options(
        &mut reference_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::SparseLogNormalizer,
        &mut reference_profile,
    )
    .unwrap();

    let mut normalized_network = PrecomputedLogProbabilityNetwork;
    let mut precomputed_profile = StatelessRnntSearchProfile::default();
    let precomputed = modified_beam_search_stateless_profiled_with_search_options(
        &mut normalized_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::PrecomputedLogProbabilities,
        &mut precomputed_profile,
    )
    .unwrap();

    assert_eq!(precomputed, reference);
    assert_eq!(precomputed_profile.log_softmax, std::time::Duration::ZERO);
}

struct PrecomputedLogProbabilityNetwork;

impl StatelessRnntNetwork for PrecomputedLogProbabilityNetwork {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the test fixture mirrors the production f64 accumulator followed by f32 scores"
    )]
    fn logits(&mut self, encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        let mut logits = StatelessNetwork.logits(encoder_frame, contexts)?;
        for row in logits.chunks_exact_mut(3) {
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let normalizer = row
                .iter()
                .map(|score| f64::from(*score - maximum).exp())
                .sum::<f64>()
                .ln() as f32
                + maximum;
            for score in row {
                *score -= normalizer;
            }
        }
        Ok(logits)
    }
}

struct CompactPrecomputedNetwork {
    saw_exact_prefix_gather: bool,
}

impl StatelessRnntNetwork for CompactPrecomputedNetwork {
    fn supports_compact_log_probabilities(&self) -> bool {
        true
    }

    fn logits(&mut self, _encoder_frame: &[f32], _contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        anyhow::bail!("dense vocabulary output must not be requested")
    }

    fn compact_log_probabilities(
        &mut self,
        encoder_frame: &[f32],
        contexts: &[[i64; 2]],
        requested_token_ids: &[Vec<usize>],
        emitting_limit: usize,
        blank_id: usize,
        additional_non_emitting_id: Option<usize>,
    ) -> Result<Option<StatelessRnntCompactScores>> {
        self.saw_exact_prefix_gather |= requested_token_ids
            .iter()
            .any(|tokens| tokens.iter().any(|&token| token != blank_id));
        let dense = PrecomputedLogProbabilityNetwork.logits(encoder_frame, contexts)?;
        let top_tokens = dense
            .chunks_exact(3)
            .map(|row| {
                top_emitting_tokens(
                    row,
                    blank_id,
                    additional_non_emitting_id,
                    emitting_limit,
                    StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
                )
            })
            .collect::<Vec<_>>();
        let requested_scores = dense
            .chunks_exact(3)
            .zip(requested_token_ids)
            .map(|(row, tokens)| tokens.iter().map(|&token| row[token]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let top_count = top_tokens.iter().map(Vec::len).sum::<usize>();
        let requested_count = requested_scores.iter().map(Vec::len).sum::<usize>();
        Ok(Some(StatelessRnntCompactScores {
            top_tokens,
            requested_scores,
            network_output_bytes: (top_count + requested_count) * std::mem::size_of::<f32>()
                + top_count * std::mem::size_of::<i64>(),
        }))
    }
}

#[test]
fn compact_top_k_and_dynamic_gather_preserve_exact_prefix_recombination_without_dense_rows() {
    let config = StatelessRnntBeamConfig::model_reference(4, 0);
    let mut dense_network = PrecomputedLogProbabilityNetwork;
    let mut dense_profile = StatelessRnntSearchProfile::default();
    let dense = modified_beam_search_stateless_profiled_with_search_options(
        &mut dense_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::PrecomputedLogProbabilities,
        &mut dense_profile,
    )
    .unwrap();

    let mut compact_network = CompactPrecomputedNetwork {
        saw_exact_prefix_gather: false,
    };
    let mut compact_profile = StatelessRnntSearchProfile::default();
    let compact = modified_beam_search_stateless_profiled_with_search_options(
        &mut compact_network,
        &[0.0, 1.0],
        2,
        1,
        3,
        0,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::PrecomputedLogProbabilities,
        &mut compact_profile,
    )
    .unwrap();

    assert_eq!(compact, dense);
    assert!(compact_network.saw_exact_prefix_gather);
    assert_eq!(
        compact_profile.top_token_selection,
        std::time::Duration::ZERO
    );
}

struct HotwordCompactNetwork {
    requested_below_acoustic_top_k: bool,
}

impl StatelessRnntNetwork for HotwordCompactNetwork {
    fn supports_compact_log_probabilities(&self) -> bool {
        true
    }

    fn logits(&mut self, _encoder_frame: &[f32], _contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        anyhow::bail!("hotword compact test must not request dense logits")
    }

    fn compact_log_probabilities(
        &mut self,
        encoder_frame: &[f32],
        contexts: &[[i64; 2]],
        requested_token_ids: &[Vec<usize>],
        emitting_limit: usize,
        blank_id: usize,
        additional_non_emitting_id: Option<usize>,
    ) -> Result<Option<StatelessRnntCompactScores>> {
        let second_frame = encoder_frame[0] > 0.5;
        let dense = contexts
            .iter()
            .flat_map(|context| {
                if second_frame && context[1] == 3 {
                    [-0.4, -0.5, -0.6, -2.0, -2.0]
                } else {
                    [-0.2, -0.3, -0.4, -2.0, -2.1]
                }
            })
            .collect::<Vec<_>>();
        let top_tokens = dense
            .chunks_exact(5)
            .map(|row| {
                top_emitting_tokens(
                    row,
                    blank_id,
                    additional_non_emitting_id,
                    emitting_limit,
                    StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
                )
            })
            .collect::<Vec<_>>();
        self.requested_below_acoustic_top_k |=
            requested_token_ids
                .iter()
                .zip(&top_tokens)
                .any(|(requested, top)| {
                    requested.iter().any(|token| {
                        (*token == 3 || *token == 4)
                            && !top.iter().any(|&(top_token, _)| top_token == *token)
                    })
                });
        let requested_scores = dense
            .chunks_exact(5)
            .zip(requested_token_ids)
            .map(|(row, tokens)| tokens.iter().map(|&token| row[token]).collect())
            .collect::<Vec<Vec<f32>>>();
        Ok(Some(StatelessRnntCompactScores {
            network_output_bytes: 0,
            top_tokens,
            requested_scores,
        }))
    }
}

#[test]
fn hotword_outgoing_tokens_enter_the_beam_below_acoustic_top_k() {
    let graph = HotwordContextGraph::new(vec![vec![3, 4]], 2.0).unwrap();
    let config = StatelessRnntBeamConfig {
        beam_size: 2,
        pruning: StatelessRnntPruning::FullPrefix,
        final_length_normalization: StatelessRnntLengthNormalization::Raw,
        ..StatelessRnntBeamConfig::model_reference(2, 0)
    };
    let mut network = HotwordCompactNetwork {
        requested_below_acoustic_top_k: false,
    };

    let hypotheses = modified_beam_search_stateless_with_hotwords_and_search_options(
        &mut network,
        &[0.0, 1.0],
        2,
        1,
        5,
        0,
        config,
        &graph,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::PrecomputedLogProbabilities,
    )
    .unwrap();

    assert!(network.requested_below_acoustic_top_k);
    assert_eq!(hypotheses[0].token_ids, vec![3, 4]);
}

#[test]
fn epsilon_normalizers_skip_negligible_terms_without_changing_the_transcript() {
    let config = StatelessRnntBeamConfig::model_reference(2, 0);
    let mut reference_network = NegligibleTailNetwork;
    let mut reference_profile = StatelessRnntSearchProfile::default();
    let reference = modified_beam_search_stateless_profiled_with_search_options(
        &mut reference_network,
        &[0.0],
        1,
        1,
        4,
        0,
        config,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::SparseLogNormalizer,
        &mut reference_profile,
    )
    .unwrap();

    for normalization in [
        StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e8,
        StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e7,
        StatelessRnntScoreNormalization::SparseLogNormalizerEpsilon1e6,
    ] {
        let mut network = NegligibleTailNetwork;
        let mut profile = StatelessRnntSearchProfile::default();
        let hypotheses = modified_beam_search_stateless_profiled_with_search_options(
            &mut network,
            &[0.0],
            1,
            1,
            4,
            0,
            config,
            StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
            normalization,
            &mut profile,
        )
        .unwrap();

        assert_eq!(
            hypotheses
                .iter()
                .map(|hypothesis| (&hypothesis.token_ids, &hypothesis.timestamps))
                .collect::<Vec<_>>(),
            reference
                .iter()
                .map(|hypothesis| (&hypothesis.token_ids, &hypothesis.timestamps))
                .collect::<Vec<_>>(),
            "normalization={normalization:?}"
        );
        assert!(profile.scalar_exp_terms_skipped > 0);
        assert_eq!(
            profile.scalar_exp_terms_evaluated + profile.scalar_exp_terms_skipped,
            profile.logit_values
        );
    }
}

struct NegligibleTailNetwork;

impl StatelessRnntNetwork for NegligibleTailNetwork {
    fn logits(&mut self, _encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        Ok(contexts
            .iter()
            .flat_map(|_| [-40.0, 0.0, -0.1, -30.0])
            .collect())
    }
}

#[test]
fn modified_beam_rejects_zero_width_before_calling_the_network() {
    let mut network = StatelessNetwork;
    let error = modified_beam_search_stateless(&mut network, &[0.0], 1, 1, 3, 0, 0).unwrap_err();

    assert_eq!(error.to_string(), "RNNT beam size must be positive");
}

struct EqualAlignmentNetwork;

impl StatelessRnntNetwork for EqualAlignmentNetwork {
    fn logits(&mut self, _encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        Ok(contexts.iter().flat_map(|_| [0.0, 0.0]).collect())
    }
}

struct LengthBiasedNetwork;

impl StatelessRnntNetwork for LengthBiasedNetwork {
    fn logits(&mut self, _encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        Ok(contexts.iter().flat_map(|_| [0.0, -0.2]).collect())
    }
}

#[test]
fn search_and_final_length_normalization_choose_the_expected_transcript() {
    let cases = [
        (
            1,
            StatelessRnntLengthNormalization::Raw,
            StatelessRnntLengthNormalization::Raw,
            Vec::new(),
        ),
        (
            1,
            StatelessRnntLengthNormalization::PerToken,
            StatelessRnntLengthNormalization::PerToken,
            vec![1],
        ),
        (
            2,
            StatelessRnntLengthNormalization::Raw,
            StatelessRnntLengthNormalization::PerToken,
            vec![1],
        ),
    ];
    for (beam_size, search_normalization, final_normalization, expected) in cases {
        let mut network = LengthBiasedNetwork;
        let config = StatelessRnntBeamConfig {
            beam_size,
            pruning: StatelessRnntPruning::FullPrefix,
            search_length_normalization: search_normalization,
            final_length_normalization: final_normalization,
            ..StatelessRnntBeamConfig::model_reference(beam_size, 0)
        };

        let hypotheses =
            modified_beam_search_stateless_with_config(&mut network, &[0.0], 1, 1, 2, 0, config)
                .unwrap();

        assert_eq!(
            hypotheses[0].token_ids, expected,
            "search={search_normalization:?}, final={final_normalization:?}"
        );
    }
}

#[test]
fn same_token_sequence_logadds_early_and_late_emission_and_keeps_stable_alignment() {
    let mut network = EqualAlignmentNetwork;

    let hypotheses =
        modified_beam_search_stateless(&mut network, &[0.0, 1.0], 2, 1, 2, 0, 2).unwrap();

    assert_eq!(hypotheses[0].token_ids, vec![1]);
    assert_eq!(hypotheses[0].timestamps, vec![1]);
    assert!((hypotheses[0].score + std::f32::consts::LN_2).abs() < 1.0e-6);
}

struct ConvergingStateNetwork {
    contexts_by_frame: Vec<Vec<[i64; 2]>>,
}

impl StatelessRnntNetwork for ConvergingStateNetwork {
    fn logits(&mut self, _encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        let frame = self.contexts_by_frame.len();
        self.contexts_by_frame.push(contexts.to_vec());
        Ok(contexts
            .iter()
            .flat_map(|_| match frame {
                0 => [-20.0, 2.0, 1.9, -20.0],
                1 => [-20.0, -20.0, -20.0, 2.0],
                2 => [-20.0, -20.0, 2.0, -20.0],
                _ => [2.0, -20.0, -20.0, -20.0],
            })
            .collect())
    }
}

#[test]
fn same_length_histories_with_same_two_token_state_expand_only_the_higher_score_leaf() {
    let mut network = ConvergingStateNetwork {
        contexts_by_frame: Vec::new(),
    };

    let hypotheses =
        modified_beam_search_stateless(&mut network, &[0.0, 1.0, 2.0, 3.0], 4, 1, 4, 0, 4).unwrap();

    assert_eq!(
        network.contexts_by_frame[3]
            .iter()
            .filter(|&&context| context == [3, 2])
            .count(),
        1
    );
    assert_eq!(hypotheses[0].token_ids, vec![1, 3, 2]);
    assert_eq!(hypotheses[0].timestamps, vec![0, 1, 2]);
    assert!(
        !hypotheses
            .iter()
            .any(|hypothesis| hypothesis.token_ids == [2, 3, 2])
    );
}

#[test]
fn rnnt_scores_short_name_at_eos_and_replaces_it_when_full_name_completes() {
    use super::super::hotword::{HotwordPathKind, HotwordTokenPath};
    struct NameNetwork;
    impl StatelessRnntNetwork for NameNetwork {
        fn logits(&mut self, encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
            let values = if encoder_frame[0] == 0.0 {
                [-20.0, 5.0, -20.0]
            } else {
                [-20.0, -20.0, 5.0]
            };
            Ok(contexts.iter().flat_map(|_| values).collect())
        }
    }
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        [(vec![1], 10.0), (vec![1, 2], 100.0), (vec![2], 5.0)]
            .into_iter()
            .enumerate()
            .map(|(entry_id, (tokens, multiplier))| HotwordTokenPath {
                tokens,
                entry_id,
                surface: format!("name-{entry_id}"),
                kind: HotwordPathKind::Surface,
                phrase_score: Some(multiplier),
            })
            .collect(),
        100.0,
    )
    .unwrap();
    let config = StatelessRnntBeamConfig {
        final_length_normalization: StatelessRnntLengthNormalization::Raw,
        ..StatelessRnntBeamConfig::model_reference(1, 0)
    };
    for (frames, tokens, expected_bonus) in [
        (vec![0.0], vec![1], 10.0_f32.ln()),
        (vec![0.0, 1.0], vec![1, 2], 100.0_f32.ln()),
    ] {
        let baseline = modified_beam_search_stateless_with_config(
            &mut NameNetwork,
            &frames,
            frames.len(),
            1,
            3,
            0,
            config,
        )
        .unwrap();
        let biased = modified_beam_search_stateless_with_hotwords_and_search_options(
            &mut NameNetwork,
            &frames,
            frames.len(),
            1,
            3,
            0,
            config,
            &graph,
            StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
            StatelessRnntScoreNormalization::SparseLogNormalizer,
        )
        .unwrap();
        assert_eq!(biased[0].token_ids, tokens);
        assert_eq!(biased[0].timestamps, baseline[0].timestamps);
        assert!((biased[0].score - baseline[0].score - expected_bonus).abs() < 1e-5);
    }
}

#[test]
fn hotword_state_keeps_histories_with_the_same_acoustic_state_distinct() {
    let mut network = ConvergingStateNetwork {
        contexts_by_frame: Vec::new(),
    };
    let graph = HotwordContextGraph::new(vec![vec![1, 3, 2, 1]], 0.1).unwrap();
    let config = StatelessRnntBeamConfig {
        beam_size: 8,
        final_length_normalization: StatelessRnntLengthNormalization::Raw,
        ..StatelessRnntBeamConfig::model_reference(8, 0)
    };

    let hypotheses = modified_beam_search_stateless_with_hotwords_and_search_options(
        &mut network,
        &[0.0, 1.0, 2.0],
        3,
        1,
        4,
        0,
        config,
        &graph,
        StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
        StatelessRnntScoreNormalization::SparseLogNormalizer,
    )
    .unwrap();

    let token_sequences = hypotheses
        .iter()
        .map(|hypothesis| hypothesis.token_ids.as_slice())
        .collect::<Vec<_>>();
    assert!(token_sequences.contains(&[1, 3, 2].as_slice()));
    assert!(token_sequences.contains(&[2, 3, 2].as_slice()));
}

#[test]
fn repeated_tokens_keep_different_emission_counts_while_sharing_one_network_context() {
    struct RepeatedTokenNetwork {
        contexts_by_frame: Vec<Vec<[i64; 2]>>,
    }

    impl StatelessRnntNetwork for RepeatedTokenNetwork {
        fn logits(&mut self, _encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
            self.contexts_by_frame.push(contexts.to_vec());
            Ok(contexts.iter().flat_map(|_| [0.0, 0.0]).collect())
        }
    }

    let mut network = RepeatedTokenNetwork {
        contexts_by_frame: Vec::new(),
    };
    let hypotheses =
        modified_beam_search_stateless(&mut network, &[0.0; 4], 4, 1, 2, 0, 8).unwrap();

    assert!(
        hypotheses
            .iter()
            .any(|hypothesis| hypothesis.token_ids == [1, 1])
    );
    assert!(
        hypotheses
            .iter()
            .any(|hypothesis| hypothesis.token_ids == [1, 1, 1])
    );
    assert_eq!(
        network.contexts_by_frame[3]
            .iter()
            .filter(|&&context| context == [1, 1])
            .count(),
        1
    );
}

struct ContextRecordingNetwork {
    seen: Vec<Vec<[i64; 2]>>,
}

impl StatelessRnntNetwork for ContextRecordingNetwork {
    fn logits(&mut self, _encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        self.seen.push(contexts.to_vec());
        Ok(contexts.iter().flat_map(|_| [2.0, 1.0]).collect())
    }
}

#[test]
fn configured_initial_context_is_the_predictor_input_for_the_first_frame() {
    let mut network = ContextRecordingNetwork { seen: Vec::new() };
    let config = StatelessRnntBeamConfig {
        initial_context: [-1, 0],
        ..StatelessRnntBeamConfig::model_reference(2, 0)
    };

    modified_beam_search_stateless_with_config(&mut network, &[0.0], 1, 1, 2, 0, config).unwrap();

    assert_eq!(network.seen[0], vec![[-1, 0]]);
}

#[test]
fn configured_unknown_token_is_non_emitting_and_combines_with_blank() {
    let mut network = ContextRecordingNetwork { seen: Vec::new() };
    let config = StatelessRnntBeamConfig {
        additional_non_emitting_id: Some(1),
        pruning: StatelessRnntPruning::FullPrefix,
        ..StatelessRnntBeamConfig::model_reference(2, 0)
    };

    let hypotheses =
        modified_beam_search_stateless_with_config(&mut network, &[0.0], 1, 1, 2, 0, config)
            .unwrap();

    assert_eq!(hypotheses.len(), 1);
    assert!(hypotheses[0].token_ids.is_empty());
    assert!((hypotheses[0].score - 0.0).abs() < 1.0e-6);
}

#[test]
fn full_prefix_pruning_retains_distinct_histories_with_the_same_predictor_state() {
    let mut network = ConvergingStateNetwork {
        contexts_by_frame: Vec::new(),
    };
    let config = StatelessRnntBeamConfig {
        pruning: StatelessRnntPruning::FullPrefix,
        deduplicate_contexts: false,
        ..StatelessRnntBeamConfig::model_reference(4, 0)
    };

    let hypotheses = modified_beam_search_stateless_with_config(
        &mut network,
        &[0.0, 1.0, 2.0, 3.0],
        4,
        1,
        4,
        0,
        config,
    )
    .unwrap();

    let token_sequences = hypotheses
        .iter()
        .map(|hypothesis| hypothesis.token_ids.as_slice())
        .collect::<Vec<_>>();
    assert!(token_sequences.contains(&[1, 3, 2].as_slice()));
    assert!(token_sequences.contains(&[2, 3, 2].as_slice()));
    assert_eq!(
        network.contexts_by_frame[3]
            .iter()
            .filter(|&&context| context == [3, 2])
            .count(),
        2
    );
}

#[test]
fn sherpa_pruning_does_not_refill_paths_after_blank_and_unknown_merge() {
    struct MergeOrderNetwork;
    impl StatelessRnntNetwork for MergeOrderNetwork {
        fn logits(&mut self, _encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
            Ok(contexts.iter().flat_map(|_| [2.0, 1.9, 1.8]).collect())
        }
    }

    let mut full_prefix_network = MergeOrderNetwork;
    let full_prefix = StatelessRnntBeamConfig {
        additional_non_emitting_id: Some(1),
        pruning: StatelessRnntPruning::FullPrefix,
        ..StatelessRnntBeamConfig::model_reference(2, 0)
    };
    let full_prefix_hypotheses = modified_beam_search_stateless_with_config(
        &mut full_prefix_network,
        &[0.0],
        1,
        1,
        3,
        0,
        full_prefix,
    )
    .unwrap();

    let mut sherpa_network = MergeOrderNetwork;
    let sherpa = StatelessRnntBeamConfig {
        additional_non_emitting_id: Some(1),
        pruning: StatelessRnntPruning::Sherpa,
        ..StatelessRnntBeamConfig::model_reference(2, 0)
    };
    let sherpa_hypotheses =
        modified_beam_search_stateless_with_config(&mut sherpa_network, &[0.0], 1, 1, 3, 0, sherpa)
            .unwrap();

    assert_eq!(full_prefix_hypotheses.len(), 2);
    assert_eq!(full_prefix_hypotheses[1].token_ids, vec![2]);
    assert_eq!(sherpa_hypotheses.len(), 1);
    assert!(sherpa_hypotheses[0].token_ids.is_empty());
}

#[test]
fn sherpa_pruning_rejects_search_time_length_ranking_it_cannot_reproduce() {
    let mut network = EqualAlignmentNetwork;
    let config = StatelessRnntBeamConfig {
        pruning: StatelessRnntPruning::Sherpa,
        search_length_normalization: StatelessRnntLengthNormalization::PerToken,
        ..StatelessRnntBeamConfig::model_reference(2, 0)
    };

    let error =
        modified_beam_search_stateless_with_config(&mut network, &[0.0], 1, 1, 2, 0, config)
            .unwrap_err();

    assert_eq!(
        error.to_string(),
        "sherpa-compatible pruning supports raw search ranking only"
    );
}
