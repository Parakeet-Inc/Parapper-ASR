use super::engine::{
    BLANK_ID, VOCAB_SIZE, select_tdt_static_embedding_candidate,
    tdt_hypothesis_to_transcript_with_hotwords, tokenize_parakeet_hotword_entries,
    tokenize_parakeet_hotword_text, uses_ctc_hotword_gate,
};
use super::fused_tdt::tdt_log_softmax;
use std::{collections::HashMap, path::Path};

use crate::asr::decoder::{
    hotword::{HotwordContextGraph, HotwordPathKind, HotwordTokenPath},
    tdt::NVIDIA_GREEDY_MAX_SYMBOLS_PER_STEP,
};
use anyhow::Result;

use super::{
    FusedTdtDagConfig, FusedTdtDurationExpansion, FusedTdtHotwordCandidatePolicy,
    FusedTdtHypothesis, FusedTdtStep, HybridParakeetJaOrtEngine, ParakeetJaCtcOutput,
    ParakeetJaDecodingStrategy, ctc_gate_hotword_paths, ctc_local_keyword_score, greedy_fused_tdt,
    select_ctc_anchor_candidate, variable_width_dag_fused_tdt,
    variable_width_dag_fused_tdt_with_hotword_policy, variable_width_dag_fused_tdt_with_hotwords,
};
use crate::asr::backend::HotwordEntry;

#[derive(Clone, Default, Debug, PartialEq)]
struct State(usize);

struct ScriptedNetwork {
    logits: Vec<Vec<f32>>,
    calls: usize,
}

impl FusedTdtStep for ScriptedNetwork {
    type State = State;

    fn initial_state(&self) -> Self::State {
        State::default()
    }

    fn step(
        &mut self,
        _encoder_frame: &[f32],
        _token: usize,
        state: &Self::State,
    ) -> Result<(Vec<f32>, Self::State)> {
        let value = self.logits[self.calls.min(self.logits.len() - 1)].clone();
        self.calls += 1;
        Ok((value, State(state.0 + 1)))
    }
}

fn logits(token: usize, duration: usize) -> Vec<f32> {
    let mut values = vec![-10.0; 3 + 5];
    values[token] = 5.0;
    values[3 + duration] = 5.0;
    values
}

#[test]
fn greedy_uses_nvidia_ten_symbol_guard_and_commits_only_nonblank_state() {
    let mut network = ScriptedNetwork {
        logits: (0..NVIDIA_GREEDY_MAX_SYMBOLS_PER_STEP)
            .map(|index| {
                if index == 4 {
                    logits(2, 0)
                } else {
                    logits(0, 0)
                }
            })
            .collect(),
        calls: 0,
    };
    let decoded = greedy_fused_tdt(&mut network, &[0.0], 1, 1, 2).unwrap();

    assert_eq!(decoded.token_ids, vec![0, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(decoded.timestamps, vec![0; 9]);
    assert_eq!(decoded.durations, vec![0; 9]);
    assert_eq!(decoded.state, State(9));
    assert_eq!(decoded.last_frame, 1);
    assert_eq!(network.calls, NVIDIA_GREEDY_MAX_SYMBOLS_PER_STEP);
}

#[test]
fn greedy_duration_skips_encoder_frames_and_reports_start_timestamp() {
    let mut network = ScriptedNetwork {
        logits: vec![logits(1, 2), logits(2, 1)],
        calls: 0,
    };
    let decoded = greedy_fused_tdt(&mut network, &[0.0, 0.0, 0.0], 3, 1, 2).unwrap();
    assert_eq!(decoded.token_ids, vec![1]);
    assert_eq!(decoded.timestamps, vec![0]);
    assert_eq!(decoded.durations, vec![2]);
    assert_eq!(decoded.last_frame, 3);
    assert_eq!(decoded.state, State(1));
}

#[test]
fn greedy_rejects_a_mismatched_joint_width() {
    struct WrongWidth;
    impl FusedTdtStep for WrongWidth {
        type State = ();

        fn initial_state(&self) -> Self::State {}

        fn step(
            &mut self,
            _encoder_frame: &[f32],
            _token: usize,
            (): &Self::State,
        ) -> Result<(Vec<f32>, Self::State)> {
            Ok((vec![0.0; 4], ()))
        }
    }
    let error = greedy_fused_tdt(&mut WrongWidth, &[0.0], 1, 1, 2)
        .unwrap_err()
        .to_string();
    assert!(error.contains("expected 3 token and 5 duration logits"));
}

#[test]
fn dag_keeps_every_positive_duration_instead_of_duration_argmax() {
    let mut values = vec![-100.0; 3 + 5];
    values[0] = 5.0;
    values[1] = -100.0;
    values[2] = -100.0;
    values[3] = -10.0;
    values[4] = 4.0;
    values[5] = 3.9;
    values[6] = 3.8;
    values[7] = 3.7;
    let mut network = ScriptedNetwork {
        logits: vec![values],
        calls: 0,
    };

    let result = variable_width_dag_fused_tdt(
        &mut network,
        &[0.0],
        1,
        1,
        2,
        FusedTdtDagConfig {
            beam_size: 4,
            max_symbols_per_step: 10,
            duration_expansion: FusedTdtDurationExpansion::All,
        },
    )
    .unwrap();

    assert_eq!(
        result
            .hypotheses
            .iter()
            .map(|hypothesis| hypothesis.durations.as_slice())
            .collect::<Vec<_>>(),
        vec![&[1][..], &[2][..], &[3][..], &[4][..]]
    );
    assert!(
        result
            .hypotheses
            .iter()
            .all(|hypothesis| hypothesis.token_ids == [0] && hypothesis.timestamps == [0])
    );
}

#[test]
fn dag_hotword_continuation_can_recover_a_token_below_acoustic_top_k() {
    let mut values = vec![-10.0; 3 + 5];
    values[0] = 3.0;
    values[1] = 0.0;
    values[2] = -10.0;
    values[3 + 1] = 5.0;
    let config = FusedTdtDagConfig {
        beam_size: 1,
        max_symbols_per_step: 10,
        duration_expansion: FusedTdtDurationExpansion::Argmax,
    };
    let mut baseline_network = ScriptedNetwork {
        logits: vec![values.clone()],
        calls: 0,
    };
    let baseline =
        variable_width_dag_fused_tdt(&mut baseline_network, &[0.0], 1, 1, 2, config).unwrap();
    assert_eq!(baseline.hypotheses[0].token_ids, [0]);

    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![HotwordTokenPath {
            tokens: vec![1],
            entry_id: 0,
            surface: "語".to_string(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        }],
        100.0,
    )
    .unwrap();
    let mut hotword_network = ScriptedNetwork {
        logits: vec![values],
        calls: 0,
    };
    let biased = variable_width_dag_fused_tdt_with_hotwords(
        &mut hotword_network,
        &[0.0],
        1,
        1,
        2,
        config,
        &graph,
    )
    .unwrap();
    assert_eq!(biased.hypotheses[0].token_ids, [1]);
}

#[test]
fn dag_scores_short_name_at_eos_and_replaces_it_when_full_name_completes() {
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        [(vec![0], 10.0), (vec![0, 1], 100.0), (vec![1], 5.0)]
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
    let config = FusedTdtDagConfig {
        beam_size: 1,
        max_symbols_per_step: 10,
        duration_expansion: FusedTdtDurationExpansion::Argmax,
    };
    for (tokens, expected_bonus) in [(vec![0], 10.0_f32.ln()), (vec![0, 1], 100.0_f32.ln())] {
        let values: Vec<_> = tokens.iter().map(|&token| logits(token, 1)).collect();
        let frames = vec![0.0; tokens.len()];
        let mut baseline_network = ScriptedNetwork {
            logits: values.clone(),
            calls: 0,
        };
        let baseline = variable_width_dag_fused_tdt(
            &mut baseline_network,
            &frames,
            frames.len(),
            1,
            2,
            config,
        )
        .unwrap();
        let mut network = ScriptedNetwork {
            logits: values,
            calls: 0,
        };
        let biased = variable_width_dag_fused_tdt_with_hotwords(
            &mut network,
            &frames,
            frames.len(),
            1,
            2,
            config,
            &graph,
        )
        .unwrap();
        assert_eq!(biased.hypotheses[0].token_ids, tokens);
        assert_eq!(
            biased.hypotheses[0].timestamps,
            baseline.hypotheses[0].timestamps
        );
        assert!(
            (biased.hypotheses[0].score - baseline.hypotheses[0].score - expected_bonus).abs()
                < 1e-5
        );
    }
}

#[test]
fn completed_reading_path_is_rendered_as_the_registered_kanji_surface() {
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 0,
            surface: "国頭".to_owned(),
            kind: HotwordPathKind::Reading,
            phrase_score: None,
        }],
        1.0,
    )
    .unwrap();
    let hypothesis = FusedTdtHypothesis {
        score: 0.0,
        token_ids: vec![3, 1, 2, 4],
        timestamps: vec![0, 5, 6, 8],
        durations: vec![1, 1, 2, 1],
        state: State::default(),
        last_frame: 9,
    };

    let transcript = tdt_hypothesis_to_transcript_with_hotwords(
        &["", "くに", "がみ", "沖縄県", "村"].map(str::to_owned),
        &hypothesis,
        &graph,
    )
    .unwrap();

    assert_eq!(transcript.text, "沖縄県国頭村");
    assert_eq!(
        transcript
            .tokens
            .iter()
            .map(|token| token.text.as_str())
            .collect::<Vec<_>>(),
        ["沖縄県", "国頭", "村"]
    );
    assert!((transcript.tokens[1].start_sec.unwrap() - 0.4).abs() < 1.0e-6);
    assert!((transcript.tokens[1].duration_sec.unwrap() - 0.24).abs() < 1.0e-6);
}

#[test]
fn direct_pre_topk_recovers_a_hotword_without_expanding_the_retained_width() {
    let mut values = vec![-10.0; 4 + 5];
    values[0] = 2.0;
    values[1] = 0.0;
    values[3] = 3.0;
    values[4 + 1] = 5.0;
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![HotwordTokenPath {
            tokens: vec![1],
            entry_id: 0,
            surface: "固有名詞".to_owned(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        }],
        100.0,
    )
    .unwrap();
    let mut network = ScriptedNetwork {
        logits: vec![values],
        calls: 0,
    };

    let result = variable_width_dag_fused_tdt_with_hotword_policy(
        &mut network,
        &[0.0],
        1,
        1,
        3,
        FusedTdtDagConfig {
            beam_size: 1,
            max_symbols_per_step: 10,
            duration_expansion: FusedTdtDurationExpansion::Argmax,
        },
        &graph,
        FusedTdtHotwordCandidatePolicy::DirectPreTopK { acoustic_top_k: 2 },
    )
    .unwrap();

    assert_eq!(result.hypotheses[0].token_ids, [1]);
    assert_eq!(result.stats.generated_candidates, 1);
    assert_eq!(result.stats.max_active_width, 1);
}

#[test]
fn direct_pre_topk_injects_only_paths_with_multiplier_above_one() {
    let path = |token, surface: &str, phrase_score| HotwordTokenPath {
        tokens: vec![token],
        entry_id: token,
        surface: surface.to_owned(),
        kind: HotwordPathKind::Surface,
        phrase_score,
    };
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![
            path(0, "neutral", Some(1.0)),
            path(1, "suppressed", Some(0.5)),
            path(2, "boosted", None),
        ],
        100.0,
    )
    .unwrap();
    assert_eq!(
        graph
            .direct_continuation_tokens(graph.root())
            .collect::<Vec<_>>(),
        vec![2]
    );
    let mut values = vec![-10.0; 4 + 5];
    values[0] = -2.0;
    values[1] = -3.0;
    values[2] = -1.0;
    values[3] = 0.0;
    values[4 + 1] = 5.0;
    let mut network = ScriptedNetwork {
        logits: vec![values],
        calls: 0,
    };

    let result = variable_width_dag_fused_tdt_with_hotword_policy(
        &mut network,
        &[0.0],
        1,
        1,
        3,
        FusedTdtDagConfig {
            beam_size: 1,
            max_symbols_per_step: 10,
            duration_expansion: FusedTdtDurationExpansion::Argmax,
        },
        &graph,
        FusedTdtHotwordCandidatePolicy::DirectPreTopK { acoustic_top_k: 1 },
    )
    .unwrap();

    let emitted = result
        .hypotheses
        .iter()
        .filter_map(|hypothesis| hypothesis.token_ids.first().copied())
        .collect::<Vec<_>>();
    assert_eq!(emitted, vec![2]);
    assert_eq!(result.stats.generated_candidates, 1);
}

#[test]
fn dag_removes_an_incomplete_hotword_prefix_bonus_at_utterance_end() {
    let mut values = vec![-10.0; 3 + 5];
    values[0] = 3.0;
    values[1] = 0.0;
    values[2] = -10.0;
    values[3 + 1] = 5.0;
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![HotwordTokenPath {
            tokens: vec![1, 0],
            entry_id: 0,
            surface: "word".into(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        }],
        100.0,
    )
    .unwrap();
    let mut network = ScriptedNetwork {
        logits: vec![values],
        calls: 0,
    };
    let result = variable_width_dag_fused_tdt_with_hotwords(
        &mut network,
        &[0.0],
        1,
        1,
        2,
        FusedTdtDagConfig {
            beam_size: 2,
            max_symbols_per_step: 10,
            duration_expansion: FusedTdtDurationExpansion::Argmax,
        },
        &graph,
    )
    .unwrap();

    let incomplete = result
        .hypotheses
        .iter()
        .find(|hypothesis| hypothesis.token_ids == [1])
        .unwrap();
    let expected_without_hotword = tdt_log_softmax(&[3.0, 0.0, -10.0])[1];
    assert!((incomplete.score - expected_without_hotword).abs() < 1.0e-5);
}

#[test]
fn static_embedding_can_select_a_close_lower_acoustic_candidate() {
    let candidate = |score, token| FusedTdtHypothesis {
        score,
        token_ids: vec![token],
        timestamps: vec![0],
        durations: vec![1],
        state: State::default(),
        last_frame: 1,
    };
    let hypotheses = [candidate(-1.0, 0), candidate(-1.1, 1)];

    assert_eq!(
        select_tdt_static_embedding_candidate(&hypotheses, &[0.0, 1.0]).unwrap(),
        1
    );
    assert_eq!(
        select_tdt_static_embedding_candidate(&hypotheses, &[0.5, 0.5]).unwrap(),
        0
    );
}

#[test]
fn ctc_keyword_gate_requires_local_order_and_a_blank_between_repeated_tokens() {
    let frames = 5;
    let vocab = 4;
    let blank = 3;
    let mut posteriors = vec![-5.0; frames * vocab];
    for frame in 0..frames {
        posteriors[frame * vocab + 2] = 0.0;
    }
    posteriors[vocab] = -0.1;
    posteriors[2 * vocab + blank] = -0.2;
    posteriors[3 * vocab + 1] = -0.1;
    posteriors[3 * vocab] = -0.1;

    let ordered = ctc_local_keyword_score(&posteriors, frames, vocab, blank, &[0, 1], 3).unwrap();
    let reversed = ctc_local_keyword_score(&posteriors, frames, vocab, blank, &[1, 0], 3).unwrap();
    let too_distant =
        ctc_local_keyword_score(&posteriors, frames, vocab, blank, &[0, 1], 1).unwrap();
    let repeated = ctc_local_keyword_score(&posteriors, frames, vocab, blank, &[0, 0], 3).unwrap();

    assert!(ordered > reversed);
    assert!(ordered > too_distant);
    assert!((repeated - -0.2).abs() < 1.0e-6);
}

#[test]
fn ctc_anchor_similarity_can_select_a_close_second_best_path() {
    assert_eq!(
        select_ctc_anchor_candidate(&[-1.0, -1.1], &[0.0, 1.0], 0.1).unwrap(),
        1
    );
    assert_eq!(
        select_ctc_anchor_candidate(&[-1.0, -1.1], &[0.5, 0.5], 1.0).unwrap(),
        0
    );
    assert_eq!(
        select_ctc_anchor_candidate(&[-1.0, -1.1], &[0.0, 1.0], 0.0).unwrap(),
        0
    );
}

#[test]
fn ctc_gate_retains_all_aliases_of_an_acoustically_supported_entry() {
    let mut values = vec![-5.0; 3 * VOCAB_SIZE];
    for frame in 0..3 {
        values[frame * VOCAB_SIZE + BLANK_ID] = 0.0;
    }
    values[10] = -0.1;
    values[VOCAB_SIZE + 11] = -0.1;
    let output = ParakeetJaCtcOutput { values, frames: 3 };
    let paths = vec![
        HotwordTokenPath {
            tokens: vec![10, 11],
            entry_id: 0,
            surface: "supported".into(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        },
        HotwordTokenPath {
            tokens: vec![12, 13],
            entry_id: 0,
            surface: "supported".into(),
            kind: HotwordPathKind::Reading,
            phrase_score: None,
        },
        HotwordTokenPath {
            tokens: vec![20, 21],
            entry_id: 1,
            surface: "unsupported".into(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        },
    ];

    let retained = ctc_gate_hotword_paths(&output, &paths, -1.0, 2).unwrap();

    assert_eq!(retained, paths[..2]);
}

#[test]
fn dag_rejects_zero_width_and_zero_duration_zero_guard() {
    let mut network = ScriptedNetwork {
        logits: vec![logits(0, 1)],
        calls: 0,
    };
    let zero_width = variable_width_dag_fused_tdt(
        &mut network,
        &[0.0],
        1,
        1,
        2,
        FusedTdtDagConfig {
            beam_size: 0,
            max_symbols_per_step: 10,
            duration_expansion: FusedTdtDurationExpansion::All,
        },
    )
    .unwrap_err();
    let zero_guard = variable_width_dag_fused_tdt(
        &mut network,
        &[0.0],
        1,
        1,
        2,
        FusedTdtDagConfig {
            beam_size: 2,
            max_symbols_per_step: 0,
            duration_expansion: FusedTdtDurationExpansion::All,
        },
    )
    .unwrap_err();

    assert!(
        zero_width
            .to_string()
            .contains("beam size must be positive")
    );
    assert!(
        zero_guard
            .to_string()
            .contains("max symbols per step must be positive")
    );
}

#[test]
fn hybrid_rejects_encoder_and_decoder_thread_counts_before_loading_artifacts() {
    let missing = Path::new("missing-parakeet-ja-model");
    let encoder_error =
        HybridParakeetJaOrtEngine::new(missing, 0, 1, ParakeetJaDecodingStrategy::CtcGreedy)
            .err()
            .expect("zero encoder threads must be rejected")
            .to_string();
    let decoder_error =
        HybridParakeetJaOrtEngine::new(missing, 1, 0, ParakeetJaDecodingStrategy::TdtGreedy)
            .err()
            .expect("zero decoder threads must be rejected")
            .to_string();

    assert!(encoder_error.contains("encoder thread count must be greater than zero"));
    assert!(decoder_error.contains("decoder thread count must be greater than zero"));
}

#[test]
fn ctc_hotword_gate_is_not_required_without_an_enabled_hotword() {
    assert!(!uses_ctc_hotword_gate(0, Some(-5.0)));
    assert!(!uses_ctc_hotword_gate(1, None));
    assert!(uses_ctc_hotword_gate(1, Some(-5.0)));
}

#[test]
fn hotword_tokenization_preserves_surface_and_normalized_reading_paths() {
    let tokens = ["斎", "藤", "さ", "い", "と", "う", "サ", "イ", "ト", "ウ"]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let paths = tokenize_parakeet_hotword_entries(
        &[HotwordEntry {
            surface: "斎藤".into(),
            readings: vec!["サイﾄウ".into()],
            phrase_score: None,
        }],
        &tokens,
    )
    .unwrap();

    assert_eq!(paths.len(), 3);
    assert_eq!(paths[0].tokens, vec![0, 1]);
    assert_eq!(paths[1].tokens, vec![2, 3, 4, 5]);
    assert_eq!(paths[2].tokens, vec![6, 7, 8, 9]);
}

#[test]
fn hotword_tokenization_keeps_character_and_multi_character_piece_paths() {
    let mut tokens = (0..424)
        .map(|id| format!("unused-{id}"))
        .collect::<Vec<_>>();
    tokens[10] = "か".into();
    tokens[11] = "な".into();
    tokens[174] = "かな".into();
    tokens[423] = "ざ".into();
    tokens[52] = "わ".into();
    tokens[20] = "カ".into();
    tokens[21] = "ナ".into();
    tokens[22] = "ザ".into();
    tokens[23] = "ワ".into();
    tokens[175] = "カナ".into();
    let paths = tokenize_parakeet_hotword_entries(
        &[HotwordEntry {
            surface: "かなざわ".into(),
            readings: vec!["かなざわ".into()],
            phrase_score: None,
        }],
        &tokens,
    )
    .unwrap();

    let surface_paths = paths
        .iter()
        .filter(|path| path.kind == HotwordPathKind::Surface)
        .map(|path| path.tokens.as_slice())
        .collect::<Vec<_>>();
    let reading_paths = paths
        .iter()
        .filter(|path| path.kind == HotwordPathKind::Reading)
        .map(|path| path.tokens.as_slice())
        .collect::<Vec<_>>();
    assert!(surface_paths.contains(&[10, 11, 423, 52].as_slice()));
    assert!(surface_paths.contains(&[174, 423, 52].as_slice()));
    assert!(reading_paths.contains(&[174, 423, 52].as_slice()));
    assert!(reading_paths.contains(&[175, 22, 23].as_slice()));
}

#[test]
fn hotword_piece_segmentation_is_bounded_and_deterministic() {
    let tokens = ["あ", "ああ", "あああ", "ああああ"]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let token_ids = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), id))
        .collect::<HashMap<_, _>>();

    let first =
        tokenize_parakeet_hotword_text("ああああああああ", &tokens, &token_ids, "surface").unwrap();
    let second =
        tokenize_parakeet_hotword_text("ああああああああ", &tokens, &token_ids, "surface").unwrap();

    assert_eq!(first, second);
    assert_eq!(first.len(), 8);
    assert_eq!(first[0], vec![0; 8]);
}

#[test]
fn sentencepiece_boundary_piece_is_admitted_only_at_hotword_start() {
    // The pinned vocabulary contains both marker-free Japanese pieces
    // (`かな 174`) and word-boundary pieces (`▁この 114`). The latter may
    // begin a hotword but must not be injected into its textual interior.
    let tokens = ["あ", "い", "▁い"]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let token_ids = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), id))
        .collect::<HashMap<_, _>>();

    let internal = tokenize_parakeet_hotword_text("あい", &tokens, &token_ids, "surface").unwrap();
    let at_start = tokenize_parakeet_hotword_text("い", &tokens, &token_ids, "surface").unwrap();

    assert!(!internal.contains(&vec![0, 2]));
    assert!(at_start.contains(&vec![2]));
}
