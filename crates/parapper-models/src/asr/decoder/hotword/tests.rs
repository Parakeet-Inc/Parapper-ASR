use super::{HotwordContextGraph, HotwordEntry, HotwordPathKind, HotwordTokenPath};

#[test]
fn reading_normalization_accepts_full_and_half_width_katakana() {
    assert_eq!(super::normalize_reading("ﾊﾟﾗｸﾞﾗﾌ"), "ぱらぐらふ");
    assert_eq!(super::normalize_reading("パラグラフ"), "ぱらぐらふ");
    assert_eq!(super::normalize_reading("ぱらぐらふ"), "ぱらぐらふ");
}

#[test]
fn entry_graph_applies_phrase_multiplier_only_on_completion() {
    let graph = HotwordContextGraph::from_token_paths(
        vec![HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 0,
            surface: "表記".to_string(),
            kind: HotwordPathKind::Reading,
            phrase_score: Some(2.0),
        }],
        0.5,
    )
    .unwrap();
    let (first, state) = graph.forward(graph.root(), 1);
    assert!((first - 0.5).abs() < 1.0e-6);
    let (last, state) = graph.forward(state, 2);
    assert!((last - (0.5 + 2.0_f32.ln())).abs() < 1.0e-6);
    assert_eq!(state, graph.root());
}

#[test]
fn phrase_multiplier_defaults_to_x100_and_entry_value_overrides_it() {
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![
            HotwordTokenPath {
                tokens: vec![1],
                entry_id: 0,
                surface: "default".to_string(),
                kind: HotwordPathKind::Surface,
                phrase_score: None,
            },
            HotwordTokenPath {
                tokens: vec![2, 3],
                entry_id: 1,
                surface: "override".to_string(),
                kind: HotwordPathKind::Surface,
                phrase_score: Some(0.5),
            },
        ],
        100.0,
    )
    .expect("positive phrase multipliers should build");

    let (default_delta, state) = graph.forward(graph.root(), 1);
    assert_eq!(state, graph.root());
    assert!((default_delta - 100.0_f32.ln()).abs() < 1.0e-6);

    let (first, state) = graph.forward(graph.root(), 2);
    let (last, state) = graph.forward(state, 3);
    assert_eq!(state, graph.root());
    assert!(
        ((first + last) - 0.5_f32.ln()).abs() < 1.0e-6,
        "an entry multiplier overrides rather than multiplies the default x100"
    );
}

#[test]
fn phrase_multiplier_prefixes_and_injection_follow_each_effective_entry_multiplier() {
    let path = |tokens: Vec<usize>, surface: &str, phrase_score: Option<f32>| HotwordTokenPath {
        tokens,
        entry_id: 0,
        surface: surface.to_string(),
        kind: HotwordPathKind::Surface,
        phrase_score,
    };
    let neutral = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![path(vec![1, 2], "neutral", Some(1.0))],
        100.0,
    )
    .expect("x1 should build");
    let (neutral_first, neutral_state) = neutral.forward(neutral.root(), 1);
    assert!(neutral_first.abs() < 1.0e-6);
    assert!(neutral.continuation_tokens(neutral_state).is_empty());

    let suppressed = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![path(vec![3, 4], "suppressed", Some(0.5))],
        100.0,
    )
    .expect("x0.5 should build");
    let (suppressed_first, suppressed_state) = suppressed.forward(suppressed.root(), 3);
    assert!(suppressed_first < 0.0);
    assert!(suppressed.continuation_tokens(suppressed_state).is_empty());

    let boosted = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![path(vec![5, 6], "boosted", None)],
        100.0,
    )
    .expect("default x100 should build");
    assert!(boosted.continuation_tokens(boosted.root()).contains(&5));
    let (boosted_first, boosted_state) = boosted.forward(boosted.root(), 5);
    assert!(boosted_first > 0.0);
    assert!(boosted.continuation_tokens(boosted_state).contains(&6));
}

#[test]
fn shared_prefix_divergence_rolls_back_to_each_phrase_multiplier_exactly() {
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![
            HotwordTokenPath {
                tokens: vec![1, 2],
                entry_id: 0,
                surface: "boosted".to_string(),
                kind: HotwordPathKind::Surface,
                phrase_score: None,
            },
            HotwordTokenPath {
                tokens: vec![1, 3],
                entry_id: 1,
                surface: "suppressed".to_string(),
                kind: HotwordPathKind::Surface,
                phrase_score: Some(0.5),
            },
        ],
        100.0,
    )
    .expect("shared prefixes should build");

    let (shared, state) = graph.forward(graph.root(), 1);
    let (low_branch, state) = graph.forward(state, 3);
    assert_eq!(state, graph.root());
    assert!(
        ((shared + low_branch) - 0.5_f32.ln()).abs() < 1.0e-6,
        "taking the low-multiplier branch must rollback the shared x100 prefix"
    );

    let (shared, state) = graph.forward(graph.root(), 1);
    let (high_branch, state) = graph.forward(state, 2);
    assert_eq!(state, graph.root());
    assert!((shared + high_branch - 100.0_f32.ln()).abs() < 1.0e-6);
}

#[test]
fn reading_match_returns_surface_and_token_span() {
    let graph = HotwordContextGraph::from_token_paths(
        vec![HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 7,
            surface: "斎藤".to_string(),
            kind: HotwordPathKind::Reading,
            phrase_score: None,
        }],
        0.5,
    )
    .unwrap();
    let matches = graph.find_matches(&[9, 1, 2, 8]);
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].start_token, 1);
    assert_eq!(matches[0].end_token, 3);
    assert_eq!(matches[0].surface, "斎藤");
}

#[test]
fn duplicate_reading_for_different_surfaces_is_rejected() {
    let paths = vec![
        HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 0,
            surface: "橋".to_string(),
            kind: HotwordPathKind::Reading,
            phrase_score: None,
        },
        HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 1,
            surface: "箸".to_string(),
            kind: HotwordPathKind::Reading,
            phrase_score: None,
        },
    ];
    assert!(HotwordContextGraph::from_token_paths(paths, 0.5).is_err());
}

#[test]
fn duplicate_surface_and_reading_path_for_different_surfaces_is_rejected() {
    let paths = vec![
        HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 0,
            surface: "さいとう".to_string(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        },
        HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 1,
            surface: "斎藤".to_string(),
            kind: HotwordPathKind::Reading,
            phrase_score: None,
        },
    ];
    assert!(HotwordContextGraph::from_token_paths(paths, 0.5).is_err());
}

#[test]
fn terminal_prefix_preserves_short_match_and_replaces_it_with_long_match() {
    let paths = vec![
        HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 0,
            surface: "東京".to_string(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        },
        HotwordTokenPath {
            tokens: vec![1, 2, 3],
            entry_id: 1,
            surface: "東京都".to_string(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        },
    ];
    let graph = HotwordContextGraph::from_token_paths(paths, 0.5).unwrap();
    for (tokens, expected) in [
        (vec![1, 2], 1.0),
        (vec![1, 2, 3], 1.5),
        (vec![1, 2, 9], 1.0),
        (vec![1], 0.0),
        (vec![1, 2, 1, 2, 3], 2.5),
    ] {
        let mut state = 0;
        let mut total = 0.0;
        for token in tokens {
            let (delta, next) = graph.forward(state, token);
            total += delta;
            state = next;
        }
        assert!((total + graph.finalize(state) - expected).abs() < 1e-5);
    }
}

#[test]
fn entry_constructor_rejects_empty_surface() {
    assert!(HotwordEntry::new("").is_err());
}

#[test]
fn longer_hotword_suppresses_recognition_but_replaces_surface_only_at_equal_or_higher_multiplier() {
    for (short, long) in [
        (100.0_f32, 0.1_f32),
        (10.0, 0.5),
        (10.0, 2.0),
        (10.0, 10.0),
        (10.0, 20.0),
        (0.5, 0.25),
        (0.5, 0.5),
    ] {
        let paths = [
            (vec![1, 2], "あみたろ", short),
            (vec![1, 2, 3, 4], "あみたろう", long),
        ]
        .into_iter()
        .enumerate()
        .map(
            |(entry_id, (tokens, surface, multiplier))| HotwordTokenPath {
                tokens,
                entry_id,
                surface: surface.into(),
                kind: HotwordPathKind::Reading,
                phrase_score: if entry_id == 0 {
                    None
                } else {
                    Some(multiplier)
                },
            },
        )
        .collect();
        let graph =
            HotwordContextGraph::from_token_paths_with_phrase_multiplier(paths, short).unwrap();
        let (_, prefix) = graph.forward(graph.root(), 1);
        let (_, prefix) = graph.forward(prefix, 2);
        assert_eq!(
            graph
                .direct_continuation_tokens(prefix)
                .any(|token| token == 3),
            long > 1.0
        );
        for tokens in [vec![1, 2, 3, 4], vec![1, 2, 3, 9], vec![1, 2]] {
            let full_match = tokens == [1, 2, 3, 4] && long >= short;
            let expected = if tokens == [1, 2, 3, 4] { long } else { short };
            let mut state = graph.root();
            let mut score = 0.0;
            for &token in &tokens {
                let (delta, next) = graph.forward(state, token);
                score += delta;
                state = next;
            }
            assert!(
                (score + graph.finalize(state) - expected.ln()).abs() < 1e-5,
                "short={short}, long={long}, tokens={tokens:?}"
            );
            assert_eq!(
                graph.find_matches(&tokens),
                vec![super::HotwordMatch {
                    start_token: 0,
                    end_token: if full_match { 4 } else { 2 },
                    entry_id: usize::from(full_match),
                    surface: if full_match {
                        "あみたろう"
                    } else {
                        "あみたろ"
                    }
                    .into(),
                    kind: HotwordPathKind::Reading,
                }]
            );
        }
    }
}

#[test]
fn streaming_bonus_matches_non_overlapping_longest_words_after_mismatch_or_eos() {
    for multiplier in [100.0_f32, 2.0, 0.5] {
        let paths: Vec<_> = [
            (vec![1, 2], "小春音", 10.0),
            (vec![1, 2, 3, 4], "小春音アミ", multiplier),
            (vec![3, 4], "アミ", 5.0),
            (vec![3], "ア", 2.0),
            (vec![2, 3], "後続語", 3.0),
        ]
        .into_iter()
        .enumerate()
        .map(|(entry_id, (tokens, surface, score))| HotwordTokenPath {
            tokens,
            entry_id,
            surface: surface.into(),
            kind: HotwordPathKind::Reading,
            phrase_score: Some(score),
        })
        .collect();
        let graph =
            HotwordContextGraph::from_token_paths_with_phrase_multiplier(paths.clone(), 100.0)
                .unwrap();
        let (first, state) = graph.forward(0, 1);
        let (short, state) = graph.forward(state, 2);
        assert!((first + short - 10.0_f32.ln()).abs() < 1e-5);
        // Low multipliers remain in the scoring graph, but do not inject
        // acoustic continuation candidates and cannot replace the short surface.
        assert_eq!(
            graph
                .direct_continuation_tokens(state)
                .any(|token| token == 3),
            multiplier > 1.0
        );
        assert_eq!(
            graph.find_matches(&[1, 2, 3, 4]),
            if multiplier >= 10.0 {
                vec![super::HotwordMatch {
                    start_token: 0,
                    end_token: 4,
                    entry_id: 1,
                    surface: "小春音アミ".into(),
                    kind: HotwordPathKind::Reading,
                }]
            } else {
                vec![
                    super::HotwordMatch {
                        start_token: 0,
                        end_token: 2,
                        entry_id: 0,
                        surface: "小春音".into(),
                        kind: HotwordPathKind::Reading,
                    },
                    super::HotwordMatch {
                        start_token: 2,
                        end_token: 4,
                        entry_id: 2,
                        surface: "アミ".into(),
                        kind: HotwordPathKind::Reading,
                    },
                ]
            }
        );
        // Exhaustive short utterances exercise nested prefixes, adjacent
        // names, failed longer matches, suffix replay, repeats and unknowns.
        // A separate batch matcher below is the scoring oracle.
        for length in 0..=6 {
            for mut code in 0..5_usize.pow(length) {
                let tokens: Vec<_> = (0..length)
                    .map(|_| {
                        let token = code % 5 + 1;
                        code /= 5;
                        token
                    })
                    .collect();
                let mut state = 0;
                let mut score = 0.0;
                for &token in &tokens {
                    let (delta, next) = graph.forward(state, token);
                    score += delta;
                    state = next;
                }
                // Independent batch oracle: scoring uses the longest token match
                // regardless of whether that path can replace the displayed surface.
                let mut expected = 0.0;
                let mut cursor = 0;
                while cursor < tokens.len() {
                    if let Some(path) = paths
                        .iter()
                        .filter(|path| tokens[cursor..].starts_with(&path.tokens))
                        .max_by_key(|path| path.tokens.len())
                    {
                        expected += path.phrase_score.unwrap().ln();
                        cursor += path.tokens.len();
                    } else {
                        cursor += 1;
                    }
                }
                assert!(
                    (score + graph.finalize(state) - expected).abs() < 1e-4,
                    "tokens={tokens:?}: actual={}, expected={expected}",
                    score + graph.finalize(state)
                );
            }
        }
    }
}

#[test]
fn rejects_empty_and_invalid_scores() {
    assert!(HotwordContextGraph::new(vec![vec![]], 1.0).is_err());
    assert!(HotwordContextGraph::new(vec![vec![1]], 0.0).is_err());
    assert!(HotwordContextGraph::new(vec![vec![1]], -1.0).is_err());
    assert!(HotwordContextGraph::new(vec![vec![1]], f32::NAN).is_err());
    assert!(HotwordContextGraph::new(vec![vec![1]], f32::INFINITY).is_err());
}

#[test]
fn duplicate_words_and_common_prefixes_share_states() {
    let graph =
        HotwordContextGraph::new(vec![vec![1, 2, 3], vec![1, 2, 3], vec![1, 2, 4]], 0.5).unwrap();
    let (first, state) = graph.forward(graph.root(), 1);
    assert!((first - 0.5).abs() < 1.0e-6);
    assert_eq!(graph.continuation_tokens(state), &[1, 2]);
    let (_, state) = graph.forward(state, 2);
    assert_eq!(graph.continuation_tokens(state), &[1, 3, 4]);
}

#[test]
fn exact_match_scores_one_token_score_per_token() {
    let graph = HotwordContextGraph::new(vec![vec![1, 2, 3]], 0.7).unwrap();
    let mut state = graph.root();
    let mut total = 0.0;
    for token in [1, 2, 3] {
        let (delta, next) = graph.forward(state, token);
        total += delta;
        state = next;
    }
    assert!((total - 2.1).abs() < 1e-6);
    assert_eq!(state, graph.root());
}

#[test]
fn phrase_multiplier_scores_completed_words_once_regardless_of_token_length() {
    let total_score = 2.0_f32;
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![
            HotwordTokenPath {
                tokens: vec![1, 2],
                entry_id: 0,
                surface: "短語".to_string(),
                kind: HotwordPathKind::Surface,
                phrase_score: None,
            },
            HotwordTokenPath {
                tokens: vec![1, 3, 4, 5],
                entry_id: 1,
                surface: "長い語".to_string(),
                kind: HotwordPathKind::Surface,
                phrase_score: None,
            },
        ],
        total_score.exp(),
    )
    .unwrap();

    for tokens in [[1, 2].as_slice(), [1, 3, 4, 5].as_slice()] {
        let mut state = graph.root();
        let mut accumulated = 0.0;
        for &token in tokens {
            let (delta, next) = graph.forward(state, token);
            accumulated += delta;
            state = next;
        }
        assert!((accumulated - total_score).abs() < 1.0e-6);
        assert_eq!(state, graph.root());
    }
}

#[test]
fn phrase_multiplier_rolls_back_shared_prefix_and_supports_suppression() {
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![HotwordTokenPath {
            tokens: vec![1, 2, 3],
            entry_id: 0,
            surface: "抑制語".to_string(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        }],
        0.5,
    )
    .unwrap();
    assert!(graph.continuation_tokens(graph.root()).is_empty());
    let (prefix, state) = graph.forward(graph.root(), 1);
    assert!(prefix < 0.0);
    let (rollback, state) = graph.forward(state, 9);
    assert!((prefix + rollback).abs() < 1.0e-6);
    assert_eq!(state, graph.root());

    let mut state = graph.root();
    let mut accumulated = 0.0;
    for token in [1, 2, 3] {
        let (delta, next) = graph.forward(state, token);
        accumulated += delta;
        state = next;
    }
    assert!((accumulated - 0.5_f32.ln()).abs() < 1.0e-6);
    assert_eq!(state, graph.root());
}

#[test]
fn neutral_phrase_multiplier_does_not_inject_acoustic_candidates() {
    let graph = HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        vec![HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 0,
            surface: "中立語".to_string(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        }],
        1.0,
    )
    .unwrap();
    assert!(graph.continuation_tokens(graph.root()).is_empty());
    let (first, state) = graph.forward(graph.root(), 1);
    let (second, state) = graph.forward(state, 2);
    assert!((first + second).abs() < 1.0e-6);
    assert_eq!(state, graph.root());
}

#[test]
fn unfinished_prefix_is_cancelled_at_finalize() {
    let graph = HotwordContextGraph::new(vec![vec![1, 2, 3]], 0.7).unwrap();
    let (first, state) = graph.forward(graph.root(), 1);
    let (second, state) = graph.forward(state, 2);
    assert!((first + second + graph.finalize(state)).abs() < 1e-6);
}

#[test]
fn mismatch_rolls_back_and_can_start_another_hotword() {
    let graph = HotwordContextGraph::new(vec![vec![1, 3], vec![2, 3]], 1.0).unwrap();
    let (_, state) = graph.forward(graph.root(), 1);
    let (rollback, state) = graph.forward(state, 2);
    assert!(rollback.abs() < 1.0e-6);
    assert_eq!(graph.continuation_tokens(state), &[1, 2, 3]);
    let (complete, state) = graph.forward(state, 3);
    assert!((complete - 1.0).abs() < 1.0e-6);
    assert_eq!(state, graph.root());
}

#[test]
fn direct_continuations_exclude_root_and_failure_fallback_branches() {
    let graph = HotwordContextGraph::new(vec![vec![1, 3], vec![2, 3]], 1.0).unwrap();
    let (_, state) = graph.forward(graph.root(), 1);

    assert_eq!(
        graph.direct_continuation_tokens(state).collect::<Vec<_>>(),
        [3]
    );
    assert_eq!(graph.continuation_tokens(state), &[1, 2, 3]);
}

#[test]
fn abab_overlap_completes_and_restarts_from_root() {
    let graph = HotwordContextGraph::new(vec![vec![1, 2, 1, 2]], 0.25).unwrap();
    let mut state = graph.root();
    let mut total = 0.0;
    for token in [1, 2, 1, 2] {
        let (delta, next) = graph.forward(state, token);
        total += delta;
        state = next;
    }
    assert!((total - 1.0).abs() < 1e-6);
    assert_eq!(state, graph.root());
    let (delta, state) = graph.forward(state, 1);
    assert!((delta - 0.25).abs() < 1e-6);
    assert_ne!(state, graph.root());
}
