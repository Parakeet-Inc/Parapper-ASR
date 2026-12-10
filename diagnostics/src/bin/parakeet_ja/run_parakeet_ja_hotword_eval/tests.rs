use std::{collections::HashMap, path::PathBuf};

use parapper_models::asr::decoder::hotword::{HotwordContextGraph, HotwordPathKind};

use super::{
    args::{Args, CandidatePolicy, PathSet},
    fixture::{CorpusHotwords, HotwordFixture, HotwordReadingPath, build_hotword_paths},
};

#[test]
fn surface_readings_adds_pronunciation_as_an_alternative_path_for_the_same_entry() {
    let corpus = CorpusHotwords {
        fixed_hotwords: vec!["固有名詞".to_owned()],
        parakeet_tdt_token_ids: HashMap::from([("固有名詞".to_owned(), vec![10, 11])]),
        parakeet_tdt_reading_paths: HashMap::from([(
            "固有名詞".to_owned(),
            vec![HotwordReadingPath {
                reading: "こゆうめいし".to_owned(),
                token_ids: vec![20, 21, 22],
            }],
        )]),
        oracle_by_utterance: HashMap::new(),
    };

    let surface = build_hotword_paths(&corpus, PathSet::Surface).unwrap();
    assert_eq!(surface.len(), 1);
    assert_eq!(surface[0].kind, HotwordPathKind::Surface);
    assert_eq!(surface[0].tokens, [10, 11]);

    let with_readings = build_hotword_paths(&corpus, PathSet::SurfaceReadings).unwrap();
    assert_eq!(with_readings.len(), 2);
    assert_eq!(with_readings[0].entry_id, with_readings[1].entry_id);
    assert_eq!(with_readings[1].kind, HotwordPathKind::Reading);
    assert_eq!(with_readings[1].surface, "固有名詞");
    assert_eq!(with_readings[1].tokens, [20, 21, 22]);
}

#[test]
fn proper_noun_fixture_gives_every_surface_one_valid_reading_path() {
    let fixture: HotwordFixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/reazon_proper_noun_hotwords_v1.json"
    )))
    .unwrap();
    for corpus in fixture.corpora.values() {
        let surface = build_hotword_paths(corpus, PathSet::Surface).unwrap();
        let with_readings = build_hotword_paths(corpus, PathSet::SurfaceReadings).unwrap();
        assert_eq!(with_readings.len(), surface.len() * 2);
        HotwordContextGraph::from_token_paths_with_phrase_multiplier(with_readings, 100.0).unwrap();
    }
}

#[test]
fn kanji_proper_noun_fixture_tests_surface_against_registered_reading() {
    let fixture: HotwordFixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/kanji_proper_noun_hotwords_v1.json"
    )))
    .unwrap();
    let corpus = fixture.corpora.get("common_voice_train_kanji").unwrap();

    assert_eq!(corpus.fixed_hotwords.len(), 18);
    assert!(corpus.fixed_hotwords.iter().all(|surface| {
        surface.chars().any(|character| {
            matches!(
                character,
                '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}'
            )
        })
    }));
    assert!(corpus.fixed_hotwords.iter().all(|surface| {
        corpus
            .parakeet_tdt_reading_paths
            .get(surface)
            .is_some_and(|paths| paths.len() == 1 && !paths[0].token_ids.is_empty())
    }));
    HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        build_hotword_paths(corpus, PathSet::SurfaceReadings).unwrap(),
        100.0,
    )
    .unwrap();
}

#[test]
fn latin_proper_noun_fixture_has_hiragana_and_katakana_paths() {
    let fixture: HotwordFixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/latin_proper_noun_hotwords_v1.json"
    )))
    .unwrap();
    let corpus = fixture.corpora.get("common_voice_train_latin").unwrap();

    assert_eq!(corpus.fixed_hotwords.len(), 6);
    assert!(corpus.fixed_hotwords.iter().all(|surface| {
        surface
            .chars()
            .any(|character| character.is_ascii_alphabetic())
    }));
    assert!(corpus.fixed_hotwords.iter().all(|surface| {
        corpus
            .parakeet_tdt_reading_paths
            .get(surface)
            .is_some_and(|paths| paths.len() == 2)
    }));
    HotwordContextGraph::from_token_paths_with_phrase_multiplier(
        build_hotword_paths(corpus, PathSet::SurfaceReadings).unwrap(),
        1.0,
    )
    .unwrap();
}

#[test]
fn defaults_cover_neutral_and_x100_across_the_requested_widths() {
    let arguments = [
        "--manifest",
        "m.json",
        "--split-id",
        "split",
        "--fused-model-dir",
        "model",
        "--encoder-threads",
        "4",
        "--decoder-threads",
        "1",
        "--ort-dylib",
        "ort.dll",
        "--hotword-config",
        "h.json",
        "--corpus",
        "common_voice",
        "--output-dir",
        "out",
        "--target-only",
    ];
    let args = Args::parse(arguments.into_iter().map(str::to_owned))
        .unwrap()
        .unwrap();
    assert_eq!(args.beam_sizes, [1, 2, 4, 8, 16]);
    assert_eq!(args.multipliers, [1.0, 100.0]);
    assert_eq!(args.path_sets, [PathSet::Surface, PathSet::SurfaceReadings]);
    assert_eq!(args.candidate_policy, CandidatePolicy::InjectedAll);
    assert_eq!(args.ctc_gate_thresholds, None);
    assert_eq!(args.ctc_max_gap_frames, 8);
    assert_eq!(args.static_weights, [0.0]);
    assert_eq!(args.static_embedding_dir, None);
    assert_eq!(args.limit, None);
    assert_eq!((args.encoder_threads, args.decoder_threads), (4, 1));
    assert!(args.target_only);
}

#[test]
fn direct_pre_topk_requires_an_acoustic_shortlist_at_least_as_wide_as_the_beam() {
    let base = [
        "--manifest",
        "m.json",
        "--split-id",
        "split",
        "--fused-model-dir",
        "model",
        "--encoder-threads",
        "4",
        "--decoder-threads",
        "1",
        "--ort-dylib",
        "ort.dll",
        "--hotword-config",
        "h.json",
        "--corpus",
        "common_voice",
        "--beam-sizes",
        "2,4",
        "--candidate-policy",
        "direct-pre-topk",
        "--acoustic-top-k",
        "8",
        "--output-dir",
        "out",
    ];
    let args = Args::parse(base.into_iter().map(str::to_owned))
        .unwrap()
        .unwrap();
    assert_eq!(
        args.candidate_policy,
        CandidatePolicy::DirectPreTopK { acoustic_top_k: 8 }
    );

    let invalid = base.map(|value| {
        if value == "8" {
            "1".to_owned()
        } else {
            value.to_owned()
        }
    });
    assert!(Args::parse(invalid.into_iter()).is_err());
}

#[test]
fn ctc_gate_and_static_rerank_require_explicit_valid_dependencies() {
    let arguments = [
        "--manifest",
        "m.json",
        "--split-id",
        "split",
        "--fused-model-dir",
        "model",
        "--encoder-threads",
        "4",
        "--decoder-threads",
        "1",
        "--ort-dylib",
        "ort.dll",
        "--hotword-config",
        "h.json",
        "--corpus",
        "common_voice",
        "--beam-sizes",
        "4",
        "--candidate-policy",
        "direct-pre-topk",
        "--ctc-gate-thresholds",
        "-0.25,-1",
        "--static-embedding-dir",
        "static",
        "--static-weights",
        "0,0.1",
        "--limit",
        "100",
        "--output-dir",
        "out",
    ];
    let args = Args::parse(arguments.into_iter().map(str::to_owned))
        .unwrap()
        .unwrap();

    assert_eq!(args.ctc_gate_thresholds, Some(vec![-0.25, -1.0]));
    assert_eq!(args.static_weights, [0.0, 0.1]);
    assert_eq!(args.static_embedding_dir, Some(PathBuf::from("static")));
    assert_eq!(args.limit, Some(100));
}
