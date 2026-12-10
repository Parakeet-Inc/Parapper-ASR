use super::contract::{TokenTable, parse_tokens, validate_frame_shift_metadata};
use std::{cell::Cell, collections::HashMap, fmt::Write as _};

use super::super::onnx_proto::onnx::{ModelProto, OperatorSetIdProto};
use super::contract::{TransducerContract, kanaria_contract, reazon_contract};
use super::engine::{PredictorCache, default_domain_opset};
use crate::AsrPrecision;
use crate::decoder::reazon_hotword::{
    tokenize_reazon_hotword_entries, transcript_from_tokens_with_hotwords,
};
use crate::decoder::rnnt::unique_context_layout;
use protobuf::Message;

/// A `tokens.txt` of `size` placeholder tokens with `<blk>` at 0 and the
/// given tokens overriding their ids.
fn token_file(size: usize, specials: &[(usize, &str)]) -> String {
    let mut file = String::new();
    for id in 0..size {
        match specials.iter().find(|(special_id, _)| *special_id == id) {
            Some((_, token)) => writeln!(file, "{token} {id}"),
            None if id == 0 => writeln!(file, "<blk> 0"),
            None => writeln!(file, "t{id} {id}"),
        }
        .expect("writing to a String cannot fail");
    }
    file
}

const REAZON_SPECIALS: [(usize, &str); 2] = [(5_222, "<unk>"), (5_223, "<sos/eos>")];

fn temporary_onnx_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "parapper-opset-{name}-{}-{}.onnx",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn model_with_opsets(opsets: &[(&str, i64)]) -> Vec<u8> {
    let mut model = ModelProto::new();
    model.opset_import = opsets
        .iter()
        .map(|&(domain, version)| {
            let mut opset = OperatorSetIdProto::new();
            opset.domain = domain.to_owned();
            opset.version = version;
            opset
        })
        .collect();
    model.write_to_bytes().unwrap()
}

/// The appended LogSoftmax/TopK/GatherElements must declare the default
/// domain version the joiner already imports, or ORT refuses the merge.
#[test]
fn the_joiner_extension_opset_is_read_from_the_default_domain_the_file_imports() {
    let cases: [(&str, Vec<u8>, Result<u32, String>); 6] = [
        ("reazon", model_with_opsets(&[("", 13)]), Ok(13)),
        (
            "kanaria",
            model_with_opsets(&[("com.microsoft", 1), ("", 18)]),
            Ok(18),
        ),
        (
            "explicit-domain",
            model_with_opsets(&[("ai.onnx", 13)]),
            Ok(13),
        ),
        (
            "no-default-domain",
            model_with_opsets(&[("com.microsoft", 1)]),
            Err("Joiner does not import the default ONNX domain".to_owned()),
        ),
        (
            "negative-version",
            model_with_opsets(&[("", -1)]),
            Err("invalid Joiner ONNX opset -1".to_owned()),
        ),
        (
            "not-onnx",
            b"not an onnx model".to_vec(),
            Err("failed to parse Joiner ONNX: {path}".to_owned()),
        ),
    ];
    for (name, bytes, expected) in cases {
        let path = temporary_onnx_path(name);
        std::fs::write(&path, bytes).unwrap();
        let actual = default_domain_opset(&path, "Joiner").map_err(|error| error.to_string());
        let expected =
            expected.map_err(|message| message.replace("{path}", &path.display().to_string()));
        let _ = std::fs::remove_file(&path);
        assert_eq!(actual, expected, "{name}");
    }
}

#[test]
fn declared_encoder_frame_shift_must_match_the_transducer_frame_spacing() {
    for (declared, valid) in [(None, true), (Some("40"), true), (Some("80"), false)] {
        assert_eq!(
            validate_frame_shift_metadata("Kanaria", declared).is_ok(),
            valid
        );
    }
}

#[test]
fn the_pinned_reazon_table_keeps_its_exact_contract_while_kanaria_reads_its_own() {
    let reazon = reazon_contract(AsrPrecision::Int8Float32);
    let kanaria = kanaria_contract();
    // Kanaria appends 、。？！0-9 after ReazonSpeech's 5224 tokens.
    let kanaria_file = token_file(5_238, &REAZON_SPECIALS);

    let accepted: [(&str, TransducerContract, String, usize, usize); 3] = [
        (
            "reazon",
            reazon,
            token_file(5_224, &REAZON_SPECIALS),
            5_224,
            5_222,
        ),
        ("kanaria", kanaria, kanaria_file.clone(), 5_238, 5_222),
        (
            "unpinned table with <unk> elsewhere",
            kanaria,
            token_file(8, &[(3, "<unk>"), (7, "<sos/eos>")]),
            8,
            3,
        ),
    ];
    for (label, contract, contents, size, unknown_id) in accepted {
        let TokenTable {
            tokens,
            unknown_id: found,
        } = parse_tokens(&contents, contract).unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!((tokens.len(), found), (size, unknown_id), "{label}");
    }

    let rejected: [(&str, TransducerContract, String, &str); 7] = [
        (
            "the Kanaria table under the pinned Reazon contract",
            reazon,
            kanaria_file,
            "ReazonSpeech token id 5224 exceeds vocabulary",
        ),
        (
            "swapped Reazon special tokens",
            reazon,
            token_file(5_224, &[(5_222, "<sos/eos>"), (5_223, "<unk>")]),
            "ReazonSpeech special-token contract changed",
        ),
        (
            "a short Reazon table",
            reazon,
            token_file(5_223, &[(5_221, "<unk>"), (5_222, "<sos/eos>")]),
            "ReazonSpeech token table is not contiguous",
        ),
        (
            "no <sos/eos>",
            kanaria,
            token_file(8, &[(3, "<unk>")]),
            "Kanaria special-token contract changed",
        ),
        (
            "blank not at id 0",
            kanaria,
            token_file(8, &[(0, "<unk>"), (1, "<blk>"), (7, "<sos/eos>")]),
            "Kanaria special-token contract changed",
        ),
        (
            "two <unk> tokens",
            kanaria,
            token_file(8, &[(3, "<unk>"), (4, "<unk>"), (7, "<sos/eos>")]),
            "Kanaria special-token contract changed",
        ),
        (
            "a gap in the ids",
            kanaria,
            "<blk> 0\n<unk> 1\n<sos/eos> 3\n".to_owned(),
            "Kanaria token id 3 exceeds vocabulary",
        ),
    ];
    for (label, contract, contents, expected) in rejected {
        let error = parse_tokens(&contents, contract)
            .err()
            .unwrap_or_else(|| panic!("{label} must be rejected"))
            .to_string();
        assert_eq!(error, expected, "{label}");
    }
}
use crate::decoder::hotword::{
    HotwordContextGraph, HotwordEntry, HotwordPathKind, HotwordTokenPath,
};

#[test]
fn duplicate_predictor_pairs_share_one_joiner_row_without_dropping_histories() {
    let contexts = [[7, 8], [2, 3], [7, 8], [4, 5], [2, 3]];

    let (unique, rows) = unique_context_layout(&contexts);

    assert_eq!(unique, vec![[7, 8], [2, 3], [4, 5]]);
    assert_eq!(rows, vec![0, 1, 0, 2, 1]);
    assert_eq!(
        rows.iter().map(|&row| unique[row]).collect::<Vec<_>>(),
        contexts
    );
}

#[test]
fn predictor_output_is_computed_once_for_a_context_reused_by_sequential_decodes() {
    let mut cache = PredictorCache::default();
    let calls = Cell::new(0);
    let mut compute = |context: [i64; 2]| {
        calls.set(calls.get() + 1);
        Ok(vec![context[0] as f32, context[1] as f32])
    };

    let greedy_value = cache
        .get_or_try_insert_with([0, 7], &mut compute)
        .expect("the first decode computes the predictor output")
        .to_vec();
    let beam_value = cache
        .get_or_try_insert_with([0, 7], &mut compute)
        .expect("the later beam decode reuses the engine cache")
        .to_vec();

    assert_eq!(greedy_value, vec![0.0, 7.0]);
    assert_eq!(beam_value, greedy_value);
    assert_eq!(calls.get(), 1);
}

#[test]
fn hotword_surface_rewrite_without_seed_timestamps_keeps_timing_optional() {
    let graph = HotwordContextGraph::from_token_paths(
        vec![HotwordTokenPath {
            tokens: vec![1, 2],
            entry_id: 0,
            surface: "斎藤".to_string(),
            kind: HotwordPathKind::Reading,
            phrase_score: None,
        }],
        0.7,
    )
    .unwrap();
    let transcript = transcript_from_tokens_with_hotwords(
        &["さ".to_string(), "い".to_string()],
        &[1, 2],
        None,
        &graph,
    );
    assert_eq!(transcript.text, "斎藤");
    assert_eq!(transcript.tokens[0].start_sec, None);
    assert_eq!(transcript.tokens[0].duration_sec, None);
}

#[test]
fn oov_display_surface_is_allowed_only_when_a_spoken_reading_is_tokenizable() {
    let token_ids = HashMap::from([
        ("す", 1),
        ("ろ", 2),
        ("べ", 3),
        ("に", 4),
        ("あ", 5),
        ("ス", 6),
        ("ロ", 7),
        ("ベ", 8),
        ("ニ", 9),
        ("ア", 10),
    ]);
    let entry = HotwordEntry {
        surface: "Tony Hawk's".to_owned(),
        readings: vec!["すろべにあ".to_owned()],
        phrase_score: None,
    };

    let paths =
        tokenize_reazon_hotword_entries(std::slice::from_ref(&entry), &token_ids, "ReazonSpeech")
            .unwrap();
    assert_eq!(paths.len(), 2);
    assert!(
        paths
            .iter()
            .all(|path| path.kind == HotwordPathKind::Reading)
    );
    assert!(
        tokenize_reazon_hotword_entries(
            &[HotwordEntry {
                readings: Vec::new(),
                ..entry
            }],
            &token_ids,
            "ReazonSpeech",
        )
        .is_err()
    );
}
