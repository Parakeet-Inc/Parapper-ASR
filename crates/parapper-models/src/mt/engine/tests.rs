use super::prompt::{
    lfm2_translation_prompt, local_translation_eos_token_id, local_translation_prompt,
    trim_local_translation_output,
};
use super::runtime::{
    DecoderState, LocalTranslationEngine, TOKENIZER_FILE_NAME, decoder_input_tokens,
    decoder_total_sequence_len, greedy_next_token, present_output_name_for_past_input,
};
use crate::mt::{LocalTranslationModel, TranslationLanguage};
use std::collections::HashMap;
use std::{env, path::PathBuf};

#[test]
fn lfm2_translation_prompt_uses_required_system_prompt_and_chat_template() {
    assert_eq!(
        lfm2_translation_prompt(TranslationLanguage::Ja, "hello"),
        "<|startoftext|><|im_start|>system\nTranslate to Japanese.<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        lfm2_translation_prompt(TranslationLanguage::En, "こんにちは"),
        "<|startoftext|><|im_start|>system\nTranslate to English.<|im_end|>\n<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn cat_translate_prompt_uses_model_chat_template_and_eos_token() {
    assert_eq!(
        local_translation_prompt(
            LocalTranslationModel::CatTranslate0_8BQ4KQuant,
            TranslationLanguage::Ja,
            TranslationLanguage::En,
            "こんにちは"
        ),
        "<|user|>Translate the following Japanese text into English.\n\nこんにちは</s><|assistant|>"
    );
    assert_eq!(
        local_translation_eos_token_id(LocalTranslationModel::CatTranslate0_8BQ4KQuant),
        2
    );
    assert_eq!(
        trim_local_translation_output(
            LocalTranslationModel::CatTranslate0_8BQ4KQuant,
            "<|assistant|>hello</s>"
        ),
        "hello"
    );
}

#[test]
fn greedy_next_token_reads_last_sequence_position() {
    let logits = vec![
        0.0, 9.0, 1.0, //
        4.0, 3.0, 8.0,
    ];

    assert_eq!(greedy_next_token(&[1, 2, 3], &logits).unwrap(), 2);
}

#[test]
fn decoder_cache_input_names_match_lfm2_present_output_names() {
    assert_eq!(
        present_output_name_for_past_input("past_conv.0").as_deref(),
        Some("present_conv.0")
    );
    assert_eq!(
        present_output_name_for_past_input("past_key_values.2.key").as_deref(),
        Some("present.2.key")
    );
    assert_eq!(
        present_output_name_for_past_input("past_key_values.5.value").as_deref(),
        Some("present.5.value")
    );
    assert!(present_output_name_for_past_input("input_ids").is_none());
}

#[test]
fn decoder_input_replays_prompt_only_before_cache_then_uses_last_generated_token() {
    let prompt = vec![10, 11, 12];
    let generated = Vec::new();
    assert_eq!(decoder_input_tokens(&prompt, &generated), prompt.as_slice());

    let generated = vec![20, 21];
    assert_eq!(decoder_input_tokens(&prompt, &generated), &[21]);

    let cached = DecoderState {
        past_values: HashMap::new(),
        total_sequence_len: prompt.len() + generated.len() - 1,
    };
    assert_eq!(
        decoder_total_sequence_len(
            decoder_input_tokens(&prompt, &generated).len(),
            Some(&cached)
        ),
        prompt.len() + generated.len()
    );
}

#[test]
#[ignore = "diagnostic smoke: requires the ONNX Community LFM2 Q4 model"]
fn smoke_onnx_community_lfm2_q4_model_translates_reference_sentence() {
    let variants = [(
        LocalTranslationModel::Lfm2Q4,
        local_translation_model_dir_from_env_or_default(),
    )];

    for (model, model_dir) in variants {
        let mut engine = LocalTranslationEngine::load_with_intra_threads(&model_dir, model, 4)
            .unwrap_or_else(|err| {
                panic!(
                    "failed to load LFM2 {model:?} model from {}: {err:#}",
                    model_dir.display()
                )
            });
        let output = engine
            .translate(
                TranslationLanguage::Ja,
                TranslationLanguage::En,
                "設定画面を開いてください。",
            )
            .unwrap_or_else(|err| panic!("LFM2 {model:?} smoke translation failed: {err:#}"));
        println!(
            "lfm2 variant={model:?} dir={} output={output}",
            model_dir.display()
        );
        assert!(
            output_matches_target_language(TranslationLanguage::En, &output),
            "LFM2 {model:?} should return English output, got {output:?}"
        );
    }
}

#[test]
#[ignore = "diagnostic smoke: requires copied Cat local translation ONNX model"]
fn smoke_cat_translate_direction_table_returns_target_language() {
    let model_dir = cat_translation_model_dir_from_env_or_appdata();
    assert!(
        model_dir.join(TOKENIZER_FILE_NAME).is_file(),
        "Cat tokenizer should be copied before smoke test: {}",
        model_dir.display()
    );
    assert!(
        model_dir
            .join(LocalTranslationModel::CatTranslate0_8BQ4KQuant.onnx_file_name())
            .is_file(),
        "Cat ONNX model should be copied before smoke test: {}",
        model_dir.display()
    );

    let mut engine =
        LocalTranslationEngine::load(&model_dir, LocalTranslationModel::CatTranslate0_8BQ4KQuant)
            .expect("Cat local translation engine should load copied model files");
    let cases = [
        (
            "ja_to_en_greeting_without_punctuation",
            TranslationLanguage::Ja,
            TranslationLanguage::En,
            "こんにちは",
        ),
        (
            "ja_to_en_greeting",
            TranslationLanguage::Ja,
            TranslationLanguage::En,
            "こんにちは。",
        ),
        (
            "ja_to_en_settings",
            TranslationLanguage::Ja,
            TranslationLanguage::En,
            "設定画面を開いてください。",
        ),
        (
            "en_to_ja_greeting",
            TranslationLanguage::En,
            TranslationLanguage::Ja,
            "Hello.",
        ),
        (
            "en_to_ja_help",
            TranslationLanguage::En,
            TranslationLanguage::Ja,
            "Thank you for your help.",
        ),
        (
            "en_to_ja_meeting",
            TranslationLanguage::En,
            TranslationLanguage::Ja,
            "I will join the meeting tomorrow.",
        ),
        (
            "en_to_ja_settings",
            TranslationLanguage::En,
            TranslationLanguage::Ja,
            "Please open the settings screen.",
        ),
    ];

    let mut failures = Vec::new();
    for (id, source_lang, target_lang, input) in cases {
        let output = engine
            .translate(source_lang, target_lang, input)
            .unwrap_or_else(|err| {
                panic!("Cat local translation failed for {id}: {err:#}");
            });
        println!(
            "cat translate case={id} source={source_lang:?} target={target_lang:?} input={input} output={output}"
        );

        if output.trim().is_empty() {
            failures.push(format!("{id}: empty output"));
            continue;
        }
        match target_lang {
            TranslationLanguage::Ja => {
                if !contains_japanese_text(&output) {
                    failures.push(format!("{id}: expected Japanese output, got {output:?}"));
                }
            }
            TranslationLanguage::En => {
                if !contains_ascii_alphabet(&output) || contains_japanese_text(&output) {
                    failures.push(format!("{id}: expected English output, got {output:?}"));
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "Cat local translation should return target-language output: {failures:?}"
    );
}

fn contains_japanese_text(text: &str) -> bool {
    text.chars().any(|ch| {
        matches!(
            ch as u32,
            0x3040..=0x30ff | 0x3400..=0x9fff | 0xff00..=0xffef
        )
    })
}

fn contains_ascii_alphabet(text: &str) -> bool {
    text.chars().any(|ch| ch.is_ascii_alphabetic())
}

fn output_matches_target_language(target_lang: TranslationLanguage, output: &str) -> bool {
    match target_lang {
        TranslationLanguage::Ja => contains_japanese_text(output),
        TranslationLanguage::En => {
            contains_ascii_alphabet(output) && !contains_japanese_text(output)
        }
    }
}

fn local_translation_model_dir_from_env_or_default() -> PathBuf {
    env::var_os("PARAPPER_LOCAL_TRANSLATION_MODEL_DIR").map_or_else(
        || {
            let appdata = env::var_os("APPDATA")
                .map(PathBuf::from)
                .expect("APPDATA must be set or PARAPPER_LOCAL_TRANSLATION_MODEL_DIR supplied");
            appdata
                .join("com.parakeet-inc.parapper")
                .join("models")
                .join("lfm2-350m-enjp-mt-onnx-q4")
        },
        PathBuf::from,
    )
}

fn cat_translation_model_dir_from_env_or_appdata() -> PathBuf {
    env::var_os("PARAPPER_CAT_TRANSLATION_MODEL_DIR").map_or_else(
        || {
            let appdata = env::var_os("APPDATA")
                .map(PathBuf::from)
                .expect("APPDATA must be set or PARAPPER_CAT_TRANSLATION_MODEL_DIR supplied");
            appdata
                .join("com.parakeet-inc.parapper")
                .join("models")
                .join("cat-translate-0.8b-onnx-q4-k-quant")
        },
        PathBuf::from,
    )
}
