use crate::mt::{LocalTranslationModel, TranslationLanguage};

const MAX_LFM2_INPUT_TOKENS: usize = 512;
const MAX_CAT_TRANSLATE_INPUT_TOKENS: usize = 4_096;

pub(super) fn local_translation_prompt(
    local_model: LocalTranslationModel,
    source_lang: TranslationLanguage,
    target_lang: TranslationLanguage,
    text: &str,
) -> String {
    match local_model {
        LocalTranslationModel::Lfm2Q4 => lfm2_translation_prompt(target_lang, text),
        LocalTranslationModel::CatTranslate0_8BQ4KQuant => {
            cat_translate_prompt(source_lang, target_lang, text)
        }
    }
}

pub(super) fn local_translation_eos_token_id(local_model: LocalTranslationModel) -> u32 {
    match local_model {
        LocalTranslationModel::Lfm2Q4 => 7,
        LocalTranslationModel::CatTranslate0_8BQ4KQuant => 2,
    }
}

pub(super) fn local_translation_max_input_tokens(local_model: LocalTranslationModel) -> usize {
    match local_model {
        LocalTranslationModel::Lfm2Q4 => MAX_LFM2_INPUT_TOKENS,
        LocalTranslationModel::CatTranslate0_8BQ4KQuant => MAX_CAT_TRANSLATE_INPUT_TOKENS,
    }
}

pub(super) fn lfm2_translation_prompt(target_lang: TranslationLanguage, text: &str) -> String {
    let system_prompt = match target_lang {
        TranslationLanguage::Ja => "Translate to Japanese.",
        TranslationLanguage::En => "Translate to English.",
    };
    format!(
        "<|startoftext|><|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    )
}

fn cat_translate_prompt(
    source_lang: TranslationLanguage,
    target_lang: TranslationLanguage,
    text: &str,
) -> String {
    let user_prompt = format!(
        "Translate the following {} text into {}.\n\n{}",
        translation_language_name(source_lang),
        translation_language_name(target_lang),
        text
    );
    format!("<|user|>{user_prompt}</s><|assistant|>")
}

fn translation_language_name(language: TranslationLanguage) -> &'static str {
    match language {
        TranslationLanguage::Ja => "Japanese",
        TranslationLanguage::En => "English",
    }
}

pub(super) fn trim_local_translation_output(
    local_model: LocalTranslationModel,
    text: &str,
) -> String {
    match local_model {
        LocalTranslationModel::Lfm2Q4 => trim_lfm2_translation_output(text),
        LocalTranslationModel::CatTranslate0_8BQ4KQuant => trim_cat_translate_output(text),
    }
}

fn trim_lfm2_translation_output(text: &str) -> String {
    text.split("<|im_end|>")
        .next()
        .unwrap_or(text)
        .trim()
        .to_string()
}

fn trim_cat_translate_output(text: &str) -> String {
    text.split("</s>")
        .next()
        .unwrap_or(text)
        .trim()
        .trim_start_matches("<|assistant|>")
        .trim()
        .to_string()
}
