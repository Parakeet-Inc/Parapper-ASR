use parapper_models::asr::contracts::{NEMOTRON, NemotronExport, RNNT_BLANK_TOKEN};
use parapper_models::decoder::{
    nemotron,
    rnnt::{RnntGreedy, RnntHypothesis},
};
use wasm_bindgen::prelude::*;

use crate::web::{browser_transcript, js_error};

#[wasm_bindgen]
pub struct NemotronDecoder {
    tokens: Vec<String>,
    search: RnntGreedy<()>,
}

#[wasm_bindgen]
impl NemotronDecoder {
    #[wasm_bindgen(constructor)]
    pub fn new(tokens: &str) -> Result<Self, JsValue> {
        let spec = NemotronExport::JapaneseFineTuned.spec();
        let tokens: Vec<String> = serde_json::from_str(tokens).map_err(js_error)?;
        let vocab_size = tokens.len();
        if tokens.iter().position(|token| token == RNNT_BLANK_TOKEN) != Some(spec.blank_id)
            || tokens.iter().rposition(|token| token == RNNT_BLANK_TOKEN) != Some(spec.blank_id)
        {
            return Err(js_error("Invalid Japanese Nemotron blank token"));
        }
        Ok(Self {
            tokens,
            search: RnntGreedy::new(
                RnntHypothesis::new(()),
                spec.blank_id,
                vocab_size,
                NEMOTRON.max_symbols_per_frame,
            ),
        })
    }

    pub fn frame(&self) -> usize {
        self.search.frame()
    }

    pub fn label(&self) -> usize {
        self.search.label()
    }

    #[wasm_bindgen(js_name = pushLogits)]
    pub fn push_logits(&mut self, logits: &[f32]) -> Result<bool, JsValue> {
        self.search.push_logits(logits, ()).map_err(js_error)
    }

    pub fn transcript(&self) -> Result<String, JsValue> {
        browser_transcript(
            nemotron::transcript(&self.tokens, self.search.hypothesis()).map_err(js_error)?,
        )
    }
}
