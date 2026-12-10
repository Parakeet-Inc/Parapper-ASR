use parapper_models::asr::contracts::{KANARIA, RNNT_BLANK_TOKEN};
use parapper_models::decoder::{
    hotword::HotwordEntry,
    reazon,
    reazon_hotword::reazon_hotword_graph,
    rnnt::{StatelessRnntBeamConfig, StatelessRnntFrameSearch, StatelessRnntGreedy},
};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

use crate::web::{browser_transcript, js_error};

#[derive(Deserialize)]
struct BrowserHotword {
    surface: String,
    readings: Vec<String>,
    score: Option<f32>,
}

enum Search {
    Fast(StatelessRnntGreedy),
    Accurate {
        search: StatelessRnntFrameSearch,
        config: StatelessRnntBeamConfig,
    },
}

#[wasm_bindgen]
pub struct KanariaDecoder {
    tokens: Vec<String>,
    search: Option<Search>,
}

#[wasm_bindgen]
impl KanariaDecoder {
    #[wasm_bindgen(constructor)]
    pub fn new(tokens: &str, accurate: bool, hotwords: &str) -> Result<Self, JsValue> {
        let tokens: Vec<String> = serde_json::from_str(tokens).map_err(js_error)?;
        if tokens
            .get(KANARIA.blank_id)
            .is_none_or(|token| token != RNNT_BLANK_TOKEN)
        {
            return Err(js_error("Kanaria blank token must be ID 0"));
        }
        let vocab_size = tokens.len();
        let search = if accurate {
            let entries = serde_json::from_str::<Vec<BrowserHotword>>(hotwords)
                .map_err(js_error)?
                .into_iter()
                .map(|word| HotwordEntry {
                    surface: word.surface,
                    readings: word.readings,
                    phrase_score: word.score,
                })
                .collect::<Vec<_>>();
            let graph = (!entries.is_empty())
                .then(|| reazon_hotword_graph(&tokens, &entries))
                .transpose()
                .map_err(js_error)?;
            let config =
                reazon::beam_config(KANARIA.beam_size, KANARIA.initial_context, graph.is_some());
            Search::Accurate {
                search: StatelessRnntFrameSearch::new(config, vocab_size, KANARIA.blank_id, graph),
                config,
            }
        } else {
            Search::Fast(StatelessRnntGreedy::new(
                KANARIA.initial_context,
                KANARIA.blank_id,
                vocab_size,
            ))
        };
        Ok(Self {
            tokens,
            search: Some(search),
        })
    }

    pub fn contexts(&self) -> Result<Vec<i64>, JsValue> {
        match self
            .search
            .as_ref()
            .ok_or_else(|| js_error("Kanaria decoder has finished"))?
        {
            Search::Fast(search) => Ok(search.context().to_vec()),
            Search::Accurate { search, .. } => {
                Ok(search.contexts().into_iter().flatten().collect())
            }
        }
    }

    #[wasm_bindgen(js_name = pushLogits)]
    pub fn push_logits(&mut self, logits: Vec<f32>) -> Result<(), JsValue> {
        match self
            .search
            .as_mut()
            .ok_or_else(|| js_error("Kanaria decoder has finished"))?
        {
            Search::Fast(search) => search.push_logits(&logits).map(|_| ()).map_err(js_error),
            Search::Accurate { search, .. } => search.push_logits(logits).map_err(js_error),
        }
    }

    pub fn reset(&mut self) -> Result<(), JsValue> {
        match self
            .search
            .as_mut()
            .ok_or_else(|| js_error("Kanaria decoder has finished"))?
        {
            Search::Fast(search) => {
                *search = StatelessRnntGreedy::new(
                    KANARIA.initial_context,
                    KANARIA.blank_id,
                    self.tokens.len(),
                );
            }
            Search::Accurate { search, .. } => search.reset(),
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<String, JsValue> {
        let vocab_size = self.tokens.len();
        let search = self
            .search
            .take()
            .ok_or_else(|| js_error("Kanaria decoder has finished"))?;
        let transcript = match search {
            Search::Fast(search) => {
                let (ids, frames) = search.finish();
                self.search = Some(Search::Fast(StatelessRnntGreedy::new(
                    KANARIA.initial_context,
                    KANARIA.blank_id,
                    vocab_size,
                )));
                reazon::transcript(&self.tokens, &ids, &frames, None)
            }
            Search::Accurate { search, config } => {
                let (ranked, graph) = search.finish();
                let transcript = ranked.first().map(|best| {
                    reazon::transcript(
                        &self.tokens,
                        &best.token_ids,
                        &best.timestamps,
                        graph.as_ref(),
                    )
                });
                self.search = Some(Search::Accurate {
                    search: StatelessRnntFrameSearch::new(
                        config,
                        vocab_size,
                        KANARIA.blank_id,
                        graph,
                    ),
                    config,
                });
                transcript.ok_or_else(|| js_error("Kanaria beam returned no hypothesis"))?
            }
        };
        browser_transcript(transcript)
    }
}
