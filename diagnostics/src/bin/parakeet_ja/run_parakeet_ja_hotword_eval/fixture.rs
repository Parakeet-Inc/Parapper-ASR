use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use parapper_models::asr::decoder::hotword::{HotwordPathKind, HotwordTokenPath};
use serde::Deserialize;

use super::args::PathSet;

#[derive(Deserialize)]
pub(super) struct HotwordFixture {
    pub(super) version: u32,
    pub(super) corpora: HashMap<String, CorpusHotwords>,
}

#[derive(Deserialize)]
pub(super) struct CorpusHotwords {
    pub(super) fixed_hotwords: Vec<String>,
    pub(super) parakeet_tdt_token_ids: HashMap<String, Vec<usize>>,
    #[serde(default)]
    pub(super) parakeet_tdt_reading_paths: HashMap<String, Vec<HotwordReadingPath>>,
    pub(super) oracle_by_utterance: HashMap<String, Vec<String>>,
}

#[derive(Deserialize)]
pub(super) struct HotwordReadingPath {
    pub(super) reading: String,
    pub(super) token_ids: Vec<usize>,
}

pub(super) fn build_hotword_paths(
    corpus: &CorpusHotwords,
    path_set: PathSet,
) -> Result<Vec<HotwordTokenPath>> {
    let mut paths = Vec::new();
    for (entry_id, surface) in corpus.fixed_hotwords.iter().enumerate() {
        let surface_tokens = corpus
            .parakeet_tdt_token_ids
            .get(surface)
            .with_context(|| format!("missing Parakeet TDT tokens for {surface:?}"))?;
        if surface_tokens.is_empty() {
            bail!("Parakeet TDT token path for {surface:?} must not be empty");
        }
        paths.push(HotwordTokenPath {
            tokens: surface_tokens.clone(),
            entry_id,
            surface: surface.clone(),
            kind: HotwordPathKind::Surface,
            phrase_score: None,
        });
        if path_set == PathSet::SurfaceReadings {
            for reading_path in corpus
                .parakeet_tdt_reading_paths
                .get(surface)
                .into_iter()
                .flatten()
            {
                if reading_path.reading.trim().is_empty() || reading_path.token_ids.is_empty() {
                    bail!("reading path for {surface:?} must contain text and tokens");
                }
                if paths
                    .iter()
                    .any(|path| path.entry_id == entry_id && path.tokens == reading_path.token_ids)
                {
                    continue;
                }
                paths.push(HotwordTokenPath {
                    tokens: reading_path.token_ids.clone(),
                    entry_id,
                    surface: surface.clone(),
                    kind: HotwordPathKind::Reading,
                    phrase_score: None,
                });
            }
        }
    }
    Ok(paths)
}
