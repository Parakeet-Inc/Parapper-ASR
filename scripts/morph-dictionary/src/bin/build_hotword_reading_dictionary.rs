use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use parapper_morph_dictionary::hotword_reading_dictionary::build_hotword_reading_dictionaries;

fn main() -> Result<()> {
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        arguments.len() >= 3,
        "usage: build_hotword_reading_dictionary <sudachi-full.csv>... <cmudict.dict> <output-dir>\n\
         (the Sudachi Full lexicon CSVs: small_lex.csv core_lex.csv notcore_lex.csv)"
    );
    let (sudachi_sources, remaining) = arguments.split_at(arguments.len() - 2);
    let cmudict = PathBuf::from(&remaining[0]);
    let output = PathBuf::from(&remaining[1]);
    let sudachi_sources = sudachi_sources
        .iter()
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    build_hotword_reading_dictionaries(&sudachi_sources, &cmudict, &output)
        .with_context(|| format!("failed to build dictionaries in {}", output.display()))
}
