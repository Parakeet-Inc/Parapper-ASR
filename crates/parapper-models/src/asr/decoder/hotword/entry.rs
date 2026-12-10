use anyhow::{Result, bail};
use unicode_normalization::UnicodeNormalization;

/// User-facing hotword definition. `surface` is the text emitted in the
/// transcript, while `readings` are optional spoken forms used for matching.
/// `phrase_score` is a positive phrase-level likelihood multiplier. When it
/// is present, it overrides the graph's default multiplier for this entry;
/// the graph converts it to log space internally and applies it once when a
/// complete path is emitted.
#[derive(Debug, Clone, PartialEq)]
pub struct HotwordEntry {
    pub surface: String,
    pub readings: Vec<String>,
    pub phrase_score: Option<f32>,
}

impl HotwordEntry {
    /// Creates an entry with no explicit spoken reading or phrase boost.
    ///
    /// # Errors
    ///
    /// Returns an error when `surface` is empty or whitespace-only.
    pub fn new(surface: impl Into<String>) -> Result<Self> {
        let surface = surface.into();
        if surface.trim().is_empty() {
            bail!("hotword surface must not be empty");
        }
        Ok(Self {
            surface,
            readings: Vec::new(),
            phrase_score: None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotwordPathKind {
    Surface,
    Reading,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HotwordTokenPath {
    pub tokens: Vec<usize>,
    pub entry_id: usize,
    pub surface: String,
    pub kind: HotwordPathKind,
    pub phrase_score: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HotwordMatch {
    pub start_token: usize,
    pub end_token: usize,
    pub entry_id: usize,
    pub surface: String,
    pub kind: HotwordPathKind,
}

/// Normalizes a Japanese reading to hiragana after compatibility normalization.
/// Half-width katakana therefore follows the same path as full-width katakana.
#[must_use]
pub fn normalize_reading(reading: &str) -> String {
    reading
        .nfkc()
        .map(|character| match character {
            '\u{30a1}'..='\u{30f6}' => char::from_u32(character as u32 - 0x60).unwrap_or(character),
            _ => character,
        })
        .collect()
}
