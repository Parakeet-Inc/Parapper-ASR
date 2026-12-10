//! A leftmost-longest scoring graph with multiplier-aware surface replacement.
//!
//! The graph keeps the score of the currently matched prefix in its state.
//! `forward` therefore returns a score delta, rather than the absolute score.
//! This is important when the graph falls back to a shorter suffix after a
//! mismatch: the score of the abandoned prefix is rolled back.

mod entry;
mod graph;
#[cfg(test)]
mod tests;

pub use entry::{HotwordEntry, HotwordMatch, HotwordPathKind, HotwordTokenPath, normalize_reading};
pub use graph::HotwordContextGraph;
