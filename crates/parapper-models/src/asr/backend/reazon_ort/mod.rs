// Audio-sized tensor dimensions fit i64, and transcript timestamps use f32 seconds.
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

mod contract;
mod engine;
#[cfg(test)]
mod tests;

pub use crate::decoder::reazon_hotword::DEFAULT_HOTWORD_PHRASE_MULTIPLIER;
pub(crate) use contract::KANARIA_REQUIRED_FILES;
pub use contract::required_model_file_names;
pub use engine::{ReazonDecodingStrategy, ReazonEncodedAudio, ReazonSpeechOrtAsrEngine};
