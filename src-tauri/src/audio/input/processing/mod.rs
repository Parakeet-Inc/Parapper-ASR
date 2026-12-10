mod capture_processor;

pub(crate) use capture_processor::{AudioInputProcessor, ProcessedAudioChunk};

#[cfg(test)]
mod tests;
