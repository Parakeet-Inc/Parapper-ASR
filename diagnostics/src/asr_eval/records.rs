use std::io::Write;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum EvalRecordV1 {
    Completed {
        schema_version: u32,
        utterance_id: String,
        reference: String,
        hypothesis: String,
        duration_samples: u64,
        inference_elapsed_ms: f64,
    },
    Failed {
        schema_version: u32,
        utterance_id: String,
        stage: String,
        message: String,
    },
}

impl EvalRecordV1 {
    #[must_use]
    pub fn completed(
        utterance_id: impl Into<String>,
        reference: impl Into<String>,
        hypothesis: impl Into<String>,
        duration_samples: u64,
        inference_elapsed_ms: f64,
    ) -> Self {
        Self::Completed {
            schema_version: 1,
            utterance_id: utterance_id.into(),
            reference: reference.into(),
            hypothesis: hypothesis.into(),
            duration_samples,
            inference_elapsed_ms,
        }
    }

    #[must_use]
    pub fn failed(
        utterance_id: impl Into<String>,
        stage: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::Failed {
            schema_version: 1,
            utterance_id: utterance_id.into(),
            stage: stage.into(),
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalRunSummary {
    pub total: usize,
    pub completed: usize,
    pub failed: usize,
}

pub(super) fn write_record<W: Write + ?Sized>(writer: &mut W, record: &EvalRecordV1) -> Result<()> {
    serde_json::to_writer(&mut *writer, record).context("failed to serialize JSONL record")?;
    writer
        .write_all(b"\n")
        .context("failed to terminate JSONL record")?;
    writer.flush().context("failed to flush JSONL record")
}
