use serde::{Deserialize, Serialize};

pub const ASR_SAMPLE_RATE: u32 = 16_000;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioChunkEvent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    pub source_sample_rate: u32,
    pub sample_rate: u32,
    pub frames: usize,
    pub level: f32,
    pub pre_gain_level: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputLevelEvent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    pub pre_gain_level: f32,
    pub post_gain_level: f32,
}
