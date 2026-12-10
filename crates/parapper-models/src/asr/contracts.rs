//! Model export contracts shared by native and browser inference.

use serde::Serialize;

use super::{AsrModel, AsrModelConfig, SAMPLE_RATE_HZ};

pub const RNNT_BLANK_TOKEN: &str = "<blk>";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TransducerFiles {
    pub encoder: &'static str,
    pub decoder: &'static str,
    pub joiner: &'static str,
    pub tokens: &'static str,
}

impl TransducerFiles {
    #[must_use]
    pub const fn required(self) -> [&'static str; 4] {
        [self.encoder, self.decoder, self.joiner, self.tokens]
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KanariaContract {
    pub files: TransducerFiles,
    pub feature_bins: usize,
    pub projection_width: usize,
    pub blank_id: usize,
    pub encoder_frame_ms: u32,
    pub initial_context: [i64; 2],
    pub beam_size: usize,
    pub feature_input: &'static str,
    pub feature_length_input: &'static str,
    pub encoder_output: &'static str,
    pub encoder_length_output: &'static str,
    pub encoder_features_output: &'static str,
    pub predictor_input: &'static str,
    pub predictor_output: &'static str,
    pub joiner_output: &'static str,
}

pub const KANARIA: KanariaContract = KanariaContract {
    files: TransducerFiles {
        encoder: "onnx/encoder.q8.onnx",
        decoder: "onnx/decoder.onnx",
        joiner: "onnx/joiner.onnx",
        tokens: "tokens.txt",
    },
    feature_bins: 80,
    projection_width: 512,
    blank_id: 0,
    encoder_frame_ms: 40,
    initial_context: [-1, 0],
    beam_size: 4,
    feature_input: "x",
    feature_length_input: "x_lens",
    encoder_output: "encoder_out",
    encoder_length_output: "encoder_out_lens",
    encoder_features_output: "features",
    predictor_input: "y",
    predictor_output: "decoder_out",
    joiner_output: "logit",
};

pub const REAZONSPEECH_INT8: KanariaContract = KanariaContract {
    files: TransducerFiles {
        encoder: "encoder-epoch-99-avg-1.int8.onnx",
        decoder: "decoder-epoch-99-avg-1.int8.onnx",
        joiner: "joiner-epoch-99-avg-1.int8.onnx",
        tokens: "tokens.txt",
    },
    initial_context: [0, 0],
    ..KANARIA
};

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NemotronEncoderPorts {
    pub features: &'static str,
    pub length: &'static str,
    pub channel_cache: &'static str,
    pub time_cache: &'static str,
    pub channel_cache_length: &'static str,
    pub prompt: &'static str,
    pub encoded: &'static str,
    pub encoded_length: &'static str,
    pub next_channel_cache: &'static str,
    pub next_time_cache: &'static str,
    pub next_channel_cache_length: &'static str,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NemotronPredictorPorts {
    pub token: &'static str,
    pub length: &'static str,
    pub hidden: &'static str,
    pub cell: &'static str,
    pub prediction: &'static str,
    pub next_hidden: &'static str,
    pub next_cell: &'static str,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NemotronJoinerPorts {
    pub encoded: &'static str,
    pub prediction: &'static str,
    pub logits: &'static str,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NemotronArchitecture {
    pub feature_bins: usize,
    pub encoder_width: usize,
    pub predictor_width: usize,
    pub predictor_layers: usize,
    pub cache_layers: usize,
    pub cache_time_frames: usize,
    pub max_symbols_per_frame: usize,
    pub encoder: NemotronEncoderPorts,
    pub predictor: NemotronPredictorPorts,
    pub joiner: NemotronJoinerPorts,
}

pub const NEMOTRON: NemotronArchitecture = NemotronArchitecture {
    feature_bins: 128,
    encoder_width: 1_024,
    predictor_width: 640,
    predictor_layers: 2,
    cache_layers: 24,
    cache_time_frames: 8,
    max_symbols_per_frame: 10,
    encoder: NemotronEncoderPorts {
        features: "audio_signal",
        length: "length",
        channel_cache: "cache_last_channel",
        time_cache: "cache_last_time",
        channel_cache_length: "cache_last_channel_len",
        prompt: "prompt_index",
        encoded: "outputs",
        encoded_length: "encoded_lengths",
        next_channel_cache: "cache_last_channel_next",
        next_time_cache: "cache_last_time_next",
        next_channel_cache_length: "cache_last_channel_next_len",
    },
    predictor: NemotronPredictorPorts {
        token: "targets",
        length: "target_length",
        hidden: "states.1",
        cell: "onnx::Slice_3",
        prediction: "outputs",
        next_hidden: "states",
        next_cell: "162",
    },
    joiner: NemotronJoinerPorts {
        encoded: "encoder_outputs",
        prediction: "decoder_outputs",
        logits: "outputs",
    },
};

pub const NEMOTRON_FEATURE_FRAME_MS: u32 = 10;
pub const NEMOTRON_ENCODER_SUBSAMPLING: usize = 8;
pub const NEMOTRON_ENCODER_FRAME_SECONDS: f32 = 0.08;
pub const NEMOTRON_STREAM_BOOTSTRAP_SAMPLES: usize = SAMPLE_RATE_HZ as usize * 160 / 1_000;
pub const NEMOTRON_STREAM_FADE_SAMPLES: usize = NEMOTRON_STREAM_BOOTSTRAP_SAMPLES / 2;
pub const DEFAULT_NEMOTRON_LATENCY_MS: u32 = 320;
pub const OFFICIAL_NEMOTRON_BASE_LATENCY_MS: u32 = 560;
pub const JAPANESE_FINE_TUNED_BASE_LATENCY_MS: u32 = 160;
pub const JAPANESE_NEMOTRON_WINDOW_DIMENSION: &str = "feature_frames";
pub const JAPANESE_NEMOTRON_LATENCIES_METADATA_KEY: &str = "supported_chunk_sizes_ms";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NemotronLatency {
    pub milliseconds: u32,
    pub window_frames: usize,
    pub shift_frames: usize,
}

impl NemotronLatency {
    const fn new(shift_frames: u32) -> Self {
        Self {
            milliseconds: shift_frames * NEMOTRON_FEATURE_FRAME_MS,
            window_frames: shift_frames as usize + NEMOTRON_ENCODER_SUBSAMPLING + 1,
            shift_frames: shift_frames as usize,
        }
    }

    #[must_use]
    pub fn from_ms(milliseconds: u32) -> Option<Self> {
        NEMOTRON_LATENCIES
            .into_iter()
            .find(|latency| latency.milliseconds == milliseconds)
    }
}

pub const NEMOTRON_LATENCIES: [NemotronLatency; 5] = [
    NemotronLatency::new(8),
    NemotronLatency::new(16),
    NemotronLatency::new(32),
    NemotronLatency::new(56),
    NemotronLatency::new(112),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum NemotronPromptInput {
    Absent,
    Required,
    Optional,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NemotronExportSpec {
    pub files: TransducerFiles,
    pub blank_id: usize,
    pub vocabulary_size: Option<usize>,
    pub cache_channel_frames: usize,
    pub prompt_input: NemotronPromptInput,
    pub predictor_length_output: Option<&'static str>,
}

impl NemotronExportSpec {
    const fn official(
        blank_id: usize,
        cache_channel_frames: usize,
        prompt_input: NemotronPromptInput,
    ) -> Self {
        Self {
            files: TransducerFiles {
                encoder: "encoder.int8.onnx",
                decoder: "decoder.int8.onnx",
                joiner: "joiner.int8.onnx",
                tokens: "tokens.txt",
            },
            blank_id,
            vocabulary_size: Some(blank_id + 1),
            cache_channel_frames,
            prompt_input,
            predictor_length_output: Some("prednet_lengths"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronExport {
    OfficialEnglish,
    OfficialMultilingual,
    JapaneseFineTuned,
}

impl NemotronExport {
    pub const ALL: [Self; 3] = [
        Self::OfficialEnglish,
        Self::OfficialMultilingual,
        Self::JapaneseFineTuned,
    ];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::OfficialEnglish => "officialEnglish",
            Self::OfficialMultilingual => "officialMultilingual",
            Self::JapaneseFineTuned => "japaneseFineTuned",
        }
    }

    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|export| export.id() == id)
    }

    #[must_use]
    pub const fn model(self) -> AsrModel {
        match self {
            Self::OfficialEnglish => AsrModel::NemotronSpeechStreamingEn0_6BInt8,
            Self::OfficialMultilingual => AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            Self::JapaneseFineTuned => AsrModel::NemotronJaLocal,
        }
    }

    #[must_use]
    pub fn for_model(model: AsrModel) -> Option<Self> {
        Self::ALL.into_iter().find(|export| export.model() == model)
    }

    /// Returns the shared model files for every latency in this export.
    #[must_use]
    pub const fn native_required_files(self) -> &'static [&'static str] {
        match self {
            NemotronExport::JapaneseFineTuned => {
                const { &NemotronExport::JapaneseFineTuned.spec().files.required() }
            }
            NemotronExport::OfficialEnglish => {
                const { &NemotronExport::OfficialEnglish.spec().files.required() }
            }
            NemotronExport::OfficialMultilingual => {
                const { &NemotronExport::OfficialMultilingual.spec().files.required() }
            }
        }
    }

    #[must_use]
    pub const fn spec(self) -> NemotronExportSpec {
        match self {
            Self::OfficialEnglish => {
                NemotronExportSpec::official(1_024, 70, NemotronPromptInput::Absent)
            }
            Self::OfficialMultilingual => {
                NemotronExportSpec::official(13_087, 56, NemotronPromptInput::Required)
            }
            Self::JapaneseFineTuned => NemotronExportSpec {
                files: TransducerFiles {
                    encoder: "encoder.int8.onnx",
                    decoder: "decoder.onnx",
                    joiner: "joiner.onnx",
                    tokens: "tokens.txt",
                },
                blank_id: 0,
                // The tuned release supplies its own vocabulary.
                vocabulary_size: None,
                cache_channel_frames: 56,
                prompt_input: NemotronPromptInput::Optional,
                predictor_length_output: None,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemotronContract {
    pub export: NemotronExport,
    pub latency: NemotronLatency,
}

impl NemotronContract {
    #[must_use]
    pub fn for_model_config(model_config: AsrModelConfig) -> Option<Self> {
        Some(Self {
            export: NemotronExport::for_model(model_config.model)?,
            latency: NemotronLatency::from_ms(model_config.latency_ms()?)?,
        })
    }

    #[must_use]
    pub const fn cache_channel_shape(self) -> [usize; 4] {
        [
            1,
            NEMOTRON.cache_layers,
            self.export.spec().cache_channel_frames,
            NEMOTRON.encoder_width,
        ]
    }

    #[must_use]
    pub fn japanese_fine_tuned(milliseconds: u32) -> Option<Self> {
        NemotronLatency::from_ms(milliseconds).map(|latency| Self {
            export: NemotronExport::JapaneseFineTuned,
            latency,
        })
    }
}
