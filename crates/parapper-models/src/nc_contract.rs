//! Model contract of the 16 kHz streaming UL-UNAS export.

use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheTensor {
    pub input: &'static str,
    pub output: &'static str,
    pub shape: [usize; 2],
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UlUnasContract {
    pub filename: &'static str,
    pub sample_rate_hz: u32,
    pub fft_size: u16,
    pub hop_size: usize,
    pub complex_components: usize,
    pub spectrum_input: &'static str,
    pub spectrum_output: &'static str,
    pub conv_cache: CacheTensor,
    pub tfa_cache: CacheTensor,
    pub inter_cache: CacheTensor,
}

impl UlUnasContract {
    #[must_use]
    pub const fn frequency_bins(self) -> usize {
        self.fft_size as usize / 2 + 1
    }

    #[must_use]
    pub const fn spectrum_shape(self) -> [usize; 4] {
        [1, self.frequency_bins(), 1, self.complex_components]
    }

    /// The synthesis window delays output by one STFT hop.
    #[must_use]
    pub const fn output_delay_samples(self) -> usize {
        self.hop_size
    }
}

pub const UL_UNAS: UlUnasContract = UlUnasContract {
    filename: "ulunas_stream_simple.onnx",
    sample_rate_hz: crate::SAMPLE_RATE_HZ,
    fft_size: 512,
    hop_size: 256,
    complex_components: 2,
    spectrum_input: "mix",
    spectrum_output: "enh",
    conv_cache: CacheTensor {
        input: "conv_cache",
        output: "conv_cache_out",
        shape: [1, 5358],
    },
    tfa_cache: CacheTensor {
        input: "tfa_cache",
        output: "tfa_cache_out",
        shape: [1, 402],
    },
    inter_cache: CacheTensor {
        input: "inter_cache",
        output: "inter_cache_out",
        shape: [1, 1056],
    },
};
