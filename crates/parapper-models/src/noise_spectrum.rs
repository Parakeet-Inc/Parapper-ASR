//! Stateful analysis and overlap-add used with the UL-UNAS streaming graph.

use std::sync::Arc;

use anyhow::{Result, ensure};
use num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::nc_contract::UL_UNAS;

const FFT_SIZE: usize = UL_UNAS.fft_size as usize;
const FFT_SIZE_F32: f32 = UL_UNAS.fft_size as f32;
pub const HOP_SIZE: usize = UL_UNAS.hop_size;
const FREQ_BINS: usize = UL_UNAS.frequency_bins();

pub struct NoiseSpectrum {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    window: [f32; FFT_SIZE],
    previous_hop: [f32; HOP_SIZE],
    overlap: [f32; FFT_SIZE],
    norm: [f32; FFT_SIZE],
}

impl Default for NoiseSpectrum {
    fn default() -> Self {
        Self::new()
    }
}

impl NoiseSpectrum {
    #[must_use]
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let mut window = [0.0; FFT_SIZE];
        for (index, weight) in (0..UL_UNAS.fft_size).zip(&mut window) {
            let phase = 2.0 * std::f32::consts::PI * f32::from(index) / FFT_SIZE_F32;
            *weight = 0.5 - 0.5 * phase.cos();
        }
        Self {
            forward: planner.plan_fft_forward(FFT_SIZE),
            inverse: planner.plan_fft_inverse(FFT_SIZE),
            window,
            previous_hop: [0.0; HOP_SIZE],
            overlap: [0.0; FFT_SIZE],
            norm: [0.0; FFT_SIZE],
        }
    }

    /// Analyzes a hop of PCM and returns packed real/imaginary bins.
    ///
    /// # Errors
    /// Returns an error for an invalid hop length or FFT failure.
    pub fn analyze(&mut self, hop: &[f32]) -> Result<Vec<f32>> {
        ensure!(hop.len() == HOP_SIZE, "invalid UL-UNAS hop size");
        let mut frame = [0.0; FFT_SIZE];
        frame[..HOP_SIZE].copy_from_slice(&self.previous_hop);
        frame[HOP_SIZE..].copy_from_slice(hop);
        for (sample, window) in frame.iter_mut().zip(&self.window) {
            *sample *= *window;
        }
        let mut spectrum = self.forward.make_output_vec();
        self.forward.process(&mut frame, &mut spectrum)?;
        self.previous_hop.copy_from_slice(hop);
        Ok(spectrum.iter().flat_map(|bin| [bin.re, bin.im]).collect())
    }

    /// Synthesizes the enhanced hop, delayed by one hop relative to the input.
    ///
    /// # Errors
    /// Returns an error for an invalid spectrum or inverse FFT failure.
    pub fn synthesize(&mut self, bins: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            bins.len() == FREQ_BINS * UL_UNAS.complex_components,
            "invalid UL-UNAS spectrum size"
        );
        let mut spectrum = bins
            .chunks_exact(UL_UNAS.complex_components)
            .map(|bin| Complex32::new(bin[0], bin[1]))
            .collect::<Vec<_>>();
        // A real output has real-valued DC and Nyquist bins.
        spectrum[0].im = 0.0;
        spectrum[FREQ_BINS - 1].im = 0.0;
        let mut frame = self.inverse.make_output_vec();
        self.inverse.process(&mut spectrum, &mut frame)?;
        for (((sample, window), overlap), norm) in frame
            .iter()
            .zip(&self.window)
            .zip(&mut self.overlap)
            .zip(&mut self.norm)
        {
            *overlap += (*sample / FFT_SIZE_F32) * *window;
            *norm += *window * *window;
        }
        let output = self.overlap[..HOP_SIZE]
            .iter()
            .zip(&self.norm)
            .map(|(sample, weight)| {
                if *weight > 1.0e-6 {
                    sample / weight
                } else {
                    0.0
                }
            })
            .collect();
        self.overlap.copy_within(HOP_SIZE.., 0);
        self.norm.copy_within(HOP_SIZE.., 0);
        self.overlap[HOP_SIZE..].fill(0.0);
        self.norm[HOP_SIZE..].fill(0.0);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::{HOP_SIZE, NoiseSpectrum};

    #[test]
    fn overlap_add_preserves_pcm_with_one_hop_of_delay() {
        let original: Vec<f32> = (0..256_u16)
            .map(|index| (f32::from(index) * 0.17).sin())
            .collect();
        let mut frontend = NoiseSpectrum::new();
        let bins = frontend.analyze(&original).unwrap();
        let startup = frontend.synthesize(&bins).unwrap();
        assert!(startup.iter().all(|sample| sample.abs() < 0.0001));
        let bins = frontend.analyze(&[0.0; HOP_SIZE]).unwrap();
        let delayed = frontend.synthesize(&bins).unwrap();
        assert!(
            delayed
                .iter()
                .zip(&original)
                .all(|(a, b)| (a - b).abs() < 0.0001)
        );
    }
}
