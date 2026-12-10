use super::network::{FusedTdtHypothesis, FusedTdtStep, split_logits};
use crate::decoder::tdt::{NVIDIA_GREEDY_MAX_SYMBOLS_PER_STEP, TDT_DURATIONS};
use anyhow::{Result, anyhow, bail};

/// Runs NVIDIA-compatible greedy TDT decoding over a fused decoder/joint graph.
///
/// This mirrors `parapper_models::asr::decoder::tdt::greedy_tdt` exactly: the
/// blank id acts as SOS for the first step only, the predictor state commits
/// only on a non-blank emission, and the pinned `NeMo` ten-symbol safeguard
/// advances one frame after ten duration-0 predictions.
///
/// # Errors
///
/// Returns an error for an invalid encoder shape or a fused inference failure.
pub fn greedy_fused_tdt<N: FusedTdtStep>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    blank_id: usize,
) -> Result<FusedTdtHypothesis<N::State>> {
    if frames == 0 || encoder_dim == 0 || encoder.len() != frames * encoder_dim {
        bail!("invalid fused TDT encoder shape");
    }
    if encoder.iter().any(|value| !value.is_finite()) {
        bail!("fused TDT encoder contains a non-finite value");
    }
    let mut hypothesis = FusedTdtHypothesis {
        score: 0.0,
        token_ids: Vec::new(),
        timestamps: Vec::new(),
        durations: Vec::new(),
        state: network.initial_state(),
        last_frame: 0,
    };
    let mut last_token = None;
    let mut time = 0;
    while time < frames {
        let frame = (0..encoder_dim)
            .map(|feature| encoder[feature * frames + time])
            .collect::<Vec<_>>();
        let mut symbols_added = 0;
        let mut skip;
        loop {
            let label = last_token.unwrap_or(blank_id);
            let (logits, hidden_prime) = network.step(&frame, label, &hypothesis.state)?;
            let (token_logits, duration_logits) = split_logits(&logits, blank_id + 1)?;
            let (token, token_score) = argmax(token_logits)?;
            let (duration_index, _) = argmax(duration_logits)?;
            skip = TDT_DURATIONS[duration_index];

            if token != blank_id {
                hypothesis.token_ids.push(token);
                hypothesis.timestamps.push(time);
                hypothesis.durations.push(skip);
                hypothesis.score += token_score;
                hypothesis.state = hidden_prime;
                last_token = Some(token);
            }

            symbols_added += 1;
            time += skip;
            if skip != 0 || symbols_added == NVIDIA_GREEDY_MAX_SYMBOLS_PER_STEP {
                break;
            }
        }
        if skip == 0 && symbols_added == NVIDIA_GREEDY_MAX_SYMBOLS_PER_STEP {
            time += 1;
        }
    }
    hypothesis.last_frame = time;
    Ok(hypothesis)
}

fn argmax(values: &[f32]) -> Result<(usize, f32)> {
    let (&first, rest) = values
        .split_first()
        .ok_or_else(|| anyhow!("cannot take argmax of an empty tensor"))?;
    Ok(rest
        .iter()
        .copied()
        .enumerate()
        .fold((0, first), |best, (index, value)| {
            if value > best.1 {
                (index + 1, value)
            } else {
                best
            }
        }))
}
