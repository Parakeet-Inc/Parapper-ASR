use anyhow::{Result, anyhow};

use crate::{AsrTranscript, asr::contracts::NEMOTRON_ENCODER_FRAME_SECONDS};

use super::rnnt::RnntHypothesis;

/// Detokenizes a Nemotron hypothesis, retaining the timestamps of visible tokens.
///
/// # Errors
///
/// Returns an error if the hypothesis contains an unknown token.
#[allow(
    clippy::cast_precision_loss,
    reason = "transcript timestamps are measured in f32 seconds"
)]
pub fn transcript<S>(tokens: &[String], hypothesis: &RnntHypothesis<S>) -> Result<AsrTranscript> {
    let mut token_texts = Vec::new();
    let mut timestamps = Vec::new();
    for (&id, &frame) in hypothesis.token_ids.iter().zip(&hypothesis.timestamps) {
        let token = tokens
            .get(id)
            .ok_or_else(|| anyhow!("Nemotron emitted unknown token id {id}"))?;
        if token.starts_with('<') && token.ends_with('>') {
            continue;
        }
        token_texts.push(token.replace('▁', " "));
        timestamps.push(frame as f32 * NEMOTRON_ENCODER_FRAME_SECONDS);
    }
    let (text, pieces) = detokenize_cjk_tokens(&token_texts);
    Ok(AsrTranscript::from_parts(
        text,
        pieces,
        Some(&timestamps),
        None,
    ))
}

fn detokenize_cjk_tokens(token_texts: &[String]) -> (String, Vec<String>) {
    let chars = token_texts
        .iter()
        .enumerate()
        .flat_map(|(token_index, text)| text.chars().map(move |character| (token_index, character)))
        .collect::<Vec<_>>();
    let mut normalized = vec![String::new(); token_texts.len()];
    for (index, &(token_index, character)) in chars.iter().enumerate() {
        let remove = character == ' '
            && index > 0
            && index + 1 < chars.len()
            && is_cjk(chars[index - 1].1)
            && is_cjk(chars[index + 1].1);
        if !remove {
            normalized[token_index].push(character);
        }
    }
    (normalized.concat(), normalized)
}

fn is_cjk(character: char) -> bool {
    matches!(character as u32, 0x3040..=0x30ff | 0x3400..=0x9fff | 0xac00..=0xd7af)
}

#[cfg(test)]
mod tests {
    use super::{RnntHypothesis, transcript};

    #[test]
    fn nemotron_transcript_hides_control_tokens_and_preserves_visible_timing() {
        let vocabulary = ["<lang>", "▁う", "▁ち", "▁no", "▁中", "▁学"].map(str::to_owned);
        let hypothesis = RnntHypothesis {
            token_ids: vec![0, 1, 2, 3, 4, 5],
            timestamps: vec![0, 1, 1, 2, 2, 3],
            ..RnntHypothesis::new(())
        };
        let decoded = transcript(&vocabulary, &hypothesis).unwrap();
        assert_eq!(decoded.text, "うち no 中学");
        let tokens = decoded
            .tokens
            .iter()
            .map(|token| {
                (
                    token.text.as_str(),
                    token.start_sec,
                    token.char_range.clone(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            tokens,
            vec![
                (" う", Some(0.08), Some(0..1)),
                ("ち", Some(0.08), Some(1..2)),
                (" no", Some(0.16), Some(2..5)),
                (" 中", Some(0.16), Some(5..7)),
                ("学", Some(0.24), Some(7..8)),
            ]
        );
    }
}
