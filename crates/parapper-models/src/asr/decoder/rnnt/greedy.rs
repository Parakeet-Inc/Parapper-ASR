use anyhow::{Result, bail, ensure};

use super::network::{RnntHypothesis, RnntNetwork, token_context_id};

pub(super) fn best_token(logits: &[f32], vocab_size: usize) -> Result<usize> {
    ensure!(
        logits.len() == vocab_size,
        "RNN-T joiner vocabulary changed"
    );
    let best = logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (index, &value)| {
            if value > best.1 { (index, value) } else { best }
        });
    ensure!(best.1.is_finite(), "invalid RNN-T joiner scores");
    Ok(best.0)
}

/// Greedy search for a stateless two-token predictor. Each joiner result
/// consumes one encoder frame, including when the selected token is blank.
pub struct StatelessRnntGreedy {
    context: [i64; 2],
    blank_id: usize,
    vocab_size: usize,
    frame: usize,
    token_ids: Vec<usize>,
    timestamps: Vec<usize>,
}

impl StatelessRnntGreedy {
    #[must_use]
    pub fn new(context: [i64; 2], blank_id: usize, vocab_size: usize) -> Self {
        Self {
            context,
            blank_id,
            vocab_size,
            frame: 0,
            token_ids: Vec::new(),
            timestamps: Vec::new(),
        }
    }

    #[must_use]
    pub fn context(&self) -> [i64; 2] {
        self.context
    }

    /// Returns whether a token was emitted.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid logit dimensions or scores.
    pub fn push_logits(&mut self, logits: &[f32]) -> Result<bool> {
        let token = best_token(logits, self.vocab_size)?;
        let emitted = token != self.blank_id;
        if emitted {
            self.context = [self.context[1], token_context_id(token)];
            self.token_ids.push(token);
            self.timestamps.push(self.frame);
        }
        self.frame += 1;
        Ok(emitted)
    }

    #[must_use]
    pub fn finish(self) -> (Vec<usize>, Vec<usize>) {
        (self.token_ids, self.timestamps)
    }
}

/// Greedy search for a recurrent predictor. The runtime owns the predictor
/// tensors and gives the search a candidate state for each joiner result.
pub struct RnntGreedy<S> {
    hypothesis: RnntHypothesis<S>,
    blank_id: usize,
    vocab_size: usize,
    symbols_per_frame: usize,
    emitted_in_frame: usize,
}

impl<S> RnntGreedy<S> {
    #[must_use]
    pub fn new(
        hypothesis: RnntHypothesis<S>,
        blank_id: usize,
        vocab_size: usize,
        symbols_per_frame: usize,
    ) -> Self {
        Self {
            hypothesis,
            blank_id,
            vocab_size,
            symbols_per_frame,
            emitted_in_frame: 0,
        }
    }

    #[must_use]
    pub fn frame(&self) -> usize {
        self.hypothesis.frame_offset
    }

    #[must_use]
    pub fn label(&self) -> usize {
        self.hypothesis.last_token.unwrap_or(self.blank_id)
    }

    #[must_use]
    pub fn hypothesis(&self) -> &RnntHypothesis<S> {
        &self.hypothesis
    }

    /// Advances the search and returns whether the predictor candidate was committed.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid logit dimensions or scores.
    pub fn push_logits(&mut self, logits: &[f32], candidate_state: S) -> Result<bool> {
        if self.symbols_per_frame == 0 {
            bail!("RNN-T symbol limit must be positive");
        }
        let token = best_token(logits, self.vocab_size)?;
        let emitted = token != self.blank_id;
        if emitted {
            self.hypothesis.token_ids.push(token);
            self.hypothesis.timestamps.push(self.frame());
            self.hypothesis.state = candidate_state;
            self.hypothesis.last_token = Some(token);
            self.emitted_in_frame += 1;
        }
        if !emitted || self.emitted_in_frame == self.symbols_per_frame {
            self.hypothesis.frame_offset += 1;
            self.emitted_in_frame = 0;
        }
        Ok(emitted)
    }

    #[must_use]
    pub fn into_hypothesis(self) -> RnntHypothesis<S> {
        self.hypothesis
    }
}

/// Runs greedy RNN-T decoding, optionally continuing an existing hypothesis.
///
/// # Errors
///
/// Returns an error for an invalid encoder shape or a predictor/joiner inference failure.
pub fn greedy_rnnt<N: RnntNetwork>(
    network: &mut N,
    encoder: &[f32],
    frames: usize,
    encoder_dim: usize,
    blank_id: usize,
    max_symbols_per_frame: usize,
    previous: Option<RnntHypothesis<N::State>>,
) -> Result<RnntHypothesis<N::State>> {
    if frames == 0 || encoder_dim == 0 || encoder.len() != frames * encoder_dim {
        bail!("invalid RNNT encoder shape");
    }
    let mut hypothesis = previous.unwrap_or_else(|| RnntHypothesis::new(network.initial_state()));
    if max_symbols_per_frame == 0 {
        hypothesis.frame_offset += frames;
        return Ok(hypothesis);
    }
    let vocabulary_size = network.vocabulary_size();
    if blank_id >= vocabulary_size {
        bail!("RNN-T blank token is outside the vocabulary");
    }
    let mut search = RnntGreedy::new(hypothesis, blank_id, vocabulary_size, max_symbols_per_frame);
    let start = search.frame();
    for time in 0..frames {
        let frame = (0..encoder_dim)
            .map(|feature| encoder[feature * frames + time])
            .collect::<Vec<_>>();
        while search.frame() == start + time {
            let (prediction, candidate_state) =
                network.predictor(search.label(), &search.hypothesis().state)?;
            let logits = network.joiner(&frame, &prediction)?;
            search.push_logits(&logits, candidate_state)?;
        }
    }
    Ok(search.into_hypothesis())
}

#[cfg(test)]
mod tests {
    use super::{RnntGreedy, RnntHypothesis, StatelessRnntGreedy};

    #[test]
    fn stateless_greedy_emits_one_token_per_frame_and_blank_preserves_context() {
        let mut search = StatelessRnntGreedy::new([-1, 0], 0, 3);
        for (context, scores) in [
            ([-1, 0], [1.0, 0.0, 0.0]),
            ([-1, 0], [0.0, 1.0, 1.0]),
            ([0, 1], [1.0, 0.0, 0.0]),
            ([0, 1], [0.0, 0.0, 1.0]),
        ] {
            assert_eq!(search.context(), context);
            search.push_logits(&scores).unwrap();
        }
        assert_eq!(search.finish(), (vec![1, 2], vec![1, 3]));
    }

    #[test]
    fn recurrent_greedy_commits_only_emissions_and_keeps_absolute_frames_across_windows() {
        // The Japanese browser export has blank 0. The pinned native exports have it last.
        for (blank, token) in [(0, 2), (2, 0)] {
            let mut search = RnntGreedy::new(RnntHypothesis::new("initial"), blank, 3, 2);
            let mut emit = [0.0; 3];
            emit[token] = 1.0;
            let mut silence = [0.0; 3];
            silence[blank] = 1.0;

            assert_eq!(search.label(), blank);
            assert!(search.push_logits(&emit, "first token").unwrap());
            assert_eq!(search.frame(), 0);
            assert!(search.push_logits(&emit, "second token").unwrap());
            assert_eq!(search.frame(), 1);
            assert!(!search.push_logits(&silence, "uncommitted").unwrap());

            let mut search = RnntGreedy::new(search.into_hypothesis(), blank, 3, 2);
            assert_eq!(search.frame(), 2);
            assert_eq!(search.label(), token);
            assert_eq!(search.hypothesis().state, "second token");
            assert!(search.push_logits(&emit, "third token").unwrap());
            assert!(!search.push_logits(&silence, "uncommitted").unwrap());
            assert_eq!(
                search.into_hypothesis(),
                RnntHypothesis {
                    token_ids: vec![token; 3],
                    timestamps: vec![0, 0, 2],
                    state: "third token",
                    last_token: Some(token),
                    frame_offset: 3,
                },
            );
        }
    }
}
