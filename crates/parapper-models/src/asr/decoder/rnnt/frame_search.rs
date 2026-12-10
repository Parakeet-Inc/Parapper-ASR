use anyhow::Result;

use super::beam::{
    ActiveStatelessHypothesis, AlignmentArena, TokenPrefixArena, expand_stateless_frame,
    rank_stateless_hypotheses,
};
use super::network::{
    StatelessRnntBeamConfig, StatelessRnntHypothesis, StatelessRnntNetwork,
    StatelessRnntScoreNormalization, StatelessRnntTopTokenAlgorithm,
};
use super::unique_context_layout;
use crate::decoder::hotword::HotwordContextGraph;

/// Frame-stepped form of the native modified beam search for asynchronous model runtimes.
pub struct StatelessRnntFrameSearch {
    config: StatelessRnntBeamConfig,
    vocab_size: usize,
    blank_id: usize,
    frame: usize,
    beam: Vec<ActiveStatelessHypothesis>,
    prefixes: TokenPrefixArena,
    alignments: AlignmentArena,
    hotwords: Option<HotwordContextGraph>,
}

impl StatelessRnntFrameSearch {
    #[must_use]
    pub fn new(
        config: StatelessRnntBeamConfig,
        vocab_size: usize,
        blank_id: usize,
        hotwords: Option<HotwordContextGraph>,
    ) -> Self {
        let hotword_state = hotwords.as_ref().map_or(0, HotwordContextGraph::root);
        Self {
            config,
            vocab_size,
            blank_id,
            frame: 0,
            beam: vec![ActiveStatelessHypothesis {
                score: 0.0,
                prefix_id: 0,
                alignment_id: 0,
                hotword_state,
            }],
            prefixes: TokenPrefixArena::new(config.initial_context),
            alignments: AlignmentArena::new(),
            hotwords,
        }
    }

    #[must_use]
    pub fn contexts(&self) -> Vec<[i64; 2]> {
        let contexts = self
            .beam
            .iter()
            .map(|hypothesis| self.prefixes.nodes[hypothesis.prefix_id].context)
            .collect::<Vec<_>>();
        if self.config.deduplicate_contexts {
            unique_context_layout(&contexts).0
        } else {
            contexts
        }
    }

    /// Expands one encoder frame from vocabulary rows in `contexts()` order.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible logit dimensions or an invalid search state.
    pub fn push_logits(&mut self, logits: Vec<f32>) -> Result<()> {
        self.beam = expand_stateless_frame(
            &mut FrameLogits(logits),
            &[],
            self.frame,
            self.vocab_size,
            self.blank_id,
            self.config,
            &self.beam,
            &mut self.prefixes,
            &mut self.alignments,
            StatelessRnntTopTokenAlgorithm::CutoffBinarySearch,
            StatelessRnntScoreNormalization::SparseLogNormalizer,
            self.hotwords.as_ref(),
            None,
        )?;
        self.frame += 1;
        Ok(())
    }

    /// Discards an utterance and retains the configured hotword graph.
    pub fn reset(&mut self) {
        *self = Self::new(
            self.config,
            self.vocab_size,
            self.blank_id,
            self.hotwords.take(),
        );
    }

    #[must_use]
    pub fn finish(self) -> (Vec<StatelessRnntHypothesis>, Option<HotwordContextGraph>) {
        let ranked = rank_stateless_hypotheses(
            self.beam,
            &self.prefixes,
            &self.alignments,
            self.config,
            self.hotwords.as_ref(),
        );
        (ranked, self.hotwords)
    }
}

struct FrameLogits(Vec<f32>);

impl StatelessRnntNetwork for FrameLogits {
    fn logits(&mut self, _: &[f32], _: &[[i64; 2]]) -> Result<Vec<f32>> {
        Ok(std::mem::take(&mut self.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{
        hotword::HotwordEntry,
        reazon_hotword::{reazon_hotword_graph, transcript_from_tokens_with_hotwords},
        rnnt::StatelessRnntPruning,
    };

    #[test]
    fn stepped_beam_boosts_a_completed_reading_and_rewrites_its_surface() {
        let tokens = ["<blk>", "近", "と", "う", "ト", "ウ"].map(str::to_owned);
        let word = HotwordEntry {
            surface: "東京".into(),
            readings: vec!["とう".into()],
            phrase_score: None,
        };
        let mut config = StatelessRnntBeamConfig::model_reference(4, 0);
        config.initial_context = [-1, 0];
        config.pruning = StatelessRnntPruning::FullPrefix;
        for use_hotword in [false, true] {
            let graph = use_hotword
                .then(|| reazon_hotword_graph(&tokens, std::slice::from_ref(&word)).unwrap());
            let mut search = StatelessRnntFrameSearch::new(config, tokens.len(), 0, graph);
            for frame in 0..2 {
                let logits = search
                    .contexts()
                    .into_iter()
                    .flat_map(|[_, previous]| match (frame, previous) {
                        (0, _) => [-8.0, 0.0, -0.5, -8.0, -8.0, -8.0],
                        (1, 2) => [-8.0, -8.0, -8.0, 0.0, -8.0, -8.0],
                        _ => [0.0, -8.0, -8.0, -8.0, -8.0, -8.0],
                    })
                    .collect();
                search.push_logits(logits).unwrap();
            }
            let (ranked, graph) = search.finish();
            let best = &ranked[0];
            if let Some(graph) = graph {
                let transcript = transcript_from_tokens_with_hotwords(
                    &tokens,
                    &best.token_ids,
                    Some(&best.timestamps),
                    &graph,
                );
                assert_eq!(best.token_ids, [2, 3]);
                assert_eq!(best.timestamps, [0, 1]);
                assert_eq!(transcript.text, "東京");
                assert_eq!(transcript.tokens[0].start_sec, Some(0.0));
                assert_eq!(transcript.tokens[0].duration_sec, Some(0.08));
            } else {
                assert_eq!(best.token_ids, [1]);
                assert_eq!(best.timestamps, [0]);
            }
        }
    }
}
