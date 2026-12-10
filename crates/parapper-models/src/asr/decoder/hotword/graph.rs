use super::{HotwordMatch, HotwordPathKind, HotwordTokenPath};
use anyhow::{Result, bail};
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct Node {
    prefix_score: f32,
    terminal: bool,
    terminal_paths: Vec<usize>,
    terminal_phrase_score: Option<f32>,
    fail: usize,
    fallback_score: f32,
    final_score: f32,
    tokens: Vec<usize>,
    children: Vec<(usize, usize)>,
    injectable_children: Vec<usize>,
    continuation_tokens: Vec<usize>,
}

impl Node {
    fn root() -> Self {
        Self {
            prefix_score: 0.0,
            terminal: false,
            terminal_paths: Vec::new(),
            terminal_phrase_score: None,
            fail: 0,
            fallback_score: 0.0,
            final_score: 0.0,
            tokens: Vec::new(),
            children: Vec::new(),
            injectable_children: Vec::new(),
            continuation_tokens: Vec::new(),
        }
    }

    fn child(&self, token: usize) -> Option<usize> {
        self.children
            .iter()
            .find_map(|&(child_token, child)| (child_token == token).then_some(child))
    }
}

/// A trie/context graph used to add a fixed bonus to configured token words.
///
/// The state is an index into a pending trie prefix. Completed prefixes stay
/// pending while a longer word remains possible. Mismatch and finalization
/// settle the longest completed word and reconsider its unconsumed suffix.
/// Surface replacement separately requires a multiplier at least as high as each prefix's;
/// scoring still applies weaker long words so suppression remains effective.
#[derive(Debug, Clone)]
pub struct HotwordContextGraph {
    nodes: Vec<Node>,
    paths: Vec<HotwordTokenPath>,
    surface_eligible_paths: Vec<bool>,
}

impl HotwordContextGraph {
    /// Builds a graph from token-id words and a positive finite token score.
    ///
    /// Empty words are rejected because they would be terminal at the root and
    /// have no meaningful streaming transition. Duplicate words are harmless
    /// and are merged into the existing trie path.
    ///
    /// # Errors
    ///
    /// Returns an error when a phrase is empty or `token_score` is not finite
    /// and strictly positive.
    pub fn new(words: Vec<Vec<usize>>, token_score: f32) -> Result<Self> {
        if !token_score.is_finite() || token_score <= 0.0 {
            bail!("hotword token_score must be finite and greater than zero");
        }
        if words.iter().any(Vec::is_empty) {
            bail!("hotword words must not be empty");
        }

        let paths = words
            .into_iter()
            .enumerate()
            .map(|(entry_id, tokens)| HotwordTokenPath {
                tokens,
                entry_id,
                surface: String::new(),
                kind: HotwordPathKind::Surface,
                phrase_score: None,
            })
            .collect();
        Self::from_token_paths(paths, token_score)
    }

    /// Builds a graph from tokenized surface and reading paths with legacy
    /// per-token prefix scoring. Optional `phrase_score` values are still
    /// interpreted as likelihood multipliers and converted to a terminal log
    /// adjustment.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid scores, empty paths, or ambiguous surfaces.
    pub fn from_token_paths(paths: Vec<HotwordTokenPath>, token_score: f32) -> Result<Self> {
        if !token_score.is_finite() || token_score <= 0.0 {
            bail!("hotword token_score must be finite and greater than zero");
        }
        Self::build(paths, PrefixScoring::PerToken(token_score))
    }

    /// Builds a graph whose completed paths receive one phrase-level
    /// likelihood multiplier, independent of their token length.
    ///
    /// During search, `ln(phrase_multiplier)` is distributed over each path's
    /// tokens. Shared prefixes retain the strongest provisional score and are
    /// corrected at divergence or completion, so every completed path receives
    /// exactly one `ln(phrase_multiplier)` bonus.
    ///
    /// # Errors
    ///
    /// Returns an error when the multiplier is not finite and greater than
    /// zero, or when a token path violates the normal graph contract.
    pub fn from_token_paths_with_phrase_multiplier(
        paths: Vec<HotwordTokenPath>,
        phrase_multiplier: f32,
    ) -> Result<Self> {
        if !phrase_multiplier.is_finite() || phrase_multiplier <= 0.0 {
            bail!("hotword phrase_multiplier must be finite and greater than zero");
        }
        Self::build(paths, PrefixScoring::PhraseMultiplier(phrase_multiplier))
    }

    fn build(paths: Vec<HotwordTokenPath>, scoring: PrefixScoring) -> Result<Self> {
        if paths.iter().any(|path| path.tokens.is_empty()) {
            bail!("hotword words must not be empty");
        }
        for path in &paths {
            if !path.surface.is_empty() && path.surface.trim().is_empty() {
                bail!("hotword surface must not be empty");
            }
            PrefixScoring::validate_phrase_multiplier(path.phrase_score)?;
        }

        // A reading path must never silently select one of two homophones.
        // Identical registrations for the same surface are harmless.
        let mut path_surfaces = HashMap::<Vec<usize>, String>::new();
        for path in &paths {
            if let Some(previous) = path_surfaces.insert(path.tokens.clone(), path.surface.clone())
                && previous != path.surface
            {
                bail!(
                    "hotword token path matches multiple surfaces: {previous:?} and {:?}",
                    path.surface
                );
            }
        }
        // A weaker extension cannot replace its stronger prefix's surface.
        // Keep every path in the scoring graph: a completed weaker long word
        // must still replace the short word's score, including negative bias.
        // The surface-only filter also lets the remaining suffix match independently.
        let surface_eligible_paths = paths
            .iter()
            .map(|path| {
                let multiplier = scoring.effective_multiplier(path.phrase_score);
                !paths.iter().any(|prefix| {
                    prefix.tokens.len() < path.tokens.len()
                        && path.tokens.starts_with(&prefix.tokens)
                        && scoring.effective_multiplier(prefix.phrase_score) > multiplier
                })
            })
            .collect();
        let mut graph = Self {
            nodes: vec![Node::root()],
            paths,
            surface_eligible_paths,
        };
        for path_id in 0..graph.paths.len() {
            let path = &graph.paths[path_id];
            let mut state = graph.root();
            let path_length = path.tokens.len();
            for (token_index, &token) in path.tokens.iter().enumerate() {
                let prefix_score =
                    scoring.prefix_score(path.phrase_score, token_index + 1, path_length);
                if scoring.injects_path(path.phrase_score)
                    && !graph.nodes[state].injectable_children.contains(&token)
                {
                    graph.nodes[state].injectable_children.push(token);
                }
                let next = graph.nodes[state].child(token);
                state = if let Some(next) = next {
                    graph.nodes[next].prefix_score =
                        graph.nodes[next].prefix_score.max(prefix_score);
                    next
                } else {
                    let next = graph.nodes.len();
                    let mut tokens = graph.nodes[state].tokens.clone();
                    tokens.push(token);
                    graph.nodes.push(Node {
                        prefix_score,
                        terminal: false,
                        terminal_paths: Vec::new(),
                        terminal_phrase_score: None,
                        fail: 0,
                        fallback_score: 0.0,
                        final_score: 0.0,
                        tokens,
                        children: Vec::new(),
                        injectable_children: Vec::new(),
                        continuation_tokens: Vec::new(),
                    });
                    graph.nodes[state].children.push((token, next));
                    next
                };
            }
            graph.nodes[state].terminal = true;
            graph.nodes[state].terminal_paths.push(path_id);
            // Keep the completed word's own score, independent of stronger
            // speculative scores contributed by descendants.
            let score = scoring.prefix_score(path.phrase_score, path_length, path_length)
                + scoring
                    .terminal_adjustment(path.phrase_score)
                    .unwrap_or(0.0);
            graph.nodes[state].terminal_phrase_score = Some(score);
        }
        graph.build_failure_links();
        Ok(graph)
    }

    /// Returns the root state (always zero).
    #[must_use]
    pub fn root(&self) -> usize {
        0
    }

    /// Advances one token and returns `(score_delta, next_state)`.
    ///
    /// A completed leaf commits immediately. A completed prefix stays pending
    /// so a longer match replaces its bonus rather than adding another bonus.
    #[must_use]
    pub fn forward(&self, state: usize, token: usize) -> (f32, usize) {
        let mut candidate = state;
        let mut delta = 0.0;
        loop {
            if let Some(next) = self.nodes[candidate].child(token) {
                let node = &self.nodes[next];
                delta += node.prefix_score - self.nodes[candidate].prefix_score;
                return (
                    delta,
                    if node.terminal && node.children.is_empty() {
                        0
                    } else {
                        next
                    },
                );
            }
            if candidate == 0 {
                return (delta, 0);
            }
            delta += self.nodes[candidate].fallback_score;
            candidate = self.nodes[candidate].fail;
        }
    }

    /// Settles completed words and removes speculative bonuses at an utterance boundary.
    #[must_use]
    pub fn finalize(&self, state: usize) -> f32 {
        self.nodes[state].final_score
    }

    /// Returns tokens that can continue the prefix represented by `state`.
    #[must_use]
    pub fn continuation_tokens(&self, state: usize) -> &[usize] {
        &self.nodes[state].continuation_tokens
    }

    /// Iterates tokens on arcs directly leaving `state`.
    ///
    /// Unlike [`Self::continuation_tokens`], this excludes arcs reachable only
    /// through failure links or by restarting from the root. It is intended
    /// for fixed-width pre-Top-K context biasing, so neutral and suppressing
    /// phrase multipliers are excluded as well.
    pub fn direct_continuation_tokens(&self, state: usize) -> impl Iterator<Item = usize> + '_ {
        self.nodes[state].injectable_children.iter().copied()
    }

    /// Finds non-overlapping longest surface-eligible paths in a completed token
    /// sequence. This is deliberately a post-processing pass: beam state does
    /// not need to carry surface strings or match spans.
    #[must_use]
    pub fn find_matches(&self, token_ids: &[usize]) -> Vec<HotwordMatch> {
        let mut matches = Vec::new();
        let mut cursor = 0;
        while cursor < token_ids.len() {
            let best = self
                .paths
                .iter()
                .enumerate()
                .filter_map(|(path_id, path)| {
                    let end = cursor.checked_add(path.tokens.len())?;
                    (self.surface_eligible_paths[path_id]
                        && end <= token_ids.len()
                        && token_ids[cursor..end] == path.tokens
                        && !path.surface.is_empty())
                    .then_some((path_id, end))
                })
                .max_by_key(|&(path_id, end)| {
                    let kind_rank = u8::from(self.paths[path_id].kind == HotwordPathKind::Reading);
                    (end, kind_rank, path_id)
                });
            if let Some((path_id, end)) = best {
                let path = &self.paths[path_id];
                matches.push(HotwordMatch {
                    start_token: cursor,
                    end_token: end,
                    entry_id: path.entry_id,
                    surface: path.surface.clone(),
                    kind: path.kind,
                });
                cursor = end;
            } else {
                cursor += 1;
            }
        }
        matches
    }

    fn build_failure_links(&mut self) {
        // Increasing depth guarantees that replay only uses already-built
        // fallback states. All replay work happens once at graph construction;
        // decoding keeps an integer state and allocates nothing per token.
        let mut order: Vec<_> = (1..self.nodes.len()).collect();
        order.sort_by_key(|&state| self.nodes[state].tokens.len());
        for &state in &order {
            let tokens = self.nodes[state].tokens.clone();
            let mut cursor = 0;
            let mut completed = None;
            for (index, &token) in tokens.iter().enumerate() {
                cursor = self.nodes[cursor].child(token).unwrap();
                if self.nodes[cursor].terminal {
                    completed =
                        Some((index + 1, self.nodes[cursor].terminal_phrase_score.unwrap()));
                }
            }
            let node = &mut self.nodes[state];
            if node.terminal {
                node.prefix_score = node.terminal_phrase_score.unwrap();
            } else if let Some((_, score)) = completed {
                node.prefix_score = node.prefix_score.max(score);
            }
            let (consumed, committed) = completed.unwrap_or((1, 0.0));
            let mut delta = committed - self.nodes[state].prefix_score;
            let mut fallback = 0;
            for &token in &tokens[consumed..] {
                let (step, next) = self.forward(fallback, token);
                delta += step;
                fallback = next;
            }
            self.nodes[state].fail = fallback;
            self.nodes[state].fallback_score = delta;
            self.nodes[state].final_score = delta + self.finalize(fallback);
        }
        // Include continuations of every suffix that a mismatch can resume,
        // as well as root words, for compact Gather candidate injection.
        for state in 0..self.nodes.len() {
            let mut tokens = Vec::new();
            let mut cursor = state;
            loop {
                tokens.extend(self.nodes[cursor].injectable_children.iter().copied());
                if cursor == 0 {
                    break;
                }
                cursor = self.nodes[cursor].fail;
            }
            tokens.sort_unstable();
            tokens.dedup();
            self.nodes[state].continuation_tokens = tokens;
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum PrefixScoring {
    PerToken(f32),
    PhraseMultiplier(f32),
}

impl PrefixScoring {
    fn validate_phrase_multiplier(phrase_multiplier: Option<f32>) -> Result<()> {
        if phrase_multiplier.is_some_and(|multiplier| !multiplier.is_finite() || multiplier <= 0.0)
        {
            bail!("hotword phrase_multiplier must be finite and greater than zero");
        }
        Ok(())
    }

    fn effective_multiplier(self, phrase_multiplier: Option<f32>) -> f32 {
        match self {
            Self::PerToken(_) => phrase_multiplier.unwrap_or(1.0),
            Self::PhraseMultiplier(default) => phrase_multiplier.unwrap_or(default),
        }
    }

    fn injects_path(self, phrase_multiplier: Option<f32>) -> bool {
        match self {
            Self::PerToken(token_score) => token_score > 0.0,
            Self::PhraseMultiplier(_) => self.effective_multiplier(phrase_multiplier) > 1.0,
        }
    }

    fn terminal_adjustment(self, phrase_multiplier: Option<f32>) -> Option<f32> {
        match self {
            Self::PerToken(_) => phrase_multiplier.map(f32::ln),
            Self::PhraseMultiplier(_) => None,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "hotword token counts are small and scores use the model's f32 domain"
    )]
    fn prefix_score(
        self,
        phrase_multiplier: Option<f32>,
        prefix_length: usize,
        path_length: usize,
    ) -> f32 {
        match self {
            Self::PerToken(token_score) => token_score * prefix_length as f32,
            Self::PhraseMultiplier(_) => {
                self.effective_multiplier(phrase_multiplier).ln() * prefix_length as f32
                    / path_length as f32
            }
        }
    }
}
