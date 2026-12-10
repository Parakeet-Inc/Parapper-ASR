use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use parapper_diagnostics::asr_eval::FusedTdtHotwordCandidatePolicy;

pub(super) const USAGE: &str = "Usage:
  run_parakeet_ja_hotword_eval \\
    --manifest <manifest.json> \\
    --split-id <split-id> \\
    --fused-model-dir <shared FP32 model directory> \\
    --encoder-threads <positive-integer> \\
    --decoder-threads <positive-integer> \\
    --ort-dylib <onnxruntime-library> \\
    --hotword-config <reazon_proper_noun_hotwords_v1.json> \\
    --corpus <jsut|common_voice> \\
    [--beam-sizes <comma-separated-positive-integers, defaults to 1,2,4,8,16>] \\
    [--multipliers <comma-separated-positive-floats, defaults to 1,100>] \\
    [--path-sets <surface,surface-readings; defaults to both>] \\
    [--candidate-policy <injected-all|direct-pre-topk; defaults to injected-all>] \\
    [--acoustic-top-k <positive-integer; defaults to 8>] \\
    [--ctc-gate-thresholds <comma-separated-non-positive-floats>] \\
    [--ctc-max-gap-frames <positive-integer; defaults to 8>] \\
    [--static-embedding-dir <snapshot-directory>] \\
    [--static-weights <comma-separated-non-negative-floats; defaults to 0>] \\
    [--limit <positive-sample-count; performance diagnostics only>] \\
    --output-dir <directory> \\
    [--target-only]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PathSet {
    Surface,
    SurfaceReadings,
}

impl PathSet {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Surface => "surface",
            Self::SurfaceReadings => "surface-readings",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "surface" => Ok(Self::Surface),
            "surface-readings" => Ok(Self::SurfaceReadings),
            _ => bail!("--path-sets must contain surface or surface-readings"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CandidatePolicy {
    InjectedAll,
    DirectPreTopK { acoustic_top_k: usize },
}

impl CandidatePolicy {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::InjectedAll => "injected-all",
            Self::DirectPreTopK { .. } => "direct-pre-topk",
        }
    }

    pub(super) fn output_suffix(self) -> String {
        match self {
            Self::InjectedAll => String::new(),
            Self::DirectPreTopK { acoustic_top_k } => {
                format!("-direct-pretopk-a{acoustic_top_k}")
            }
        }
    }

    pub(super) const fn decoder_policy(self) -> FusedTdtHotwordCandidatePolicy {
        match self {
            Self::InjectedAll => FusedTdtHotwordCandidatePolicy::InjectedAll,
            Self::DirectPreTopK { acoustic_top_k } => {
                FusedTdtHotwordCandidatePolicy::DirectPreTopK { acoustic_top_k }
            }
        }
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct Args {
    pub(super) manifest: PathBuf,
    pub(super) split_id: String,
    pub(super) fused_model_dir: PathBuf,
    pub(super) encoder_threads: i32,
    pub(super) decoder_threads: i32,
    pub(super) ort_dylib: PathBuf,
    pub(super) hotword_config: PathBuf,
    pub(super) corpus: String,
    pub(super) beam_sizes: Vec<usize>,
    pub(super) multipliers: Vec<f32>,
    pub(super) path_sets: Vec<PathSet>,
    pub(super) candidate_policy: CandidatePolicy,
    pub(super) ctc_gate_thresholds: Option<Vec<f32>>,
    pub(super) ctc_max_gap_frames: usize,
    pub(super) static_embedding_dir: Option<PathBuf>,
    pub(super) static_weights: Vec<f32>,
    pub(super) limit: Option<usize>,
    pub(super) output_dir: PathBuf,
    pub(super) target_only: bool,
}

impl Args {
    #[allow(
        clippy::too_many_lines,
        reason = "the standalone diagnostic keeps its complete CLI contract in one parser"
    )]
    pub(super) fn parse(arguments: impl Iterator<Item = String>) -> Result<Option<Self>> {
        let arguments = arguments.collect::<Vec<_>>();
        if arguments
            .iter()
            .any(|argument| argument == "--help" || argument == "-h")
        {
            return Ok(None);
        }
        let allowed = [
            "--manifest",
            "--split-id",
            "--fused-model-dir",
            "--encoder-threads",
            "--decoder-threads",
            "--ort-dylib",
            "--hotword-config",
            "--corpus",
            "--beam-sizes",
            "--multipliers",
            "--path-sets",
            "--candidate-policy",
            "--acoustic-top-k",
            "--ctc-gate-thresholds",
            "--ctc-max-gap-frames",
            "--static-embedding-dir",
            "--static-weights",
            "--limit",
            "--output-dir",
            "--target-only",
        ];
        for argument in arguments.iter().filter(|value| value.starts_with("--")) {
            if !allowed.contains(&argument.as_str()) {
                bail!("unknown argument {argument}\n{USAGE}");
            }
        }
        let value = |name: &str| -> Result<&str> {
            let index = arguments
                .iter()
                .position(|argument| argument == name)
                .with_context(|| format!("missing required argument {name}\n{USAGE}"))?;
            arguments
                .get(index + 1)
                .filter(|candidate| !candidate.starts_with("--"))
                .map(String::as_str)
                .with_context(|| format!("missing value for {name}\n{USAGE}"))
        };
        let optional = |name: &str| -> Result<Option<&str>> {
            arguments
                .iter()
                .position(|argument| argument == name)
                .map(|index| {
                    arguments
                        .get(index + 1)
                        .filter(|candidate| !candidate.starts_with("--"))
                        .map(String::as_str)
                        .with_context(|| format!("missing value for {name}\n{USAGE}"))
                })
                .transpose()
        };
        let encoder_threads = value("--encoder-threads")?.parse::<i32>()?;
        let decoder_threads = value("--decoder-threads")?.parse::<i32>()?;
        if encoder_threads <= 0 || decoder_threads <= 0 {
            bail!("thread counts must be positive");
        }
        let beam_sizes = optional("--beam-sizes")?
            .unwrap_or("1,2,4,8,16")
            .split(',')
            .map(|value| value.parse::<usize>().context("invalid --beam-sizes value"))
            .collect::<Result<Vec<_>>>()?;
        if beam_sizes.is_empty() || beam_sizes.contains(&0) {
            bail!("--beam-sizes must contain positive integers");
        }
        let multipliers = optional("--multipliers")?
            .unwrap_or("1,100")
            .split(',')
            .map(|value| value.parse::<f32>().context("invalid --multipliers value"))
            .collect::<Result<Vec<_>>>()?;
        if multipliers.is_empty()
            || multipliers
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            bail!("--multipliers must contain positive finite values");
        }
        let path_sets = optional("--path-sets")?
            .unwrap_or("surface,surface-readings")
            .split(',')
            .map(PathSet::parse)
            .collect::<Result<Vec<_>>>()?;
        if path_sets.is_empty() {
            bail!("--path-sets must not be empty");
        }
        let acoustic_top_k = optional("--acoustic-top-k")?
            .unwrap_or("8")
            .parse::<usize>()
            .context("invalid --acoustic-top-k value")?;
        let candidate_policy = match optional("--candidate-policy")?.unwrap_or("injected-all") {
            "injected-all" => CandidatePolicy::InjectedAll,
            "direct-pre-topk" => CandidatePolicy::DirectPreTopK { acoustic_top_k },
            _ => bail!("--candidate-policy must be injected-all or direct-pre-topk"),
        };
        if let CandidatePolicy::DirectPreTopK { acoustic_top_k } = candidate_policy
            && beam_sizes
                .iter()
                .any(|&beam_size| beam_size > acoustic_top_k)
        {
            bail!("--acoustic-top-k must be at least every requested beam size");
        }
        let ctc_gate_thresholds = optional("--ctc-gate-thresholds")?
            .map(|values| {
                values
                    .split(',')
                    .map(|value| {
                        value
                            .parse::<f32>()
                            .context("invalid --ctc-gate-thresholds value")
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        if ctc_gate_thresholds.as_ref().is_some_and(|values| {
            values.is_empty()
                || values
                    .iter()
                    .any(|value| !value.is_finite() || *value > 0.0)
        }) {
            bail!("--ctc-gate-thresholds must contain finite non-positive values");
        }
        if ctc_gate_thresholds.is_some()
            && !matches!(candidate_policy, CandidatePolicy::DirectPreTopK { .. })
        {
            bail!("CTC hotword gating requires --candidate-policy direct-pre-topk");
        }
        let ctc_max_gap_frames = optional("--ctc-max-gap-frames")?
            .unwrap_or("8")
            .parse::<usize>()
            .context("invalid --ctc-max-gap-frames value")?;
        if ctc_max_gap_frames == 0 {
            bail!("--ctc-max-gap-frames must be positive");
        }
        let static_weights = optional("--static-weights")?
            .unwrap_or("0")
            .split(',')
            .map(|value| {
                value
                    .parse::<f32>()
                    .context("invalid --static-weights value")
            })
            .collect::<Result<Vec<_>>>()?;
        if static_weights.is_empty()
            || static_weights
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            bail!("--static-weights must contain finite non-negative values");
        }
        let static_embedding_dir = optional("--static-embedding-dir")?.map(PathBuf::from);
        if static_weights.iter().any(|&weight| weight > 0.0) && static_embedding_dir.is_none() {
            bail!("positive --static-weights require --static-embedding-dir");
        }
        let limit = optional("--limit")?
            .map(|value| value.parse::<usize>().context("invalid --limit value"))
            .transpose()?;
        if limit == Some(0) {
            bail!("--limit must be positive");
        }
        Ok(Some(Self {
            manifest: PathBuf::from(value("--manifest")?),
            split_id: value("--split-id")?.to_owned(),
            fused_model_dir: PathBuf::from(value("--fused-model-dir")?),
            encoder_threads,
            decoder_threads,
            ort_dylib: PathBuf::from(value("--ort-dylib")?),
            hotword_config: PathBuf::from(value("--hotword-config")?),
            corpus: value("--corpus")?.to_owned(),
            beam_sizes,
            multipliers,
            path_sets,
            candidate_policy,
            ctc_gate_thresholds,
            ctc_max_gap_frames,
            static_embedding_dir,
            static_weights,
            limit,
            output_dir: PathBuf::from(value("--output-dir")?),
            target_only: arguments.iter().any(|argument| argument == "--target-only"),
        }))
    }
}
