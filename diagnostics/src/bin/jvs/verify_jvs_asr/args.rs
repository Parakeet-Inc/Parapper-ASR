use std::{env, path::PathBuf};

use anyhow::{Result, anyhow, bail};

const DEFAULT_ASR_EDGE_SILENCE_MS: u32 = 320;
const REAZONSPEECH_MODEL_DIR_NAME: &str = "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01";
const APP_IDENTIFIER: &str = "com.parakeet-inc.parapper";
const MODELS_ROOT_ENV: &str = "PARAPPER_MODELS_ROOT";
const ASR_MODEL_DIR_ENV: &str = "PARAPPER_ASR_MODEL_DIR";
const VAD_MODEL_ENV: &str = "PARAPPER_VAD_MODEL";
const JVS_ROOT_ENV: &str = "JVS_ROOT";

#[derive(Debug)]
pub(super) struct Args {
    pub(super) jvs_root: PathBuf,
    pub(super) model_dir: PathBuf,
    pub(super) vad_model: PathBuf,
    pub(super) vad_threshold: f32,
    pub(super) max_speakers: usize,
    pub(super) max_utterances_per_speaker: usize,
    pub(super) max_total: usize,
    pub(super) max_cer: f64,
    pub(super) min_exact_rate: f64,
    pub(super) num_threads: i32,
    pub(super) print_failures: usize,
    pub(super) concat_size: usize,
    pub(super) concat_silence_ms: u32,
    pub(super) trailing_silence_ms: u32,
    pub(super) asr_edge_silence_ms: u32,
    pub(super) compare_interim_rerecognition: bool,
    pub(super) interim_result_silence_ms: u32,
    pub(super) turn_check_silence_ms: u32,
    pub(super) trim_by_vad: bool,
    pub(super) verbose: bool,
    pub(super) ids: Option<Vec<String>>,
    pub(super) plot_json: Option<PathBuf>,
}

impl Args {
    pub(super) fn parse() -> Result<Self> {
        let mut jvs_root = env_path(JVS_ROOT_ENV);
        let mut args = Self {
            jvs_root: PathBuf::new(),
            model_dir: env_path(ASR_MODEL_DIR_ENV).unwrap_or_default(),
            vad_model: env_path(VAD_MODEL_ENV).unwrap_or_default(),
            vad_threshold: 0.5,
            max_speakers: 1,
            max_utterances_per_speaker: 30,
            max_total: usize::MAX,
            max_cer: 0.15,
            min_exact_rate: 0.0,
            num_threads: 4,
            print_failures: 10,
            concat_size: 1,
            concat_silence_ms: 0,
            trailing_silence_ms: 0,
            asr_edge_silence_ms: 0,
            compare_interim_rerecognition: false,
            interim_result_silence_ms: 64,
            turn_check_silence_ms: 192,
            trim_by_vad: false,
            verbose: false,
            ids: None,
            plot_json: None,
        };

        let mut raw = env::args().skip(1);
        while let Some(flag) = raw.next() {
            match flag.as_str() {
                "--jvs-root" => jvs_root = Some(next_path(&mut raw, &flag)?),
                "--model-dir" => args.model_dir = next_path(&mut raw, &flag)?,
                "--vad-model" => args.vad_model = next_path(&mut raw, &flag)?,
                "--vad-threshold" => args.vad_threshold = next_parse(&mut raw, &flag)?,
                "--max-speakers" => args.max_speakers = next_parse(&mut raw, &flag)?,
                "--max-utterances-per-speaker" => {
                    args.max_utterances_per_speaker = next_parse(&mut raw, &flag)?;
                }
                "--max-total" => args.max_total = next_parse(&mut raw, &flag)?,
                "--max-cer" => args.max_cer = next_parse(&mut raw, &flag)?,
                "--min-exact-rate" => args.min_exact_rate = next_parse(&mut raw, &flag)?,
                "--num-threads" => args.num_threads = next_parse(&mut raw, &flag)?,
                "--print-failures" => args.print_failures = next_parse(&mut raw, &flag)?,
                "--concat-size" => args.concat_size = next_parse(&mut raw, &flag)?,
                "--concat-silence-ms" => args.concat_silence_ms = next_parse(&mut raw, &flag)?,
                "--trailing-silence-ms" => {
                    args.trailing_silence_ms = next_parse(&mut raw, &flag)?;
                }
                "--asr-edge-silence-ms" => {
                    args.asr_edge_silence_ms = next_parse(&mut raw, &flag)?;
                }
                "--production-asr-padding" => {
                    args.asr_edge_silence_ms = DEFAULT_ASR_EDGE_SILENCE_MS;
                }
                "--compare-interim-rerecognition" => {
                    args.compare_interim_rerecognition = true;
                }
                "--interim-result-silence-ms" => {
                    args.interim_result_silence_ms = next_parse(&mut raw, &flag)?;
                }
                "--turn-check-silence-ms" => {
                    args.turn_check_silence_ms = next_parse(&mut raw, &flag)?;
                }
                "--trim-by-vad" => args.trim_by_vad = true,
                "--verbose" => args.verbose = true,
                "--plot-json" => args.plot_json = Some(next_path(&mut raw, &flag)?),
                "--ids" => {
                    let value = raw
                        .next()
                        .ok_or_else(|| anyhow!("Missing value for {flag}"))?;
                    args.ids = Some(
                        value
                            .split(',')
                            .map(str::trim)
                            .filter(|id| !id.is_empty())
                            .map(str::to_string)
                            .collect(),
                    );
                }
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other => bail!("Unknown argument: {other}"),
            }
        }
        if args.concat_size == 0 {
            bail!("--concat-size must be 1 or greater");
        }
        if args.ids.as_ref().is_some_and(Vec::is_empty) {
            bail!("--ids must include at least one transcript id");
        }
        if !(0.0..=1.0).contains(&args.vad_threshold) {
            bail!("--vad-threshold must be between 0.0 and 1.0");
        }
        if args.compare_interim_rerecognition
            && args.interim_result_silence_ms >= args.turn_check_silence_ms
        {
            bail!("--interim-result-silence-ms must be less than --turn-check-silence-ms");
        }
        args.jvs_root = jvs_root
            .filter(|path| !path.as_os_str().is_empty())
            .ok_or_else(|| {
                anyhow!("JVS root is required. Pass --jvs-root PATH or set JVS_ROOT.")
            })?;
        if args.model_dir.as_os_str().is_empty() || args.vad_model.as_os_str().is_empty() {
            let default_models_root = default_models_root()?;
            if args.model_dir.as_os_str().is_empty() {
                args.model_dir = default_models_root.join(REAZONSPEECH_MODEL_DIR_NAME);
            }
            if args.vad_model.as_os_str().is_empty() {
                args.vad_model = default_models_root
                    .join("silero_vad_v6")
                    .join("silero_vad.onnx");
            }
        }

        Ok(args)
    }
}

fn next_path(raw: &mut impl Iterator<Item = String>, flag: &str) -> Result<PathBuf> {
    raw.next()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("Missing value for {flag}"))
}

fn next_parse<T: std::str::FromStr>(raw: &mut impl Iterator<Item = String>, flag: &str) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    raw.next()
        .ok_or_else(|| anyhow!("Missing value for {flag}"))?
        .parse()
        .map_err(|err| anyhow!("Invalid value for {flag}: {err}"))
}

fn print_help() {
    println!(
        "verify_jvs_asr --jvs-root PATH [--model-dir PATH] [--vad-model PATH] [--vad-threshold FLOAT] [--max-speakers N] [--max-utterances-per-speaker N] [--concat-size N] [--ids ID1,ID2] [--concat-silence-ms MS] [--trailing-silence-ms MS] [--trim-by-vad] [--production-asr-padding] [--asr-edge-silence-ms MS] [--compare-interim-rerecognition] [--interim-result-silence-ms MS] [--turn-check-silence-ms MS] [--max-total N] [--max-cer FLOAT] [--plot-json PATH] [--verbose]\n\nEnvironment defaults: JVS_ROOT, PARAPPER_MODELS_ROOT, PARAPPER_ASR_MODEL_DIR, PARAPPER_VAD_MODEL."
    );
}

fn default_models_root() -> Result<PathBuf> {
    if let Some(path) = env_path(MODELS_ROOT_ENV) {
        return Ok(path);
    }
    Ok(default_app_data_dir()?.join("models"))
}

fn env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
}

#[cfg(target_os = "windows")]
fn default_app_data_dir() -> Result<PathBuf> {
    env_path("APPDATA")
        .map(|path| path.join(APP_IDENTIFIER))
        .ok_or_else(|| anyhow!("APPDATA is not set; set {MODELS_ROOT_ENV} explicitly"))
}

#[cfg(target_os = "macos")]
fn default_app_data_dir() -> Result<PathBuf> {
    env_path("HOME")
        .map(|path| {
            path.join("Library")
                .join("Application Support")
                .join(APP_IDENTIFIER)
        })
        .ok_or_else(|| anyhow!("HOME is not set; set {MODELS_ROOT_ENV} explicitly"))
}

#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
fn default_app_data_dir() -> Result<PathBuf> {
    if let Some(path) = env_path("XDG_DATA_HOME") {
        return Ok(path.join(APP_IDENTIFIER));
    }
    env_path("HOME")
        .map(|path| path.join(".local").join("share").join(APP_IDENTIFIER))
        .ok_or_else(|| {
            anyhow!("XDG_DATA_HOME and HOME are not set; set {MODELS_ROOT_ENV} explicitly")
        })
}
