//! Stage timing of Parapper's offline Kanaria / k2-v2 path (2026-12-04: "why is Parapper slower than
//! sherpa-onnx?"). Per clip, after the same input preparation as `OfflineTranscriptionService` (320 ms edge silence and
//! fades): the Kaldi fbank alone, `encode()` (fbank + encoder run), and greedy `decode_encoded()` (joiner per frame,
//! decoder on emission).
//!
//! `--ort-env production` leaves the process-wide ONNX Runtime environment to the engine's own `init_onnx_runtime()`,
//! as the app does. `arena-on` / `arena-off` commit an environment first (the first committed environment wins) whose
//! CPU execution provider enables / disables the CPU memory arena for every session; until 2026-12-04 the production
//! environment was `ep::CPU::default()`, i.e. `arena-off`.
//!
//! ```text
//! profile_asr_stages --manifest M --model kanaria|k2v2 --model-dir D --threads 4 --ort-dylib DLL
//!     --ort-env production|arena-on|arena-off --output OUT.jsonl
//! ```
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use parapper_diagnostics::asr_eval::{RunnerManifestV1, decode_canonical_pcm16_wav};
use parapper_models::asr::{
    AsrModel, AsrPrecision,
    backend::reazon_ort::{ReazonDecodingStrategy, ReazonSpeechOrtAsrEngine},
    frontend::KaldiFbankFrontend,
};
use parapper_stt_engine::prepare_offline_model_input_audio;

#[derive(Clone, Copy, Debug)]
enum OrtEnv {
    Production,
    Arena(bool),
}

struct Args {
    manifest: PathBuf,
    model: AsrModel,
    model_dir: PathBuf,
    threads: i32,
    ort_dylib: PathBuf,
    ort_env: OrtEnv,
    output: PathBuf,
}

fn parse() -> Result<Args> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| -> Result<String> {
        let at = argv
            .iter()
            .position(|a| a == name)
            .with_context(|| format!("{name} is required"))?;
        argv.get(at + 1)
            .cloned()
            .with_context(|| format!("{name} needs a value"))
    };
    let model = match value("--model")?.as_str() {
        "kanaria" => AsrModel::KanariaJaLocal,
        "k2v2" => AsrModel::ReazonSpeechK2V2,
        other => bail!("unknown --model {other}"),
    };
    let ort_env = match value("--ort-env")?.as_str() {
        "production" => OrtEnv::Production,
        "arena-on" => OrtEnv::Arena(true),
        "arena-off" => OrtEnv::Arena(false),
        other => bail!("--ort-env must be production, arena-on or arena-off, not {other}"),
    };
    Ok(Args {
        manifest: value("--manifest")?.into(),
        model,
        model_dir: value("--model-dir")?.into(),
        threads: value("--threads")?.parse()?,
        ort_dylib: value("--ort-dylib")?.into(),
        ort_env,
        output: value("--output")?.into(),
    })
}

fn main() -> Result<()> {
    let args = parse()?;
    if args.output.exists() {
        bail!("{} exists", args.output.display());
    }
    let manifest = RunnerManifestV1::parse(&fs::read(&args.manifest)?)
        .with_context(|| format!("failed to preflight {}", args.manifest.display()))?;
    // SAFETY: single-threaded, ORT not touched yet.
    unsafe { std::env::set_var("ORT_DYLIB_PATH", &args.ort_dylib) };
    if let OrtEnv::Arena(arena) = args.ort_env {
        let committed = ort::init()
            .with_name("parapper")
            .with_telemetry(false)
            .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(arena).build()])
            .commit();
        if !committed {
            bail!("an ONNX Runtime environment was already committed");
        }
    }
    let mut engine = ReazonSpeechOrtAsrEngine::new_with_decoding(
        &args.model_dir,
        args.model,
        AsrPrecision::Int8Float32,
        args.threads,
        ReazonDecodingStrategy::Greedy,
    )?;
    let frontend = KaldiFbankFrontend::new();
    let root = args.manifest.parent().unwrap_or_else(|| Path::new("."));
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args.output)?,
    );
    let (mut audio_s, mut fbank_s, mut encode_s, mut decode_s) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for sample in &manifest.samples {
        let wav = decode_canonical_pcm16_wav(&fs::read(root.join(&sample.audio.relative_path))?)
            .with_context(|| format!("invalid WAV for {}", sample.utterance_id))?;
        let input = prepare_offline_model_input_audio(args.model, wav.samples.as_slice());
        let t0 = Instant::now();
        let features = frontend.process(input.as_ref())?;
        let t1 = Instant::now();
        let encoded = engine.encode(input.as_ref())?;
        let t2 = Instant::now();
        let transcript = engine.decode_encoded(&encoded, ReazonDecodingStrategy::Greedy)?;
        let t3 = Instant::now();
        let seconds = f64::from(u32::try_from(wav.samples.len())?) / 16_000.0;
        let (f, e, d) = (
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
        );
        audio_s += seconds;
        fbank_s += f;
        encode_s += e;
        decode_s += d;
        writeln!(
            out,
            "{}",
            serde_json::json!({
                "id": sample.utterance_id, "audio_seconds": seconds, "feature_frames": features.frames,
                "fbank_ms": f * 1e3, "encode_ms": e * 1e3, "decode_ms": d * 1e3,
                "hypothesis": transcript.text,
            })
        )?;
    }
    out.flush()?;
    println!(
        "{}",
        serde_json::json!({
            "model": format!("{:?}", args.model), "ort_env": format!("{:?}", args.ort_env), "threads": args.threads,
            "clips": manifest.samples.len(), "audio_seconds": audio_s,
            "fbank_ms_per_s": fbank_s * 1e3 / audio_s,
            "encoder_only_ms_per_s": (encode_s - fbank_s) * 1e3 / audio_s,
            "decode_ms_per_s": decode_s * 1e3 / audio_s,
            "rtf_encode_plus_decode": (encode_s + decode_s) / audio_s,
        })
    );
    Ok(())
}
