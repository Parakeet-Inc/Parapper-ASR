use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use super::fixtures::vad;
use crate::{config::ParapperConfig, recognition::RecognitionDriverHandle};

pub(super) fn test_env_path(key: &str) -> PathBuf {
    std::env::var_os(key).map_or_else(
        || {
            control_test_dotenv().get(key).map_or_else(
                || {
                    panic!(
                        "{key} must be set in the process environment or a local .env file for this diagnostic test"
                    )
                },
                PathBuf::from,
            )
        },
        PathBuf::from,
    )
}

pub(super) fn diagnostic_models_root() -> PathBuf {
    std::env::var_os("PARAPPER_MODELS_ROOT")
        .map_or_else(|| test_app_data_dir().join("models"), PathBuf::from)
}

fn test_app_data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .map(|path| path.join("com.parakeet-inc.parapper"))
            .expect("APPDATA must be set or PARAPPER_MODELS_ROOT must be provided")
    }
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|path| {
                path.join("Library")
                    .join("Application Support")
                    .join("com.parakeet-inc.parapper")
            })
            .expect("HOME must be set or PARAPPER_MODELS_ROOT must be provided")
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        if let Some(path) = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from) {
            return path.join("com.parakeet-inc.parapper");
        }
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .map(|path| {
                path.join(".local")
                    .join("share")
                    .join("com.parakeet-inc.parapper")
            })
            .expect("XDG_DATA_HOME, HOME, or PARAPPER_MODELS_ROOT must be provided")
    }
}

fn control_test_dotenv() -> &'static HashMap<String, String> {
    static ENV: OnceLock<HashMap<String, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        control_test_dotenv_paths()
            .into_iter()
            .find_map(|path| path.is_file().then(|| parse_dotenv_file(&path)))
            .unwrap_or_default()
    })
}

fn control_test_dotenv_paths() -> [PathBuf; 2] {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    [
        manifest_dir
            .parent()
            .expect("src-tauri should have a workspace parent")
            .join(".env"),
        manifest_dir.join(".env"),
    ]
}

fn parse_dotenv_file(path: &Path) -> HashMap<String, String> {
    let contents = fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    parse_dotenv_contents(&contents)
}

fn parse_dotenv_contents(contents: &str) -> HashMap<String, String> {
    contents
        .lines()
        .filter_map(parse_dotenv_line)
        .collect::<HashMap<_, _>>()
}

fn parse_dotenv_line(line: &str) -> Option<(String, String)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let line = line.strip_prefix("export ").unwrap_or(line);
    let (key, value) = line.split_once('=')?;
    let key = key.trim();
    if key.is_empty() {
        return None;
    }
    Some((key.to_string(), unquote_dotenv_value(value.trim())))
}

fn unquote_dotenv_value(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .or_else(|| {
            value
                .strip_prefix('\'')
                .and_then(|value| value.strip_suffix('\''))
        })
        .unwrap_or(value)
        .to_string()
}

#[test]
fn control_test_dotenv_parser_keeps_fleurs_windows_path() {
    let env = parse_dotenv_contents(
        r#"
        # local datasets
        FLEURS_R_ROOT=.\datasets\fleurs-r
        QUOTED=".\datasets with spaces\fleurs-r"
        export JVS_ROOT=.\datasets\jvs\jvs_ver1
        "#,
    );

    assert_eq!(
        env.get("FLEURS_R_ROOT").map(String::as_str),
        Some(r".\datasets\fleurs-r")
    );
    assert_eq!(
        env.get("QUOTED").map(String::as_str),
        Some(r".\datasets with spaces\fleurs-r")
    );
    assert_eq!(
        env.get("JVS_ROOT").map(String::as_str),
        Some(r".\datasets\jvs\jvs_ver1")
    );
}

pub(super) struct FleursPart {
    pub(super) locale: String,
    pub(super) wav_path: PathBuf,
    pub(super) samples: Vec<f32>,
    pub(super) sample_rate: u32,
}

pub(super) fn read_short_fleurs_dev_parts(locale: &str, count: usize) -> Vec<FleursPart> {
    let fleurs_root = test_env_path("FLEURS_R_ROOT");
    let split_dir = fleurs_root.join(locale).join("dev").join("dev");
    assert!(
        split_dir.is_dir(),
        "FLEURS-R dev wav directory does not exist: {}",
        split_dir.display()
    );
    let mut wav_paths = fs::read_dir(&split_dir)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", split_dir.display()))
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
        })
        .collect::<Vec<_>>();
    wav_paths.sort_by_key(|path| {
        fs::metadata(path)
            .unwrap_or_else(|err| panic!("failed to stat {}: {err}", path.display()))
            .len()
    });

    wav_paths
        .into_iter()
        .take(count)
        .map(|wav_path| read_fleurs_part(locale, wav_path))
        .collect()
}

fn read_fleurs_part(locale: &str, wav_path: PathBuf) -> FleursPart {
    let (samples, sample_rate) = read_pcm16_wav_mono_f32(&wav_path);
    let samples = resample_linear_for_test(&samples, sample_rate, crate::audio::ASR_SAMPLE_RATE);
    FleursPart {
        locale: locale.to_string(),
        wav_path,
        samples,
        sample_rate: crate::audio::ASR_SAMPLE_RATE,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test WAV resampling converts bounded sample positions between integer indices and fractional interpolation weights"
)]
fn resample_linear_for_test(samples: &[f32], source_rate: u32, target_rate: u32) -> Vec<f32> {
    if source_rate == target_rate {
        return samples.to_vec();
    }
    let target_len = (samples.len() as u128 * u128::from(target_rate))
        .div_ceil(u128::from(source_rate)) as usize;
    (0..target_len)
        .map(|index| {
            let position = index as f64 * f64::from(source_rate) / f64::from(target_rate);
            let left = position.floor() as usize;
            let right = (left + 1).min(samples.len().saturating_sub(1));
            let fraction = (position - left as f64) as f32;
            samples.get(left).copied().unwrap_or(0.0) * (1.0 - fraction)
                + samples.get(right).copied().unwrap_or(0.0) * fraction
        })
        .collect()
}

pub(super) fn read_pcm16_wav_mono_f32(path: &Path) -> (Vec<f32>, u32) {
    let bytes =
        fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    assert!(bytes.len() >= 12, "wav is too short: {}", path.display());
    assert_eq!(
        &bytes[0..4],
        b"RIFF",
        "wav must be RIFF: {}",
        path.display()
    );
    assert_eq!(
        &bytes[8..12],
        b"WAVE",
        "wav must be WAVE: {}",
        path.display()
    );

    let mut cursor = 12;
    let mut channels = None;
    let mut sample_rate = None;
    let mut bits_per_sample = None;
    let mut data = None;
    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = usize::try_from(u32::from_le_bytes(
            bytes[cursor + 4..cursor + 8]
                .try_into()
                .expect("chunk size should have 4 bytes"),
        ))
        .expect("wav chunk size should fit usize");
        cursor += 8;
        let chunk_end = cursor.saturating_add(chunk_size).min(bytes.len());
        match chunk_id {
            b"fmt " => {
                assert!(
                    chunk_size >= 16,
                    "fmt chunk is too small in {}",
                    path.display()
                );
                let audio_format = u16::from_le_bytes(
                    bytes[cursor..cursor + 2]
                        .try_into()
                        .expect("audio format should have 2 bytes"),
                );
                assert_eq!(audio_format, 1, "wav must be PCM: {}", path.display());
                channels = Some(u16::from_le_bytes(
                    bytes[cursor + 2..cursor + 4]
                        .try_into()
                        .expect("channels should have 2 bytes"),
                ));
                sample_rate = Some(u32::from_le_bytes(
                    bytes[cursor + 4..cursor + 8]
                        .try_into()
                        .expect("sample rate should have 4 bytes"),
                ));
                bits_per_sample = Some(u16::from_le_bytes(
                    bytes[cursor + 14..cursor + 16]
                        .try_into()
                        .expect("bits per sample should have 2 bytes"),
                ));
            }
            b"data" => {
                data = Some(cursor..chunk_end);
            }
            _ => {}
        }
        cursor = chunk_end + (chunk_size % 2);
    }

    let channels = channels.expect("wav fmt chunk should define channels");
    let channel_count = usize::from(channels);
    let sample_rate = sample_rate.expect("wav fmt chunk should define sample rate");
    assert_eq!(
        bits_per_sample,
        Some(16),
        "wav must be 16-bit PCM: {}",
        path.display()
    );
    let data = data.unwrap_or_else(|| panic!("wav data chunk not found: {}", path.display()));
    let frame_bytes = channel_count * 2;
    let mut samples = Vec::with_capacity((data.end - data.start) / frame_bytes);
    for frame in bytes[data].chunks_exact(frame_bytes) {
        let mut sum = 0.0_f32;
        for channel in 0..channel_count {
            let offset = channel * 2;
            let sample = i16::from_le_bytes(
                frame[offset..offset + 2]
                    .try_into()
                    .expect("PCM16 sample should have 2 bytes"),
            );
            sum += f32::from(sample) / 32768.0;
        }
        samples.push(sum / f32::from(channels));
    }
    (samples, sample_rate)
}

fn push_speech_chunks(
    runtime: &mut dyn RecognitionDriverHandle,
    config: &ParapperConfig,
    samples: &[f32],
    sample_rate: u32,
) {
    let chunk_len = frames_for_millis(sample_rate, config.segmentation.vad_interval_ms);
    for chunk in samples.chunks(chunk_len) {
        runtime.push_vad_frame(chunk, vad(true));
        runtime.step();
    }
}

pub(super) fn push_fleurs_speech_chunks(
    runtime: &mut dyn RecognitionDriverHandle,
    config: &ParapperConfig,
    part: &FleursPart,
) {
    push_speech_chunks(runtime, config, &part.samples, part.sample_rate);
}

pub(super) fn push_silence_chunks(
    runtime: &mut dyn RecognitionDriverHandle,
    config: &ParapperConfig,
    sample_rate: u32,
    chunks: usize,
) {
    let chunk_len = frames_for_millis(sample_rate, config.segmentation.vad_interval_ms);
    let silence = vec![0.0; chunk_len];
    for _ in 0..chunks {
        runtime.push_vad_frame(&silence, vad(false));
        runtime.step();
    }
}

pub(super) fn frames_for_millis(sample_rate: u32, millis: u32) -> usize {
    usize::try_from((u64::from(sample_rate) * u64::from(millis)).div_ceil(1000))
        .expect("test sample count should fit usize")
}
