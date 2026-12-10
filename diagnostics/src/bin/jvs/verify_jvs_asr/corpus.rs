use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow};

use super::args::Args;

#[derive(Debug)]
pub(super) struct JvsSample {
    pub(super) speaker: String,
    pub(super) id: String,
    pub(super) parts: Vec<JvsSamplePart>,
    pub(super) expected: String,
}

#[derive(Debug)]
pub(super) struct JvsSamplePart {
    pub(super) id: String,
    pub(super) wav_path: PathBuf,
    pub(super) expected: String,
}

pub(super) fn collect_jvs_nonparallel_samples(args: &Args) -> Result<Vec<JvsSample>> {
    if !args.jvs_root.is_dir() {
        eprintln!(
            "warning: JVS root does not exist or is not a directory: {}",
            args.jvs_root.display()
        );
        return Ok(Vec::new());
    }

    let mut speaker_dirs = fs::read_dir(&args.jvs_root)
        .with_context(|| format!("Failed to read {}", args.jvs_root.display()))?
        .collect::<std::io::Result<Vec<_>>>()?;
    speaker_dirs.sort_by_key(std::fs::DirEntry::file_name);

    let mut samples = Vec::new();
    for speaker in speaker_dirs
        .into_iter()
        .filter(|entry| entry.path().is_dir())
    {
        if samples.len() >= args.max_total {
            break;
        }
        let speaker_name = speaker.file_name().to_string_lossy().into_owned();
        if !speaker_name.starts_with("jvs") {
            continue;
        }
        if samples
            .iter()
            .map(|sample: &JvsSample| sample.speaker.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            >= args.max_speakers
        {
            break;
        }

        let nonpara_dir = speaker.path().join("nonpara30");
        let transcripts = nonpara_dir.join("transcripts_utf8.txt");
        let wav_dir = nonpara_dir.join("wav24kHz16bit");
        if !transcripts.is_file() || !wav_dir.is_dir() {
            continue;
        }

        let texts = read_transcripts(&transcripts)?;
        let ids = selected_transcript_ids(args, &texts);
        for id in ids {
            if samples.len() >= args.max_total {
                break;
            }
            let wav_path = wav_dir.join(format!("{id}.wav"));
            if !wav_path.is_file() {
                continue;
            }
            let expected = texts
                .get(&id)
                .expect("id was collected from transcript map")
                .clone();
            samples.push(JvsSample {
                speaker: speaker_name.clone(),
                id: id.clone(),
                parts: vec![JvsSamplePart {
                    id,
                    wav_path,
                    expected: expected.clone(),
                }],
                expected,
            });
        }
    }

    Ok(samples)
}

fn selected_transcript_ids(args: &Args, texts: &HashMap<String, String>) -> Vec<String> {
    if let Some(ids) = &args.ids {
        return ids
            .iter()
            .filter(|id| texts.contains_key(*id))
            .cloned()
            .collect();
    }

    let mut ids = texts.keys().cloned().collect::<Vec<_>>();
    ids.sort();
    ids.truncate(args.max_utterances_per_speaker);
    ids
}

pub(super) fn group_samples(samples: Vec<JvsSample>, args: &Args) -> Vec<JvsSample> {
    if args.concat_size == 1 {
        return samples;
    }

    let mut grouped = Vec::new();
    let mut current_speaker = String::new();
    let mut current = Vec::new();
    for sample in samples {
        if current_speaker != sample.speaker {
            grouped.extend(drain_grouped_samples(&mut current, args.concat_size));
            current_speaker.clone_from(&sample.speaker);
        }
        current.push(sample);
    }
    grouped.extend(drain_grouped_samples(&mut current, args.concat_size));
    grouped
}

fn drain_grouped_samples(samples: &mut Vec<JvsSample>, concat_size: usize) -> Vec<JvsSample> {
    let mut grouped = Vec::new();
    let drained = std::mem::take(samples);
    for chunk in drained.chunks(concat_size) {
        if chunk.is_empty() {
            continue;
        }
        let speaker = chunk[0].speaker.clone();
        let id = chunk
            .iter()
            .map(|sample| sample.id.as_str())
            .collect::<Vec<_>>()
            .join("+");
        let wav_paths = chunk
            .iter()
            .flat_map(|sample| sample.parts.iter())
            .map(|part| JvsSamplePart {
                id: part.id.clone(),
                wav_path: part.wav_path.clone(),
                expected: part.expected.clone(),
            })
            .collect();
        let expected = chunk
            .iter()
            .map(|sample| sample.expected.as_str())
            .collect::<String>();
        grouped.push(JvsSample {
            speaker,
            id,
            parts: wav_paths,
            expected,
        });
    }
    grouped
}

fn read_transcripts(path: &Path) -> Result<HashMap<String, String>> {
    let content =
        fs::read_to_string(path).with_context(|| format!("Failed to read {}", path.display()))?;
    let mut transcripts = HashMap::new();
    for line in content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let (id, text) = line
            .split_once(':')
            .ok_or_else(|| anyhow!("Invalid transcript line in {}: {line}", path.display()))?;
        transcripts.insert(id.to_string(), text.to_string());
    }
    Ok(transcripts)
}
