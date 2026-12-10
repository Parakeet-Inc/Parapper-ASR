use std::fs;
use std::io::Write;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use parapper_models::asr::{
    AsrEngine, AsrModel, AsrTranscript, backend::reazon_ort::ReazonDecodingStrategy,
};
use parapper_stt_engine::{AsrModelRegistry, OfflineTranscriptionService};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{
    CachedParakeetJaTranscriber, CachedReazonTranscriber, EvalRecordV1, EvalRunSummary,
    run_manifest, run_parakeet_ja_accuracy_sweep, run_reazon_accuracy_sweep,
};
use crate::asr_eval::{
    AudioFormatContract, DatasetIdentity, DerivedAudio, FusedTdtDagConfig,
    FusedTdtDurationExpansion, NormalizationIdentity, ParakeetJaDecodingStrategy, ReferenceText,
    RunnerManifestV1, RunnerSampleV1,
};

struct FixedEngine {
    calls: Arc<Mutex<Vec<usize>>>,
}

struct RecordingCachedReazon {
    events: Vec<String>,
}

struct RecordingCachedParakeetJa {
    events: Vec<String>,
}

impl CachedReazonTranscriber for RecordingCachedReazon {
    type Encoded = usize;

    fn encode(&mut self, samples: &[f32]) -> Result<Self::Encoded> {
        self.events.push(format!("encode:{}", samples.len()));
        Ok(samples.len())
    }

    fn decode_encoded(
        &mut self,
        encoded: &Self::Encoded,
        strategy: ReazonDecodingStrategy,
    ) -> Result<AsrTranscript> {
        let label = match strategy {
            ReazonDecodingStrategy::Greedy => "greedy".to_owned(),
            ReazonDecodingStrategy::ModifiedBeam { beam_size } => {
                format!("state-{beam_size}")
            }
            ReazonDecodingStrategy::OneSpliceRerank {
                beam_size,
                retained_candidates,
            } => format!("one-splice-{beam_size}-retain-{retained_candidates}"),
            ReazonDecodingStrategy::ModifiedBeamAblation { .. } => {
                unreachable!("the test uses production strategies")
            }
        };
        self.events.push(format!("decode:{label}:{encoded}"));
        Ok(AsrTranscript::from_text(label))
    }
}

impl CachedParakeetJaTranscriber for RecordingCachedParakeetJa {
    type Encoded = usize;

    fn encode_parakeet_ja(&mut self, samples: &[f32]) -> Result<Self::Encoded> {
        self.events.push(format!("encode:{}", samples.len()));
        Ok(samples.len())
    }

    fn decode_parakeet_ja(
        &mut self,
        encoded: &Self::Encoded,
        strategy: ParakeetJaDecodingStrategy,
    ) -> Result<AsrTranscript> {
        let label = match strategy {
            ParakeetJaDecodingStrategy::CtcGreedy => "ctc".to_owned(),
            ParakeetJaDecodingStrategy::TdtGreedy => "tdt".to_owned(),
            ParakeetJaDecodingStrategy::TdtVariableDag(config) => {
                format!("tdt-dag-{}", config.beam_size)
            }
            ParakeetJaDecodingStrategy::TdtVariableDagStaticEmbedding(config) => {
                format!("tdt-dag-{}-static", config.beam_size)
            }
        };
        self.events.push(format!("decode:{label}:{encoded}"));
        Ok(AsrTranscript::from_text(label))
    }
}

impl AsrEngine for FixedEngine {
    fn recognize(&mut self, samples: &[f32]) -> Result<AsrTranscript> {
        self.calls.lock().unwrap().push(samples.len());
        Ok(AsrTranscript::from_text("仮説"))
    }
}

fn pcm16_wav(samples: &[i16]) -> Vec<u8> {
    let data_len = u32::try_from(samples.len() * 2).unwrap();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&16_000_u32.to_le_bytes());
    bytes.extend_from_slice(&32_000_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

#[test]
fn jsonl_records_keep_success_and_failure_as_a_stable_discriminated_contract() {
    let success = EvalRecordV1::completed("sample-1", "reference", "hypothesis", 16_000, 12.5);
    let failure = EvalRecordV1::failed("sample-2", "audio_preflight", "hash mismatch");

    assert_eq!(
        serde_json::to_value(success).unwrap(),
        json!({
            "schema_version": 1,
            "status": "completed",
            "utterance_id": "sample-1",
            "reference": "reference",
            "hypothesis": "hypothesis",
            "duration_samples": 16000,
            "inference_elapsed_ms": 12.5
        })
    );
    assert_eq!(
        serde_json::to_value(failure).unwrap(),
        json!({
            "schema_version": 1,
            "status": "failed",
            "utterance_id": "sample-2",
            "stage": "audio_preflight",
            "message": "hash mismatch"
        })
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn manifest_audio_preflight_and_offline_service_emit_one_terminal_record_per_sample() {
    let temp = std::env::temp_dir().join(format!(
        "parapper-asr-eval-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(temp.join("wav")).unwrap();
    let valid_bytes = pcm16_wav(&[0, 1, -1]);
    fs::write(temp.join("wav/valid.wav"), &valid_bytes).unwrap();
    fs::write(temp.join("wav/bad-hash.wav"), pcm16_wav(&[2])).unwrap();
    let valid_sha = format!("{:x}", Sha256::digest(&valid_bytes));
    let manifest = RunnerManifestV1 {
        schema_version: 1,
        split_id: "test-split".to_owned(),
        dataset: DatasetIdentity {
            id: "test".to_owned(),
            release: "1".to_owned(),
            source_split: "dev".to_owned(),
            language: "ja".to_owned(),
        },
        normalization: NormalizationIdentity {
            id: "test-normalization".to_owned(),
            version: "1".to_owned(),
        },
        audio_format: AudioFormatContract {
            encoding: "pcm_s16le".to_owned(),
            sample_rate_hz: 16_000,
            channels: 1,
        },
        samples: vec![
            RunnerSampleV1 {
                utterance_id: "valid".to_owned(),
                audio: DerivedAudio {
                    relative_path: "wav/valid.wav".to_owned(),
                    sha256: valid_sha,
                    duration_samples: 3,
                },
                reference: ReferenceText {
                    raw: "参照。".to_owned(),
                    normalized: "参照".to_owned(),
                },
            },
            RunnerSampleV1 {
                utterance_id: "bad-hash".to_owned(),
                audio: DerivedAudio {
                    relative_path: "wav/bad-hash.wav".to_owned(),
                    sha256: "a".repeat(64),
                    duration_samples: 1,
                },
                reference: ReferenceText {
                    raw: "失敗".to_owned(),
                    normalized: "失敗".to_owned(),
                },
            },
        ],
    };
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut models = AsrModelRegistry::default();
    models
        .insert(
            parapper_stt_engine::AsrModelConfig::with_default_params(AsrModel::ReazonSpeechK2V2),
            Box::new(FixedEngine {
                calls: Arc::clone(&calls),
            }),
        )
        .unwrap();
    let mut service = OfflineTranscriptionService::new(models);
    let mut output = Vec::new();

    let summary = run_manifest(
        &temp.join("manifest.json"),
        &manifest,
        AsrModel::ReazonSpeechK2V2,
        &mut service,
        &mut output,
    )
    .unwrap();

    assert_eq!(
        summary,
        EvalRunSummary {
            total: 2,
            completed: 1,
            failed: 1,
        }
    );
    assert_eq!(calls.lock().unwrap().as_slice(), &[10_243]);
    let records = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<EvalRecordV1>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(records.len(), 2);
    assert!(matches!(
        &records[0],
        EvalRecordV1::Completed {
            utterance_id,
            reference,
            hypothesis,
            duration_samples: 3,
            ..
        } if utterance_id == "valid" && reference == "参照" && hypothesis == "仮説"
    ));
    assert!(matches!(
        &records[1],
        EvalRecordV1::Failed {
            utterance_id,
            stage,
            message,
            ..
        } if utterance_id == "bad-hash"
            && stage == "audio_preflight"
            && message.contains("SHA-256 mismatch")
    ));

    fs::remove_dir_all(temp).unwrap();
}

#[test]
fn accuracy_sweep_encodes_each_audio_once_and_decodes_all_widths_from_the_same_tensor() {
    let temp = std::env::temp_dir().join(format!(
        "parapper-reazon-sweep-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(temp.join("wav")).unwrap();
    let wav_bytes = pcm16_wav(&[0, 1, -1]);
    fs::write(temp.join("wav/valid.wav"), &wav_bytes).unwrap();
    let manifest = RunnerManifestV1 {
        schema_version: 1,
        split_id: "test-split".to_owned(),
        dataset: DatasetIdentity {
            id: "test".to_owned(),
            release: "1".to_owned(),
            source_split: "dev".to_owned(),
            language: "ja".to_owned(),
        },
        normalization: NormalizationIdentity {
            id: "identity".to_owned(),
            version: "1".to_owned(),
        },
        audio_format: AudioFormatContract {
            encoding: "pcm_s16le".to_owned(),
            sample_rate_hz: 16_000,
            channels: 1,
        },
        samples: vec![RunnerSampleV1 {
            utterance_id: "valid".to_owned(),
            audio: DerivedAudio {
                relative_path: "wav/valid.wav".to_owned(),
                sha256: format!("{:x}", Sha256::digest(&wav_bytes)),
                duration_samples: 3,
            },
            reference: ReferenceText {
                raw: "参照".to_owned(),
                normalized: "参照".to_owned(),
            },
        }],
    };
    let strategies = [
        ReazonDecodingStrategy::Greedy,
        ReazonDecodingStrategy::ModifiedBeam { beam_size: 2 },
        ReazonDecodingStrategy::ModifiedBeam { beam_size: 4 },
        ReazonDecodingStrategy::ModifiedBeam { beam_size: 8 },
    ];
    let mut transcriber = RecordingCachedReazon { events: Vec::new() };
    let mut greedy = Vec::new();
    let mut beam2 = Vec::new();
    let mut beam4 = Vec::new();
    let mut beam8 = Vec::new();
    let mut outputs: [&mut dyn Write; 4] = [&mut greedy, &mut beam2, &mut beam4, &mut beam8];

    let summaries = run_reazon_accuracy_sweep(
        &temp.join("manifest.json"),
        &manifest,
        &mut transcriber,
        &strategies,
        &mut outputs,
    )
    .unwrap();

    assert_eq!(
        transcriber.events,
        vec![
            "encode:10243",
            "decode:greedy:10243",
            "decode:state-2:10243",
            "decode:state-4:10243",
            "decode:state-8:10243",
        ]
    );
    assert_eq!(
        summaries,
        vec![
            EvalRunSummary {
                total: 1,
                completed: 1,
                failed: 0,
            };
            4
        ]
    );
    for (bytes, hypothesis) in [
        (greedy, "greedy"),
        (beam2, "state-2"),
        (beam4, "state-4"),
        (beam8, "state-8"),
    ] {
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            format!(
                "{{\"status\":\"completed\",\"schema_version\":1,\"utterance_id\":\"valid\",\"reference\":\"参照\",\"hypothesis\":\"{hypothesis}\",\"duration_samples\":3,\"inference_elapsed_ms\":0.0}}\n"
            )
        );
    }

    fs::remove_dir_all(temp).unwrap();
}

#[test]
fn parakeet_hybrid_sweep_encodes_once_then_decodes_every_requested_branch() {
    let temp = std::env::temp_dir().join(format!(
        "parapper-parakeet-hybrid-sweep-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&temp);
    fs::create_dir_all(temp.join("wav")).unwrap();
    let wav_bytes = pcm16_wav(&[0, 1, -1]);
    fs::write(temp.join("wav/valid.wav"), &wav_bytes).unwrap();
    let manifest = RunnerManifestV1 {
        schema_version: 1,
        split_id: "test-split".to_owned(),
        dataset: DatasetIdentity {
            id: "test".to_owned(),
            release: "1".to_owned(),
            source_split: "train".to_owned(),
            language: "ja".to_owned(),
        },
        normalization: NormalizationIdentity {
            id: "identity".to_owned(),
            version: "1".to_owned(),
        },
        audio_format: AudioFormatContract {
            encoding: "pcm_s16le".to_owned(),
            sample_rate_hz: 16_000,
            channels: 1,
        },
        samples: vec![RunnerSampleV1 {
            utterance_id: "valid".to_owned(),
            audio: DerivedAudio {
                relative_path: "wav/valid.wav".to_owned(),
                sha256: format!("{:x}", Sha256::digest(&wav_bytes)),
                duration_samples: 3,
            },
            reference: ReferenceText {
                raw: "参照".to_owned(),
                normalized: "参照".to_owned(),
            },
        }],
    };
    let strategies = [
        ParakeetJaDecodingStrategy::CtcGreedy,
        ParakeetJaDecodingStrategy::TdtGreedy,
        ParakeetJaDecodingStrategy::TdtVariableDag(FusedTdtDagConfig {
            beam_size: 2,
            max_symbols_per_step: 10,
            duration_expansion: FusedTdtDurationExpansion::All,
        }),
    ];
    let mut transcriber = RecordingCachedParakeetJa { events: Vec::new() };
    let mut ctc = Vec::new();
    let mut tdt = Vec::new();
    let mut dag2 = Vec::new();
    let mut outputs: [&mut dyn Write; 3] = [&mut ctc, &mut tdt, &mut dag2];

    let summaries = run_parakeet_ja_accuracy_sweep(
        &temp.join("manifest.json"),
        &manifest,
        &mut transcriber,
        &strategies,
        &mut outputs,
    )
    .unwrap();

    assert_eq!(
        transcriber.events,
        vec![
            "encode:3",
            "decode:ctc:3",
            "decode:tdt:3",
            "decode:tdt-dag-2:3"
        ]
    );
    assert_eq!(
        summaries,
        vec![
            EvalRunSummary {
                total: 1,
                completed: 1,
                failed: 0,
            };
            3
        ]
    );
    for (bytes, hypothesis) in [(ctc, "ctc"), (tdt, "tdt"), (dag2, "tdt-dag-2")] {
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            format!(
                "{{\"status\":\"completed\",\"schema_version\":1,\"utterance_id\":\"valid\",\"reference\":\"参照\",\"hypothesis\":\"{hypothesis}\",\"duration_samples\":3,\"inference_elapsed_ms\":0.0}}\n"
            )
        );
    }

    fs::remove_dir_all(temp).unwrap();
}
