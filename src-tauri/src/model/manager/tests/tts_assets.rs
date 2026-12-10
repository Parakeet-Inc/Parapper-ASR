use super::fixtures::*;

#[test]
fn local_tts_models_follow_speech_mappings() {
    let config = parapper_config! {
        speech_mappings: vec![
            SpeechMapping {
                id: "tts-kristin".to_string(),
                source_kind: SpeechSourceKind::Recognition,
                input_source: crate::config::MappingInput::All,
                source_lang: None,
                target_lang: None,
                backend: SpeechBackend::LocalTts,
                talker: String::new(),
                local_tts_voice: Some(LocalTtsVoice::Supertonic2Onnx),
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_id: None,
                output_device_host: None,
                output_device_name: None,
                muted: false,
                volume: 1.0,
            },
            SpeechMapping {
                id: "tts-kristin-2".to_string(),
                source_kind: SpeechSourceKind::Translation,
                input_source: crate::config::MappingInput::All,
                source_lang: None,
                target_lang: Some("en_US".to_string()),
                backend: SpeechBackend::LocalTts,
                talker: String::new(),
                local_tts_voice: Some(LocalTtsVoice::Supertonic2Onnx),
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_id: None,
                output_device_host: None,
                output_device_name: None,
                muted: false,
                volume: 1.0,
            },
            SpeechMapping {
                id: "tts-supertonic".to_string(),
                source_kind: SpeechSourceKind::Translation,
                input_source: crate::config::MappingInput::All,
                source_lang: None,
                target_lang: Some("en_US".to_string()),
                backend: SpeechBackend::LocalTts,
                talker: String::new(),
                local_tts_voice: Some(LocalTtsVoice::Supertonic3Onnx),
                local_tts_language: Some("en".to_string()),
                local_tts_speaker_id: Some(0),
                output_device_id: None,
                output_device_host: None,
                output_device_name: None,
                muted: false,
                volume: 1.0,
            },
            SpeechMapping {
                id: "tts-neo".to_string(),
                source_kind: SpeechSourceKind::Recognition,
                input_source: crate::config::MappingInput::All,
                source_lang: None,
                target_lang: None,
                backend: SpeechBackend::Ync,
                talker: "Voice/Engine".to_string(),
                local_tts_voice: None,
                local_tts_language: None,
                local_tts_speaker_id: None,
                output_device_id: None,
                output_device_host: None,
                output_device_name: None,
                muted: false,
                volume: 1.0,
            },
        ],
        ..ParapperConfig::default()
    };

    assert_eq!(
        local_tts_voices_for_config(&config),
        vec![
            LocalTtsVoice::Supertonic2Onnx,
            LocalTtsVoice::Supertonic3Onnx
        ]
    );
    assert_eq!(
        model_status_from_root(std::path::Path::new("models"), &config)
            .tts
            .len(),
        2
    );
}

fn quantized_supertonic3_config() -> ParapperConfig {
    parapper_config! {
        speech_mappings: vec![SpeechMapping {
            id: "speech-supertonic3-q4".to_string(),
            source_kind: SpeechSourceKind::Recognition,
            input_source: crate::config::MappingInput::All,
            source_lang: None,
            target_lang: None,
            backend: SpeechBackend::LocalTts,
            talker: String::new(),
            local_tts_voice: Some(LocalTtsVoice::Supertonic3OnnxQuantized),
            local_tts_language: Some("ja".to_string()),
            local_tts_speaker_id: Some(0),
            output_device_id: None,
            output_device_host: None,
            output_device_name: None,
            muted: false,
            volume: 1.0,
        }],
        ..ParapperConfig::default()
    }
}

#[test]
fn quantized_supertonic3_download_targets_use_the_published_commit_and_integrity() {
    let root = unique_test_models_root("supertonic3-q4-targets");
    let config = quantized_supertonic3_config();
    let mut targets = Vec::new();

    push_local_tts_download_targets(&mut targets, &root, &config)
        .expect("published Supertonic 3 Q4 targets should be created");

    assert_eq!(
        targets.len(),
        local_tts_model_required_file_names(LocalTtsVoice::Supertonic3OnnxQuantized).len()
    );
    assert!(targets.iter().all(|target| {
            target.url.starts_with(
                "https://huggingface.co/nadare/supertonic-3-onnx-q4/resolve/0831a17d4f7de14ade46364ec447d50e24ff1f82/",
            ) && target.kind == DownloadTargetKind::File
                && target.integrity.is_some()
        }));
    assert_eq!(
        targets
            .iter()
            .find(|target| target.file_name == "onnx/vector_estimator.onnx")
            .and_then(|target| target.integrity),
        Some(crate::model::catalog::FileIntegrity {
            size: 51_663_166,
            sha256: "1564c34bdb897c0006349213655979f9a7c573f27effe7ea1417f984d2315b04",
        })
    );
}

#[test]
fn corrupt_quantized_supertonic3_file_is_replaced_from_the_same_distribution() {
    let root = unique_test_models_root("supertonic3-q4-corrupt");
    let model_dir = crate::model::manager::local_tts_model_dir_from_root(
        &root,
        LocalTtsVoice::Supertonic3OnnxQuantized,
    );
    fs::create_dir_all(model_dir.join("onnx")).expect("failed to create model dir");
    fs::write(model_dir.join("onnx/vector_estimator.onnx"), b"corrupt")
        .expect("failed to write corrupt model fixture");
    let config = quantized_supertonic3_config();
    let mut targets = Vec::new();

    push_local_tts_download_targets(&mut targets, &root, &config)
        .expect("corrupt published file should schedule a replacement");

    assert!(!model_dir.join("onnx/vector_estimator.onnx").exists());
    assert!(targets.iter().any(|target| {
        target.file_name == "onnx/vector_estimator.onnx"
            && target.integrity
                == Some(crate::model::catalog::FileIntegrity {
                    size: 51_663_166,
                    sha256: "1564c34bdb897c0006349213655979f9a7c573f27effe7ea1417f984d2315b04",
                })
    }));
}
