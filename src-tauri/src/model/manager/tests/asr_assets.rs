use super::fixtures::*;

fn japanese_asr_config(mut config: ParapperConfig) -> ParapperConfig {
    use parapper_models::asr::AsrModelConfig;

    config.asr.model = AsrModel::KanariaJaLocal;
    config.asr.mode = AsrMode::Accurate;
    config.asr.precision = AsrPrecision::Int8Float32;
    config.asr.interim_model = AsrModelConfig::nemotron(AsrModel::NemotronJaLocal, 320);
    config.turn.interim_result_enabled = true;
    config
}

#[test]
fn japanese_asr_download_plan_uses_versioned_public_bundles() {
    let root = unique_test_models_root("japanese-asr-public");
    let config = japanese_asr_config(ParapperConfig::default());
    let mut targets = Vec::new();
    push_asr_download_targets_from_root(&mut targets, &root, &config).unwrap();
    let kanaria_url = "https://huggingface.co/Parakeet-Inc/kanaria/resolve/ead5e7489283b69b7d3ee5657c41695cadeacaa4/onnx/v1_0";
    let nemotron_url = "https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese/resolve/dffdb11fba3b2c2431e67a2e9fcbf743861d841b/onnx/v0_1";
    let kanaria_cache = root.join("kanaria-v1.0");
    let nemotron_cache = root.join("nemotron-ja-v0.1");
    let expected: Vec<_> = [
        (
            kanaria_url,
            &kanaria_cache,
            [
                ("encoder.q8.onnx", "onnx/encoder.q8.onnx"),
                ("decoder.onnx", "onnx/decoder.onnx"),
                ("joiner.onnx", "onnx/joiner.onnx"),
                ("tokens.txt", "tokens.txt"),
            ],
        ),
        (
            nemotron_url,
            &nemotron_cache,
            [
                ("encoder.q8.onnx", "encoder.int8.onnx"),
                ("decoder.onnx", "decoder.onnx"),
                ("joiner.onnx", "joiner.onnx"),
                ("tokens.txt", "tokens.txt"),
            ],
        ),
    ]
    .into_iter()
    .flat_map(|(url, directory, files)| {
        files.map(|(remote, local)| {
            (
                format!("{url}/{remote}?download=true"),
                directory.join(local),
                DownloadTargetKind::File,
            )
        })
    })
    .collect();
    assert_eq!(
        targets
            .iter()
            .map(|target| (target.url.clone(), target.output_path.clone(), target.kind,))
            .collect::<Vec<_>>(),
        expected,
    );
}

#[test]
fn japanese_asr_public_bundle_downloads_check_release_integrity() {
    let root = unique_test_models_root("japanese-asr-public-integrity");
    let config = japanese_asr_config(ParapperConfig::default());
    let mut targets = Vec::new();
    push_asr_download_targets_from_root(&mut targets, &root, &config).unwrap();
    // Download metadata from the same Hugging Face releases used by Parapper Browser.
    assert_eq!(
        targets
            .iter()
            .map(|target| target
                .integrity
                .map(|integrity| (integrity.size, integrity.sha256)))
            .collect::<Vec<_>>(),
        vec![
            Some((
                264_416_316,
                "462b7554baad4a64ec9272cfe5126904c296c5be7e6ca6ada9aa4709d33af115"
            )),
            Some((
                11_796_276,
                "c707b1ec5a984187731492ffe7fdcf71d07c3100d00994df95407dd0814b456b"
            )),
            Some((
                10_748_942,
                "d5adbd7cc44de800307c89b55dfc3f6aa7888b071c553e367618c563d5f9071e"
            )),
            Some((
                45_861,
                "591d1ef10411dda0bda1d01c3d7f17d3e6b9bdf4127b617186fae724fd1ba254"
            )),
            Some((
                620_760_439,
                "5e7c309f53020e37313925b15249e80d84a49bb70aaaa4c5b187f6f4b31a7871"
            )),
            Some((
                35_273_063,
                "f460c20216914d39c21794f2e5a25e973d3668726ed34f845aee9f35500d478f"
            )),
            Some((
                13_294_070,
                "3bad9d96cab430c7b658730078e86d124a8734d882529acaaf2abe674f012a53"
            )),
            Some((
                31_243,
                "f591d0a853bde0fb99e2784845452652be0d2fe79088b31d58571bf63134a8eb"
            )),
        ],
    );
}

#[test]
fn japanese_asr_reuses_managed_models_without_counting_legacy_files() {
    let root = unique_test_models_root("japanese-asr-public-cache");
    let legacy_kanaria = root.join("kanaria");
    let legacy_nemotron = root.join("nemotron-ja-160ms");
    let config = japanese_asr_config(
        serde_json::from_value(serde_json::json!({
            "asr_local_kanaria_dir": legacy_kanaria,
            "model_dir": legacy_kanaria,
        }))
        .unwrap(),
    );
    for (model, directory) in [
        (AsrModel::KanariaJaLocal, &legacy_kanaria),
        (AsrModel::NemotronJaLocal, &legacy_nemotron),
    ] {
        for file in asr_model_required_file_names(model, model.default_precision()) {
            let path = directory.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"legacy").unwrap();
        }
    }
    assert!(!model_status_from_root(&root, &config).asr.installed);

    let mut targets = Vec::new();
    push_asr_download_targets_from_root(&mut targets, &root, &config).unwrap();
    assert_eq!(targets.len(), 8);
    for target in &targets {
        let path = &target.output_path;
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"fixture").unwrap();
    }
    let status = model_status_from_root(&root, &config).asr;
    assert!(status.installed);
    assert_eq!(status.path, root.join("kanaria-v1.0").to_string_lossy());
    targets.clear();
    push_asr_download_targets_from_root(&mut targets, &root, &config).unwrap();
    assert!(targets.is_empty());
}

#[test]
fn japanese_morph_is_ready_without_installed_files() {
    let root = unique_test_models_root("japanese-morph-built-in");
    let config = parapper_config! {
        turn_detector: TurnDetector::Morph,
        ..ParapperConfig::default()
    };

    let status = model_status_from_root(&root, &config)
        .japanese_morph
        .expect("Morph mode should report its built-in dictionary");
    assert!(status.installed);
    assert!(!status.preparing);
}

#[test]
fn namo_models_follow_required_asr_models() {
    let config = parapper_config! {
        multilingual_asr_enabled: true,
        turn_detector: TurnDetector::Namo,
        enabled_asr_models: vec![
            AsrModel::NemoParakeetTdt0_6BV3Int8,
            AsrModel::ReazonSpeechK2V2,
            AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8,
            AsrModel::NemoParakeetTdt0_6BV2Int8,
        ],
        ..ParapperConfig::default()
    };

    assert_eq!(
        namo_turn_detector_models_for_config(&config),
        vec![
            NamoTurnDetectorModel::Japanese,
            NamoTurnDetectorModel::English,
            NamoTurnDetectorModel::Multilingual,
        ]
    );

    assert!(
        namo_turn_detector_models_for_config(&parapper_config! {
            turn_detector: TurnDetector::Morph,
            ..ParapperConfig::default()
        })
        .is_empty()
    );
}

#[test]
fn language_id_and_turn_detector_status_follow_mode_matrix() {
    for turn_detector in [
        TurnDetector::Simple,
        TurnDetector::Namo,
        TurnDetector::Morph,
    ] {
        for multilingual_asr_enabled in [false, true] {
            let config = parapper_config! {
                multilingual_asr_enabled: multilingual_asr_enabled,
                turn_detector: turn_detector,
                ..ParapperConfig::default()
            };

            let status = model_status_from_root(std::path::Path::new("models"), &config);

            assert_eq!(
                status.language_id.is_some(),
                multilingual_asr_enabled,
                "turn_detector={turn_detector:?}, multilingual={multilingual_asr_enabled}"
            );
            assert_eq!(
                !status.turn_detectors.is_empty(),
                config.uses_namo_turn_detector(),
                "turn_detector={turn_detector:?}, multilingual={multilingual_asr_enabled}"
            );
            assert_eq!(
                status.japanese_morph.is_some(),
                config.requires_japanese_morph_analyzer(),
                "turn_detector={turn_detector:?}, multilingual={multilingual_asr_enabled}"
            );
            assert!(status.tts.is_empty());
        }
    }
}

#[test]
fn noise_cancellation_status_only_appears_when_enabled() {
    let disabled =
        model_status_from_root(std::path::Path::new("models"), &ParapperConfig::default());
    assert!(disabled.noise_cancellation.is_none());

    let enabled = model_status_from_root(
        std::path::Path::new("models"),
        &parapper_config! {
            noise_cancellation_enabled: true,
            noise_cancellation_model: NoiseCancellationModel::UlUnas,
            ..ParapperConfig::default()
        },
    );
    assert!(enabled.noise_cancellation.is_some());
}

#[test]
fn profile_model_status_requires_each_profiles_asr_precision_and_nested_noise_model() {
    let root = unique_test_models_root("profile-model-status-assets");
    let mut first = stt_profile_for_model_assets("first", AsrModel::ReazonSpeechK2V2);
    first.asr.precision = AsrPrecision::Float32;
    let mut second = stt_profile_for_model_assets("second", AsrModel::NemoParakeetTdt0_6BV2Int8);
    second.asr.precision = AsrPrecision::Int8;
    second.noise_cancellation = NoiseCancellationConfig {
        enabled: true,
        model: NoiseCancellationModel::UlUnas,
        ..NoiseCancellationConfig::default()
    };
    let config = ParapperConfig {
        stt_profiles: vec![first.clone(), second.clone()],
        ..ParapperConfig::default()
    };

    write_required_asr_model_files(&root, first.asr.model, first.asr.precision);
    let status = model_status_from_root(&root, &config);
    assert!(
        !status.asr.installed,
        "a downloaded first profile model must not hide a missing second profile ASR asset"
    );
    assert!(
        status
            .noise_cancellation
            .as_ref()
            .is_some_and(|asset| !asset.installed),
        "nested profile NC must be reported even if global NC is disabled"
    );

    write_required_asr_model_files(&root, second.asr.model, second.asr.precision);
    let nc_dir = noise_cancellation_model_dir_from_root(&root, NoiseCancellationModel::UlUnas);
    fs::create_dir_all(&nc_dir).expect("failed to create nested NC model directory");
    for file in noise_cancellation_model_required_file_names(NoiseCancellationModel::UlUnas) {
        fs::write(nc_dir.join(file), b"model").expect("failed to write nested NC model file");
    }

    let status = model_status_from_root(&root, &config);
    assert!(status.asr.installed);
    assert!(
        status
            .noise_cancellation
            .as_ref()
            .is_some_and(|asset| asset.installed),
        "all nested profile assets installed must make the aggregate status ready"
    );
}

#[test]
fn disabled_stt_profile_assets_are_not_reported_or_requested() {
    let root = unique_test_models_root("disabled-profile-assets");
    let enabled = stt_profile_for_model_assets("enabled", AsrModel::ReazonSpeechK2V2);
    let mut disabled =
        stt_profile_for_model_assets("disabled", AsrModel::NemoParakeetTdt0_6BV2Int8);
    disabled.enabled = false;
    disabled.noise_cancellation = NoiseCancellationConfig {
        enabled: true,
        model: NoiseCancellationModel::UlUnas,
        ..NoiseCancellationConfig::default()
    };
    let config = ParapperConfig {
        stt_profiles: vec![enabled.clone(), disabled],
        ..ParapperConfig::default()
    };
    write_required_asr_model_files(&root, enabled.asr.model, enabled.asr.precision);

    let status = model_status_from_root(&root, &config);
    assert!(status.asr.installed);
    assert!(status.noise_cancellation.is_none());

    let mut targets = Vec::new();
    push_asr_download_targets_from_root(&mut targets, &root, &config)
        .expect("disabled profile assets must not be requested");
    push_noise_cancellation_download_targets(&mut targets, &root, &config)
        .expect("disabled profile noise-cancellation assets must not be requested");
    assert!(
        targets.is_empty(),
        "only missing disabled-profile ASR and NC assets remain"
    );
}

#[test]
fn profile_asr_download_deduplicates_a_shared_archive_target() {
    let root = unique_test_models_root("profile-asr-archive-dedup");
    let model = AsrModel::Nemotron3_5AsrStreaming0_6BInt8;
    assert!(
        asr_model_archive_name(model).is_some(),
        "this regression requires a catalog model downloaded as an archive"
    );
    let mut first = stt_profile_for_model_assets("first", AsrModel::ReazonSpeechK2V2);
    first.asr.interim_model = parapper_models::asr::AsrModelConfig::nemotron(model, 160);
    let mut second = stt_profile_for_model_assets("second", AsrModel::ReazonSpeechK2V2);
    second.asr.interim_model = Some(
        parapper_models::asr::AsrModelConfig::nemotron(
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            1120,
        )
        .unwrap(),
    );
    let config = ParapperConfig {
        stt_profiles: vec![first, second],
        ..ParapperConfig::default()
    };
    let mut targets = Vec::new();

    push_asr_download_targets_from_root(&mut targets, &root, &config)
        .expect("profile ASR targets should be collected");

    assert_eq!(
        targets
            .iter()
            .filter(|target| target.kind == DownloadTargetKind::TarBz2Directory)
            .count(),
        1,
        "different runtime latencies from one Nemotron family must enqueue one base archive"
    );
}

#[test]
fn profile_asr_download_unions_required_files_for_same_model_with_different_precisions() {
    let root = unique_test_models_root("profile-asr-precision-union");
    let model = AsrModel::ReazonSpeechK2V2;
    assert!(
        asr_model_archive_name(model).is_none(),
        "this regression requires a catalog model downloaded as individual files"
    );
    let mut float = stt_profile_for_model_assets("float", model);
    float.asr.precision = AsrPrecision::Float32;
    let mut quantized = stt_profile_for_model_assets("int8", model);
    quantized.asr.precision = AsrPrecision::Int8;
    let config = ParapperConfig {
        stt_profiles: vec![float, quantized],
        ..ParapperConfig::default()
    };
    let mut targets = Vec::new();

    push_asr_download_targets_from_root(&mut targets, &root, &config)
        .expect("profile ASR targets should be collected");

    let model_dir = default_asr_model_dir_from_root(&root, model);
    let expected = asr_model_required_file_names(model, AsrPrecision::Float32)
        .iter()
        .chain(asr_model_required_file_names(model, AsrPrecision::Int8))
        .map(|file| model_dir.join(file))
        .collect::<std::collections::HashSet<_>>();
    let actual = targets
        .iter()
        .map(|target| target.output_path.clone())
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(
        actual, expected,
        "same-model profile precisions must download the union of their required files exactly once"
    );
    assert_eq!(
        targets.len(),
        actual.len(),
        "shared files must be deduplicated by concrete output path"
    );
}

#[test]
fn tar_entry_path_must_stay_inside_extraction_dir() {
    let root = Path::new("extracting");

    assert_eq!(
        contained_tar_entry_path(root, Path::new("model/file.onnx"))
            .expect("normal archive path should be accepted"),
        root.join("model").join("file.onnx")
    );
    assert!(
        contained_tar_entry_path(root, Path::new("../escape")).is_err(),
        "parent components must not escape extraction dir"
    );
    assert!(
        contained_tar_entry_path(root, Path::new("/absolute/path")).is_err(),
        "absolute paths must not escape extraction dir"
    );
}

#[test]
fn asr_status_requires_all_enabled_asr_models() {
    let root = unique_test_models_root("model-status-asr");
    let config = parapper_config! {
        multilingual_asr_enabled: true,
        asr_model: AsrModel::ReazonSpeechK2V2,
        asr_precision: AsrPrecision::Int8Float32,
        enabled_asr_models: vec![
            AsrModel::ReazonSpeechK2V2,
            AsrModel::NemoParakeetTdt0_6BV2Int8,
        ],
        ..ParapperConfig::default()
    };

    write_required_asr_model_files(&root, AsrModel::ReazonSpeechK2V2, AsrPrecision::Int8Float32);

    let status = model_status_from_root(&root, &config);
    assert!(!status.asr.installed);

    write_required_asr_model_files(
        &root,
        AsrModel::NemoParakeetTdt0_6BV2Int8,
        AsrPrecision::Int8,
    );

    let status = model_status_from_root(&root, &config);
    assert!(status.asr.installed);
}

#[test]
fn reazon_accuracy_status_requires_static_reranker_assets_only_when_enabled() {
    let root = unique_test_models_root("model-status-reazon-accuracy");
    let mut config = parapper_config! {
        asr_model: AsrModel::ReazonSpeechK2V2,
        asr_precision: AsrPrecision::Int8Float32,
        ..ParapperConfig::default()
    };
    write_required_asr_model_files(&root, AsrModel::ReazonSpeechK2V2, AsrPrecision::Int8Float32);

    assert!(model_status_from_root(&root, &config).asr.installed);

    config.asr.mode = AsrMode::Accurate;
    assert!(!model_status_from_root(&root, &config).asr.installed);

    let reranker_dir = default_asr_model_dir_from_root(&root, AsrModel::ReazonSpeechK2V2)
        .join(parapper_models::asr::backend::REAZON_STATIC_EMBEDDING_DIR_NAME);
    for file in parapper_models::asr::backend::REAZON_STATIC_EMBEDDING_REQUIRED_FILES {
        let path = reranker_dir.join(file);
        fs::create_dir_all(path.parent().expect("reranker file has a parent"))
            .expect("failed to create reranker test dir");
        fs::write(path, b"installed").expect("failed to create reranker test file");
    }

    assert!(model_status_from_root(&root, &config).asr.installed);
}

#[test]
fn parakeet_status_uses_split_ctc_for_fast_and_adds_tdt_files_for_accurate() {
    use parapper_models::asr::backend::parakeet_ja::{
        HYBRID_REQUIRED_FILES, SHARED_CTC_REQUIRED_FILES,
    };

    let root = unique_test_models_root("model-status-parakeet-accuracy");
    let mut config = ParapperConfig::default();
    config.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
    config.asr.precision = AsrPrecision::Int8;
    let dir = default_asr_model_dir_from_root(&root, AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8);
    fs::create_dir_all(&dir).expect("create Parakeet fixture directory");
    fs::write(dir.join("model.int8.onnx"), b"legacy").expect("write legacy model fixture");
    fs::write(dir.join("tokens.txt"), b"legacy").expect("write legacy tokens fixture");
    assert!(
        !model_status_from_root(&root, &config).asr.installed,
        "legacy monolithic CTC files must not satisfy fast mode"
    );

    for file in SHARED_CTC_REQUIRED_FILES {
        fs::write(dir.join(file), b"shared CTC").expect("write shared CTC fixture");
    }
    assert!(model_status_from_root(&root, &config).asr.installed);

    config.asr.mode = AsrMode::Accurate;
    assert!(!model_status_from_root(&root, &config).asr.installed);
    for file in HYBRID_REQUIRED_FILES {
        fs::write(dir.join(file), b"hybrid TDT").expect("write hybrid TDT fixture");
    }
    assert!(model_status_from_root(&root, &config).asr.installed);
}

#[test]
fn parakeet_split_bundle_downloads_the_files_for_each_mode_from_the_pinned_hf_release() {
    use parapper_models::asr::backend::parakeet_ja::{
        HYBRID_REQUIRED_FILES, SHARED_CTC_REQUIRED_FILES,
    };

    let root = unique_test_models_root("parakeet-split-download-published");
    let model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
    let model_dir = default_asr_model_dir_from_root(&root, model);
    let base_url = "https://huggingface.co/nadare/parakeet-tdt_ctc-0.6b-ja-onnx-dynamic-int8/resolve/ab9073e4b457a4eb3df4e362946404be8adc0b1e";

    for (mode, additional_files) in [
        (AsrMode::Fast, &[][..]),
        (AsrMode::Accurate, HYBRID_REQUIRED_FILES),
    ] {
        let config = parapper_config! {
            asr_model: model,
            asr_precision: AsrPrecision::Int8,
            asr_mode: mode,
            ..ParapperConfig::default()
        };
        let mut targets = Vec::new();

        push_asr_download_targets_from_root(&mut targets, &root, &config)
            .expect("published Parakeet files must be scheduled");

        let expected_files = SHARED_CTC_REQUIRED_FILES
            .iter()
            .chain(additional_files)
            .copied()
            .collect::<std::collections::HashSet<_>>();
        let actual_files = targets
            .iter()
            .filter(|target| target.output_path.starts_with(&model_dir))
            .map(|target| target.file_name.as_str())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(actual_files, expected_files, "mode={mode:?}");
        assert!(
            targets
                .iter()
                .filter(|target| target.output_path.starts_with(&model_dir))
                .all(|target| {
                    target.kind == DownloadTargetKind::File
                        && target.integrity.is_some()
                        && target.url == format!("{base_url}/{}?download=true", target.file_name)
                }),
            "mode={mode:?}: every Parakeet file must come from the pinned public release"
        );
    }
}

#[test]
fn reazon_accuracy_downloads_only_the_two_files_from_the_pinned_snapshot() {
    let mut config = ParapperConfig::default();
    config.asr.model = AsrModel::ReazonSpeechK2V2;
    let model_dir = Path::new("reazon-model");
    let mut targets = Vec::new();

    push_reazon_accuracy_download_targets(
        &mut targets,
        model_dir,
        &config,
        AsrModel::ReazonSpeechK2V2,
    );
    assert!(targets.is_empty());

    config.asr.mode = AsrMode::Accurate;
    push_reazon_accuracy_download_targets(
        &mut targets,
        model_dir,
        &config,
        AsrModel::ReazonSpeechK2V2,
    );

    assert_eq!(targets.len(), 2);
    assert!(targets.iter().all(|target| {
            target.url.starts_with("https://huggingface.co/hotchpotch/static-embedding-japanese/resolve/95b3d9c80a7ccf604e2b5daee7b1b3eed6b1a9d3/")
                && target.kind == DownloadTargetKind::File
                && target.output_path.starts_with(model_dir.join("static-embedding-japanese"))
                && target.integrity.is_some()
        }));
}

#[test]
fn nemotron_asr_status_reuses_one_560ms_archive_for_every_runtime_latency() {
    for (model, archive_name) in [
        (
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
            "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2",
        ),
        (
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11.tar.bz2",
        ),
    ] {
        let root = unique_test_models_root("model-status-nemotron-asr");
        let config = parapper_config! {
            interim_asr_model: parapper_models::asr::AsrModelConfig::nemotron(model, 160),
            ..ParapperConfig::default()
        }
        .normalized();

        assert_eq!(asr_model_archive_name(model).as_deref(), Some(archive_name));

        let missing = model_status_from_root(&root, &config);
        assert!(!missing.asr.installed);

        write_required_asr_model_files(&root, model, AsrPrecision::Int8);
        write_required_asr_model_files(&root, config.asr.model, config.asr.precision);
        let integrity = asr_model_archive_integrity(model).unwrap();
        fs::write(
            default_asr_model_dir_from_root(&root, model).join(MODEL_ARCHIVE_SHA256_MARKER),
            integrity.sha256,
        )
        .unwrap();

        let installed = model_status_from_root(&root, &config);
        assert!(installed.asr.installed);
    }
}

#[test]
fn multilingual_nemotron_without_current_archive_marker_is_not_installed() {
    let root = unique_test_models_root("nemotron-current-archive-marker");
    let model = AsrModel::Nemotron3_5AsrStreaming0_6BInt8;
    write_required_asr_model_files(&root, model, AsrPrecision::Int8);
    let model_dir = default_asr_model_dir_from_root(&root, model);

    assert!(!asr_model_installed_for(
        &model_dir,
        model,
        AsrPrecision::Int8
    ));

    let expected = asr_model_archive_integrity(model).unwrap();
    fs::write(model_dir.join(MODEL_ARCHIVE_SHA256_MARKER), expected.sha256).unwrap();
    assert!(asr_model_installed_for(
        &model_dir,
        model,
        AsrPrecision::Int8
    ));
}
