use super::fixtures::*;

#[test]
fn local_translation_status_uses_selected_distribution_model_files_without_requiring_other_variants()
 {
    let root = unique_test_models_root("model-status-local-translation");
    let disabled =
        model_status_from_root(std::path::Path::new("models"), &ParapperConfig::default());
    assert!(disabled.local_translation.is_none());

    for local_model in [
        LocalTranslationModel::Lfm2Q4,
        LocalTranslationModel::CatTranslate0_8BQ4KQuant,
    ] {
        let root = root.join(format!("{local_model:?}"));
        let config = parapper_config! {
            translation_enabled: true,
            translation_mappings: vec![TranslationMapping {
                id: "translate-ja-en-local".to_string(),
                input_source: crate::config::MappingInput::All,
                backend: TranslationBackend::Local,
                local_model,
                source_lang: TranslationLanguage::Ja,
                target_lang: TranslationLanguage::En,
            }],
            ..ParapperConfig::default()
        };
        assert_eq!(
            local_translation_models_for_config(&config),
            vec![local_model]
        );

        let missing = model_status_from_root(&root, &config);
        assert_eq!(
            missing
                .local_translation
                .as_ref()
                .map(|status| status.installed),
            Some(false)
        );

        let model_dir = local_translation_model_dir_from_root(&root, local_model);
        for file in local_translation_model_required_file_names(local_model) {
            let path = model_dir.join(file);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("failed to create local translation file parent");
            }
            fs::write(path, b"test").expect("failed to write local translation required file");
        }

        let installed = model_status_from_root(&root, &config);
        assert_eq!(
            installed
                .local_translation
                .as_ref()
                .map(|status| status.installed),
            Some(true)
        );
    }
}

#[test]
fn duplicate_lfm2_q4_translation_mappings_require_model_once() {
    let config = parapper_config! {
        translation_enabled: true,
        translation_mappings: vec![
            TranslationMapping {
                id: "translate-ja-en-lfm2-1".to_string(),
                input_source: crate::config::MappingInput::All,
                backend: TranslationBackend::Local,
                local_model: LocalTranslationModel::Lfm2Q4,
                source_lang: TranslationLanguage::Ja,
                target_lang: TranslationLanguage::En,
            },
            TranslationMapping {
                id: "translate-ja-en-lfm2-2".to_string(),
                input_source: crate::config::MappingInput::All,
                backend: TranslationBackend::Local,
                local_model: LocalTranslationModel::Lfm2Q4,
                source_lang: TranslationLanguage::Ja,
                target_lang: TranslationLanguage::En,
            },
        ],
        ..ParapperConfig::default()
    };

    assert_eq!(
        local_translation_models_for_config(&config),
        vec![LocalTranslationModel::Lfm2Q4]
    );
}

#[test]
fn onnx_community_lfm2_q4_download_targets_use_hugging_face_files() {
    let root = unique_test_models_root("model-status-local-translation-targets");
    let models_root = root.join("models");
    let config = parapper_config! {
        translation_enabled: true,
        translation_mappings: vec![TranslationMapping {
            id: "translate-ja-en-lfm2".to_string(),
            input_source: crate::config::MappingInput::All,
            backend: TranslationBackend::Local,
            local_model: LocalTranslationModel::Lfm2Q4,
            source_lang: TranslationLanguage::Ja,
            target_lang: TranslationLanguage::En,
        }],
        ..ParapperConfig::default()
    };
    let mut targets = Vec::new();

    push_local_translation_download_targets_with_source_resolver(
        &mut targets,
        &models_root,
        &config,
        |_| None,
    )
    .expect("ONNX Community LFM2 Q4 should not require a local source");

    let expected_len =
        local_translation_model_required_file_names(LocalTranslationModel::Lfm2Q4).len();
    let mut output_paths = targets
        .iter()
        .map(|target| target.output_path.clone())
        .collect::<Vec<_>>();
    output_paths.sort();
    output_paths.dedup();
    assert_eq!(targets.len(), expected_len);
    assert_eq!(targets.len(), output_paths.len());
    assert!(
        targets
            .iter()
            .all(|target| target.kind == DownloadTargetKind::File)
    );
    assert!(
        targets
            .iter()
            .filter(|target| target.file_name != "LICENSE")
            .all(|target| target.url.starts_with(
                "https://huggingface.co/onnx-community/LFM2-350M-ENJP-MT-ONNX/resolve/main/"
            ))
    );
    assert_eq!(
        targets
            .iter()
            .find(|target| target.file_name == "LICENSE")
            .map(|target| target.url.as_str()),
        Some(
            "https://huggingface.co/LiquidAI/LFM2-350M-ENJP-MT/resolve/80367784d525777ad7565b24534ba5810eeac59f/LICENSE?download=true"
        )
    );
}

#[test]
fn cat_translate_download_targets_use_pinned_hugging_face_files_with_published_integrity() {
    let root = unique_test_models_root("model-status-cat-translation-targets");
    let models_root = root.join("models");
    let config = parapper_config! {
        translation_enabled: true,
        translation_mappings: vec![TranslationMapping {
            id: "translate-ja-en-cat".to_string(),
            input_source: crate::config::MappingInput::All,
            backend: TranslationBackend::Local,
            local_model: LocalTranslationModel::CatTranslate0_8BQ4KQuant,
            source_lang: TranslationLanguage::Ja,
            target_lang: TranslationLanguage::En,
        }],
        ..ParapperConfig::default()
    };
    let mut targets = Vec::new();

    push_local_translation_download_targets_with_source_resolver(
        &mut targets,
        &models_root,
        &config,
        |_| panic!("published CAT translation model must not use a local export source"),
    )
    .expect("published CAT translation model should use Hugging Face");

    let required_files = local_translation_model_required_file_names(
        LocalTranslationModel::CatTranslate0_8BQ4KQuant,
    );
    assert_eq!(targets.len(), required_files.len());
    assert!(targets.iter().all(|target| {
            target.url.starts_with(
                "https://huggingface.co/nadare/CAT-Translate-0.8b-onnx-q4-k-quant/resolve/a6369bfcaa1f7c9a8df7294c6b2011286e5dc843/",
            ) && target.kind == DownloadTargetKind::File
                && target.integrity.is_some()
        }));
    assert_eq!(
        targets
            .iter()
            .find(|target| target.file_name == "model_q4.onnx.data")
            .and_then(|target| target.integrity),
        Some(crate::model::catalog::FileIntegrity {
            size: 596_894_720,
            sha256: "66839e48f81021eb3f6cf888b57411021914555f705024b15bd76a15e0956480",
        })
    );
}

#[test]
fn listener_model_selection_does_not_change_internal_translation_model_requirements() {
    let config = parapper_config! {
        translation_enabled: false,
        translation_local_server_model: LocalTranslationModel::CatTranslate0_8BQ4KQuant,
        ..ParapperConfig::default()
    };

    assert!(local_translation_models_for_config(&config).is_empty());
    assert!(
        model_status_from_root(std::path::Path::new("models"), &config)
            .local_translation
            .is_none()
    );
}

#[test]
fn corrupt_cat_translate_file_is_replaced_from_the_published_distribution() {
    let root = unique_test_models_root("model-status-cat-translation-corrupt-file");
    let models_root = root.join("models");
    let model_dir = local_translation_model_dir_from_root(
        &models_root,
        LocalTranslationModel::CatTranslate0_8BQ4KQuant,
    );
    fs::create_dir_all(&model_dir).expect("failed to create CAT model dir");
    fs::write(model_dir.join("model_q4.onnx"), b"not the published model")
        .expect("failed to write corrupt CAT model");
    let config = parapper_config! {
        translation_enabled: true,
        translation_mappings: vec![TranslationMapping {
            id: "translate-ja-en-cat".to_string(),
            input_source: crate::config::MappingInput::All,
            backend: TranslationBackend::Local,
            local_model: LocalTranslationModel::CatTranslate0_8BQ4KQuant,
            source_lang: TranslationLanguage::Ja,
            target_lang: TranslationLanguage::En,
        }],
        ..ParapperConfig::default()
    };
    let mut targets = Vec::new();

    push_local_translation_download_targets_with_source_resolver(
        &mut targets,
        &models_root,
        &config,
        |_| None,
    )
    .expect("corrupt CAT file should schedule a verified replacement");

    assert!(!model_dir.join("model_q4.onnx").exists());
    assert!(targets.iter().any(|target| {
        target.file_name == "model_q4.onnx"
            && target.integrity
                == Some(crate::model::catalog::FileIntegrity {
                    size: 211_164,
                    sha256: "af6fac6bb8df46ce7cffecde2fca833a92b64d4e46c5d873abb7fc3d60423fc3",
                })
    }));
}

#[test]
fn published_cat_translate_does_not_use_a_local_export_source() {
    assert_eq!(
        local_translation_model_local_source_dir(LocalTranslationModel::CatTranslate0_8BQ4KQuant),
        None
    );
}

#[test]
fn onnx_community_lfm2_q4_does_not_use_a_local_export_source() {
    assert_eq!(
        local_translation_model_local_source_dir(LocalTranslationModel::Lfm2Q4),
        None
    );
}
