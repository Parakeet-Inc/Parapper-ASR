use super::*;

#[test]
fn unsupported_model_precision_is_normalized() {
    let config = config_with(|config| {
        config.asr.language = AsrLanguage::English;
        config.asr.model = AsrModel::NemoParakeetTdt0_6BV2Int8;
        config.asr.precision = AsrPrecision::Float32;
    });

    assert_eq!(config.asr.precision, AsrPrecision::Int8);
}

#[test]
fn required_asr_models_include_interim_only_model_without_duplicates() {
    let config = config_with(|config| {
        config.asr.model = AsrModel::ReazonSpeechK2V2;
        config.asr.interim_model =
            Some(AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 560).unwrap());
        config.asr.multilingual_enabled = false;
    });

    assert_eq!(
        config.required_asr_models(),
        vec![
            AsrModel::ReazonSpeechK2V2,
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
        ]
    );
}

#[test]
fn primary_asr_model_normalization_replaces_interim_only_nemotron() {
    let config = config_with(|config| {
        config.asr.language = AsrLanguage::Multilingual;
        config.asr.model = AsrModel::Nemotron3_5AsrStreaming0_6BInt8;
        config.asr.multilingual_enabled = false;
    });

    assert_eq!(config.asr.language, AsrLanguage::EuropeanMultilingual);
    assert_eq!(config.asr.model, AsrModel::NemoParakeetTdt0_6BV3Int8);
    assert_eq!(
        config.completion_asr_model(),
        AsrModel::NemoParakeetTdt0_6BV3Int8,
        "Nemotron streaming models are restricted to interim display"
    );
    assert_eq!(
        config.required_asr_models(),
        vec![AsrModel::NemoParakeetTdt0_6BV3Int8]
    );
}

#[test]
fn final_capable_interim_override_normalizes_to_primary_model() {
    let config = config_with(|config| {
        config.asr.model = AsrModel::ReazonSpeechK2V2;
        config.asr.interim_model = Some(AsrModelConfig::with_default_params(
            AsrModel::NemoParakeetTdt0_6BV2Int8,
        ));
    });

    assert_eq!(config.asr.interim_model, None);
    assert_eq!(
        config.required_asr_models(),
        vec![AsrModel::ReazonSpeechK2V2]
    );
}

#[test]
fn nemotron_models_are_int8_only_and_expose_streaming_languages() {
    let cases = [
        (
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
            AsrLanguage::English,
            "en",
        ),
        (
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
            AsrLanguage::English,
            "en",
        ),
        (
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
            AsrLanguage::English,
            "en",
        ),
        (
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
            AsrLanguage::English,
            "en",
        ),
        (
            AsrModel::NemotronSpeechStreamingEn0_6BInt8,
            AsrLanguage::English,
            "en",
        ),
        (
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            AsrLanguage::Multilingual,
            "ja",
        ),
        (
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            AsrLanguage::Multilingual,
            "ja",
        ),
        (
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            AsrLanguage::Multilingual,
            "ja",
        ),
        (
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            AsrLanguage::Multilingual,
            "ja",
        ),
        (
            AsrModel::Nemotron3_5AsrStreaming0_6BInt8,
            AsrLanguage::Multilingual,
            "ja",
        ),
    ];

    for (model, language, required_language_code) in cases {
        assert!(model.is_nemotron());
        assert_eq!(model.implementation(), AsrModelImplementation::Nemotron);
        assert_eq!(model.capability(), AsrModelCapability::InterimOnly);
        assert_eq!(model.language(), language);
        assert!(
            model
                .supported_language_codes()
                .contains(&required_language_code)
        );
        assert_eq!(model.default_precision(), AsrPrecision::Int8);
        assert!(model.supports_precision(AsrPrecision::Int8));
        assert!(!model.supports_precision(AsrPrecision::Float32));
    }
}

#[test]
fn european_multilingual_defaults_to_parakeet_v3() {
    let config = config_with(|config| {
        config.asr.language = AsrLanguage::EuropeanMultilingual;
    });

    assert_eq!(config.asr.model, AsrModel::NemoParakeetTdt0_6BV3Int8);
}

#[test]
fn negative_asr_num_threads_is_normalized_to_auto() {
    let config = config_with(|config| {
        config.asr.num_threads = -1;
    });

    assert_eq!(config.asr.num_threads, 0);
}

#[test]
fn auto_asr_num_threads_resolves_to_available_parallelism() {
    let config = config_with(|config| {
        config.asr.num_threads = 0;
    });
    let expected = std::thread::available_parallelism()
        .map(usize::from)
        .ok()
        .and_then(|threads| i32::try_from(threads).ok())
        .filter(|threads| *threads > 0)
        .unwrap_or(1);

    assert_eq!(config.effective_asr_num_threads(), expected);
}

#[test]
fn explicit_asr_num_threads_is_used_as_effective_thread_count() {
    let config = config_with(|config| {
        config.asr.num_threads = 4;
    });

    assert_eq!(config.effective_asr_num_threads(), 4);
}

#[test]
fn vad_interval_is_normalized_to_supported_chunk_size() {
    let config = config_with(|config| {
        config.segmentation.vad_interval_ms = 100;
        config.segmentation.segment_start_speech_ms = 300;
    });

    assert_eq!(config.segmentation.vad_interval_ms, 32);
    assert_eq!(config.segmentation.segment_start_speech_ms, 300);
}

#[test]
fn default_vad_timing_keeps_short_speech_starts_responsive() {
    let config = ParapperConfig::default();

    assert_eq!(config.turn.interim_result_silence_ms, 96);
    assert_eq!(config.turn.check_silence_ms, 320);
    assert_eq!(config.segmentation.segment_start_speech_ms, 96);
}

#[test]
fn turn_detector_thresholds_are_normalized() {
    let config = config_with(|config| {
        config.turn.interim_result_silence_ms = 1;
        config.turn.check_silence_ms = 1;
        config.turn.namo_confidence_threshold = 2.0;
        config.turn.namo_context_max_tokens = 999;
    });

    assert_eq!(config.turn.interim_result_silence_ms, 32);
    assert_eq!(config.turn.check_silence_ms, 32);
    assert!((config.turn.namo_confidence_threshold - 1.0).abs() < f32::EPSILON);
    assert_eq!(config.turn.namo_context_max_tokens, 512);
}

#[test]
fn namo_turn_detector_keeps_interim_and_check_silence_independent() {
    let config = config_with(|config| {
        config.turn.detector = TurnDetector::Namo;
        config.turn.interim_result_silence_ms = 96;
        config.turn.check_silence_ms = 320;
    });

    assert_eq!(config.turn.interim_result_silence_ms, 96);
    assert_eq!(config.turn.check_silence_ms, 320);
}

#[test]
fn input_volume_is_normalized_to_supported_db_range() {
    let config = config_with(|config| {
        config.input.volume_db = 99.0;
    });

    assert!((config.input.volume_db - 20.0).abs() < f32::EPSILON);
}

#[test]
fn turn_detector_mode_capabilities_are_separated() {
    let mut namo_config = ParapperConfig::default();
    namo_config.turn.detector = TurnDetector::Namo;
    assert_eq!(
        namo_config.turn_detector_class(),
        TurnDetectorClass::Model(TurnDetectorModel::Namo)
    );
    assert_eq!(
        namo_config.turn_detector_model(),
        Some(TurnDetectorModel::Namo)
    );
    assert!(namo_config.uses_namo_turn_detector());
    assert!(namo_config.uses_morph_turn_boundary());
    assert!(namo_config.requires_japanese_morph_analyzer());

    let mut morph_config = ParapperConfig::default();
    morph_config.turn.detector = TurnDetector::Morph;
    assert_eq!(
        morph_config.turn_detector_class(),
        TurnDetectorClass::Simple
    );
    assert_eq!(morph_config.turn_detector_model(), None);
    assert!(!morph_config.uses_namo_turn_detector());
    assert!(morph_config.uses_morph_turn_boundary());
    assert!(morph_config.requires_japanese_morph_analyzer());

    assert!(TurnDetector::Namo.can_connect_interim_after_completion());
    assert!(TurnDetector::Morph.can_connect_interim_after_completion());
    assert!(!TurnDetector::Simple.can_connect_interim_after_completion());
}

#[test]
fn stt_profile_turn_detector_asset_requirements_are_scoped_to_each_profile() {
    let mut simple_japanese = stt_profile("ja-simple", "Japanese", None, None, 0);
    simple_japanese.turn.detector = TurnDetector::Simple;
    simple_japanese.asr.language = AsrLanguage::Japanese;
    simple_japanese.asr.model = AsrModel::ReazonSpeechK2V2;

    let mut namo_english = stt_profile("en-namo", "English", Some("host"), Some("id"), 0);
    namo_english.turn.detector = TurnDetector::Namo;
    namo_english.asr.language = AsrLanguage::English;
    namo_english.asr.model = AsrModel::NemoParakeetTdt0_6BV2Int8;
    namo_english.asr.enabled_models = vec![namo_english.asr.model];

    let config = ParapperConfig {
        stt_profiles: vec![simple_japanese.clone(), namo_english.clone()],
        ..ParapperConfig::default()
    };

    assert!(config.uses_namo_turn_detector());
    // Namo also exposes a morph-aware boundary implementation, but only
    // its own English ASR lane contributes to the morph asset requirement.
    assert!(config.uses_morph_turn_boundary());
    assert_eq!(
        config.required_namo_turn_detector_languages(),
        vec![AsrLanguage::English]
    );
    assert!(!config.requires_japanese_morph_analyzer());

    let mut morph_japanese = simple_japanese;
    morph_japanese.id = "ja-morph".to_owned();
    morph_japanese.name = "Japanese morph".to_owned();
    morph_japanese.turn.detector = TurnDetector::Morph;
    let config = ParapperConfig {
        stt_profiles: vec![namo_english, morph_japanese],
        ..ParapperConfig::default()
    };
    assert!(config.uses_morph_turn_boundary());
    assert!(config.requires_japanese_morph_analyzer());
}

#[test]
fn disabled_stt_profiles_do_not_require_turn_detector_assets() {
    let mut enabled = stt_profile("enabled", "Enabled", None, None, 0);
    enabled.turn.detector = TurnDetector::Simple;
    let mut disabled = stt_profile("disabled", "Disabled", Some("host"), Some("id"), 0);
    disabled.enabled = false;
    disabled.turn.detector = TurnDetector::Namo;
    disabled.asr.language = AsrLanguage::English;
    disabled.asr.model = AsrModel::NemoParakeetTdt0_6BV2Int8;
    disabled.asr.enabled_models = vec![disabled.asr.model];

    let config = ParapperConfig {
        stt_profiles: vec![enabled, disabled],
        ..ParapperConfig::default()
    };

    assert!(!config.uses_namo_turn_detector());
    assert!(!config.uses_morph_turn_boundary());
    assert!(config.required_namo_turn_detector_languages().is_empty());
    assert!(!config.requires_japanese_morph_analyzer());
}

#[test]
fn resolved_stt_profile_is_flat_and_does_not_inherit_sibling_turn_detectors() {
    let mut simple = stt_profile("simple", "Simple", None, None, 0);
    simple.turn.detector = TurnDetector::Simple;
    let mut namo = stt_profile("namo", "Namo", Some("host"), Some("id"), 0);
    namo.turn.detector = TurnDetector::Namo;
    let config = ParapperConfig {
        stt_profiles: vec![simple, namo],
        ..ParapperConfig::default()
    };

    let simple_config = config
        .config_for_stt_profile("simple")
        .expect("simple profile should resolve");
    assert!(simple_config.stt_profiles.is_empty());
    assert!(!simple_config.uses_namo_turn_detector());

    let namo_config = config
        .config_for_stt_profile("namo")
        .expect("namo profile should resolve");
    assert!(namo_config.stt_profiles.is_empty());
    assert!(namo_config.uses_namo_turn_detector());
}

#[test]
fn namo_turn_detector_is_kept_for_english_and_multilingual_asr() {
    for (language, expected_model) in [
        (AsrLanguage::English, AsrModel::NemoParakeetTdt0_6BV2Int8),
        (
            AsrLanguage::EuropeanMultilingual,
            AsrModel::NemoParakeetTdt0_6BV3Int8,
        ),
    ] {
        let config = config_with(|config| {
            config.asr.language = language;
            config.asr.model = expected_model;
            config.turn.detector = TurnDetector::Namo;
            config.asr.multilingual_enabled = false;
        });

        assert_eq!(config.turn.detector, TurnDetector::Namo);
        assert_eq!(config.required_asr_models(), vec![expected_model]);
        assert_eq!(
            config.required_namo_turn_detector_languages(),
            vec![language],
            "language={language:?}"
        );
    }
}
