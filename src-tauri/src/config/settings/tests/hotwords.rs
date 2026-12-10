use super::*;

#[test]
fn hotwords_are_persisted_with_surface_readings_and_optional_score() {
    let mut config = ParapperConfig::default();
    config.asr.hotwords = vec![AsrHotword {
        surface: " 斎藤 ".to_string(),
        readings: vec!["ｻｲﾄｳ".to_string(), "さいとう".to_string()],
        score: Some(2.5),
    }];

    let value = serde_json::to_value(config.normalized()).expect("config should serialize");

    assert_eq!(
        value["asr_hotwords"][0],
        serde_json::json!({
            "surface": "斎藤",
            "readings": ["さいとう"],
            "score": 2.5
        })
    );
}

#[test]
fn hotword_validation_rejects_empty_score_and_cross_surface_reading_conflicts() {
    let mut config = ParapperConfig::default();
    config.asr.hotwords = vec![
        AsrHotword {
            surface: "有効".to_string(),
            readings: vec!["ゆうこう".to_string()],
            score: None,
        },
        AsrHotword {
            surface: "別表記".to_string(),
            readings: vec!["ユウコウ".to_string()],
            score: Some(1.0),
        },
    ];

    let error = config
        .validate()
        .expect_err("same normalized reading must not target two surfaces");
    assert!(error.to_string().contains("conflicts"));

    config.asr.hotwords[1].readings = vec!["べつひょうき".to_string()];
    config.asr.hotwords[1].score = Some(0.0);
    let error = config
        .validate()
        .expect_err("non-positive score must be rejected before save");
    assert!(error.to_string().contains("score"));

    config.asr.hotwords[1].score = None;
    config.asr.hotwords[1].surface.clear();
    let error = config
        .validate()
        .expect_err("empty surface must be rejected before save");
    assert!(error.to_string().contains("surface"));
}

#[test]
fn hotword_normalization_drops_empty_surfaces_and_invalid_scores() {
    let mut config = ParapperConfig::default();
    config.asr.hotwords = vec![
        AsrHotword {
            surface: "  ".to_string(),
            readings: vec!["不要".to_string()],
            score: Some(1.0),
        },
        AsrHotword {
            surface: "有効".to_string(),
            readings: vec![
                "  ユウコウ ".to_string(),
                "ゆうこう".to_string(),
                " ".to_string(),
            ],
            score: Some(-1.0),
        },
    ];

    let normalized = config.normalized();

    assert_eq!(normalized.asr.hotwords.len(), 1);
    assert_eq!(normalized.asr.hotwords[0].surface, "有効");
    assert_eq!(normalized.asr.hotwords[0].readings, vec!["ゆうこう"]);
    assert_eq!(normalized.asr.hotwords[0].score, None);
}

#[test]
fn hotword_validation_rejects_surface_reading_aliases_for_different_outputs() {
    let mut config = ParapperConfig::default();
    config.asr.hotwords = vec![
        AsrHotword {
            surface: "サイトウ".to_string(),
            readings: Vec::new(),
            score: None,
        },
        AsrHotword {
            surface: "斎藤".to_string(),
            readings: vec!["さいとう".to_string()],
            score: None,
        },
    ];

    assert!(config.validate().is_err());
}

#[test]
fn hotword_validation_accepts_terminal_prefixes_even_for_the_same_surface() {
    let mut config = ParapperConfig::default();
    config.asr.hotwords = vec![AsrHotword {
        surface: "東京".to_string(),
        readings: vec!["とうきょう".to_string(), "とうきょうと".to_string()],
        score: None,
    }];

    config.validate().unwrap();
    let restored: ParapperConfig =
        serde_json::from_str(&serde_json::to_string(&config).unwrap()).unwrap();
    assert_eq!(restored.asr.hotwords, config.asr.hotwords);
}

#[test]
fn effective_hotwords_require_opt_in_accurate_mode_supported_model_and_entries() {
    let mut config = ParapperConfig::default();
    config.asr.hotwords = vec![AsrHotword {
        surface: "固有名詞".to_string(),
        readings: vec!["こゆうめいし".to_string()],
        score: None,
    }];

    assert!(!config.hotwords_enabled());

    config.asr.mode = AsrMode::Accurate;
    assert!(
        !config.hotwords_enabled(),
        "the separate checkbox is required"
    );
    config.asr.hotwords_enabled = true;
    assert!(config.hotwords_enabled());

    config.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
    assert!(
        config.hotwords_enabled(),
        "Parakeet JA accurate supports hotwords"
    );

    config.asr.model = AsrModel::NemoParakeetTdt0_6BV2Int8;
    assert!(
        !config.hotwords_enabled(),
        "unsupported models must never receive hotwords"
    );
}

#[test]
fn unsupported_primary_models_normalize_to_fast_mode_without_losing_hotword_list() {
    let mut config = ParapperConfig::default();
    config.asr.model = AsrModel::NemoParakeetTdt0_6BV2Int8;
    config.asr.language = config.asr.model.language();
    config.asr.mode = AsrMode::Accurate;
    config.asr.hotwords_enabled = true;
    config.asr.hotwords = vec![AsrHotword {
        surface: "保存する語".to_string(),
        readings: vec![],
        score: None,
    }];

    let normalized = config.normalized();
    assert_eq!(normalized.asr.mode, AsrMode::Fast);
    assert!(normalized.asr.hotwords_enabled);
    assert_eq!(normalized.asr.hotwords[0].surface, "保存する語");
}
