use parapper_models::asr::{
    AsrModel, AsrModelConfig,
    contracts::{KANARIA, NemotronContract, NemotronExport, NemotronLatency, NemotronPromptInput},
};
use parapper_models::{nc_contract::UL_UNAS, tts::LocalTtsVoice, vad::SILERO};

#[test]
fn nemotron_export_selection_keeps_official_and_fine_tuned_vocabulary_contracts_distinct() {
    let english = NemotronContract::for_model_config(
        AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 160).unwrap(),
    )
    .unwrap();
    let multilingual = NemotronContract::for_model_config(
        AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 160).unwrap(),
    )
    .unwrap();
    let tuned = NemotronContract::for_model_config(
        AsrModelConfig::nemotron(AsrModel::NemotronJaLocal, 160).unwrap(),
    )
    .unwrap();

    assert_eq!(english.export, NemotronExport::OfficialEnglish);
    assert_eq!(multilingual.export, NemotronExport::OfficialMultilingual);
    assert_eq!(tuned.export, NemotronExport::JapaneseFineTuned);
    assert_eq!(tuned.latency.milliseconds, 160);
    assert_eq!(
        [english, multilingual, tuned].map(|contract| (
            contract.export.spec().blank_id,
            contract.export.spec().vocabulary_size,
            contract.cache_channel_shape(),
            contract.export.spec().prompt_input,
        )),
        [
            (
                1024,
                Some(1025),
                [1, 24, 70, 1024],
                NemotronPromptInput::Absent
            ),
            (
                13087,
                Some(13088),
                [1, 24, 56, 1024],
                NemotronPromptInput::Required
            ),
            (0, None, [1, 24, 56, 1024], NemotronPromptInput::Optional),
        ],
    );
    assert_eq!(KANARIA.blank_id, 0);
    assert!(
        NemotronContract::for_model_config(AsrModelConfig::with_default_params(
            AsrModel::KanariaJaLocal
        ))
        .is_none()
    );
    assert!(NemotronLatency::from_ms(200).is_none());
}

#[test]
fn all_japanese_nemotron_latencies_use_one_encoder_bundle() {
    for ms in [80, 160, 320, 560, 1120] {
        let model_config = AsrModelConfig::nemotron(AsrModel::NemotronJaLocal, ms).unwrap();
        let contract = NemotronContract::for_model_config(model_config).unwrap();
        assert_eq!(contract.export, NemotronExport::JapaneseFineTuned);
        assert_eq!(contract.latency.milliseconds, ms);
        assert_eq!(
            contract.export.native_required_files(),
            [
                "encoder.int8.onnx",
                "decoder.onnx",
                "joiner.onnx",
                "tokens.txt"
            ]
        );
    }
}

#[test]
fn silero_context_and_ul_unas_delay_follow_the_pcm_and_tensor_contracts() {
    assert_eq!(
        (
            SILERO.sample_rate_hz,
            SILERO.chunk_samples,
            SILERO.context_samples,
            SILERO.state_shape
        ),
        (16_000, 512, 64, [2, 1, 128]),
    );
    assert_eq!(UL_UNAS.hop_size * 2, SILERO.chunk_samples);
    assert_eq!(UL_UNAS.output_delay_samples(), UL_UNAS.hop_size);
    assert_eq!(UL_UNAS.frequency_bins(), 257);
    assert_eq!(UL_UNAS.conv_cache.shape, [1, 5358]);
    assert_eq!(UL_UNAS.tfa_cache.shape, [1, 402]);
    assert_eq!(UL_UNAS.inter_cache.shape, [1, 1056]);
}

#[test]
fn local_voice_languages_and_speaker_ids_match_the_supertonic_artifacts() {
    use parapper_models::tts::{supertonic_required_files, supertonic_style_file};

    assert!(
        !LocalTtsVoice::Supertonic2Onnx
            .supported_language_codes()
            .unwrap()
            .contains(&"ja")
    );
    assert!(
        LocalTtsVoice::Supertonic3OnnxQuantized
            .supported_language_codes()
            .unwrap()
            .contains(&"ja")
    );
    for (id, expected) in [
        (None, "voice_styles/F1.json"),
        (Some(4), "voice_styles/F5.json"),
        (Some(5), "voice_styles/M1.json"),
        (Some(9), "voice_styles/M5.json"),
        (Some(99), "voice_styles/M5.json"),
        (Some(-1), "voice_styles/F1.json"),
    ] {
        assert_eq!(supertonic_style_file(id), expected);
        assert!(supertonic_required_files().any(|path| path == expected));
    }
}
