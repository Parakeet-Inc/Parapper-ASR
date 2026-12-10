use std::{fs, path::PathBuf, sync::Arc};

use tokio::sync::Mutex;
use uuid::Uuid;

use super::{
    AppState, TranslationHttpListenerStatus,
    recognition_session::{RecognitionSessionOwner, RecognitionSessionSlot},
};
use crate::{
    config::{
        AsrMode, AsrModel, AsrPrecision, InputSourceKind, LocalTranslationModel, LocalTtsVoice,
        NeoSendTiming, ParapperConfig, SpeechBackend, SpeechMapping, SpeechSourceKind,
        SttProfileConfig, SttProfileDisplayColor, SttProfileInputConfig, TranslationBackend,
        TranslationLanguage, TranslationMapping, TurnDetector,
    },
    recognition::{RecognitionStatus, RuntimeConfigState},
};

fn translation_mapping(backend: TranslationBackend) -> TranslationMapping {
    TranslationMapping {
        id: "translation-route".to_string(),
        input_source: crate::config::MappingInput::All,
        backend,
        local_model: LocalTranslationModel::default(),
        source_lang: TranslationLanguage::Ja,
        target_lang: TranslationLanguage::En,
    }
}

fn speech_mapping(backend: SpeechBackend) -> SpeechMapping {
    SpeechMapping {
        id: "speech-route".to_string(),
        source_kind: SpeechSourceKind::Recognition,
        input_source: crate::config::MappingInput::All,
        source_lang: None,
        target_lang: None,
        backend,
        talker: "voice".to_string(),
        local_tts_voice: (backend == SpeechBackend::LocalTts)
            .then_some(LocalTtsVoice::Supertonic2Onnx),
        local_tts_language: None,
        local_tts_speaker_id: None,
        output_device_id: None,
        output_device_host: None,
        output_device_name: None,
        muted: false,
        volume: 0.0,
    }
}

pub(crate) fn test_app_state(config: &ParapperConfig, status: RecognitionStatus) -> AppState {
    let root = std::env::temp_dir().join(format!("parapper-state-test-{}", Uuid::new_v4()));
    let config_path = root.join("config.json");
    config.save(&config_path).unwrap();
    AppState {
        config_path,
        config_presets_path: root.join("config-presets.json"),
        models_root: root.join("models"),
        config: Mutex::new(config.clone()),
        runtime_config: Arc::new(RuntimeConfigState::new(config.clone())),
        recognition_status: Mutex::new(status),
        recognition_session: Mutex::new(RecognitionSessionSlot::default()),
        streaming_recognition_server: Mutex::new(None),
        translation_http_listener: std::sync::Mutex::new(None),
        translation_http_listener_status: std::sync::Mutex::new(
            TranslationHttpListenerStatus::default(),
        ),
    }
}

fn persisted_config(path: &PathBuf) -> ParapperConfig {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

pub(crate) fn stt_profile(id: &str, device: &str, channel_index: u16) -> SttProfileConfig {
    let defaults = ParapperConfig::default();
    SttProfileConfig {
        id: id.to_owned(),
        name: id.to_owned(),
        enabled: true,
        neo_http_enabled: true,
        developer_http_enabled: true,
        display_color: SttProfileDisplayColor::Green,
        input: SttProfileInputConfig {
            kind: crate::config::SttProfileInputKind::DesktopAudio,
            device_host: Some("wasapi".to_owned()),
            device_id: Some(device.to_owned()),
            device_name: Some(device.to_owned()),
            channel_index,
            volume_db: 0.0,
            muted: false,
        },
        noise_cancellation: defaults.noise_cancellation,
        segmentation: defaults.segmentation,
        turn: defaults.turn,
        asr: defaults.asr,
        delivery_profile_id: None,
    }
}

fn profile_config() -> ParapperConfig {
    ParapperConfig {
        stt_profiles: vec![
            stt_profile("profile-a", "device-a", 0),
            stt_profile("profile-b", "device-b", 0),
        ],
        ..ParapperConfig::default()
    }
}

fn remove_test_state(state: AppState) {
    let root = state
        .config_path
        .parent()
        .expect("test config must have a parent")
        .to_path_buf();
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

type ConfigMutation = fn(&mut ParapperConfig);

#[tokio::test]
async fn running_recognition_rejects_each_session_fixed_stt_change_without_partial_save() {
    let cases: [(&str, ConfigMutation); 16] = [
        ("primary ASR model", |config| {
            config.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
        }),
        ("ASR precision", |config| {
            config.asr.precision = AsrPrecision::Float32;
        }),
        ("interim ASR model", |config| {
            config.asr.interim_model = Some(
                parapper_models::asr::AsrModelConfig::nemotron(
                    AsrModel::NemotronSpeechStreamingEn0_6BInt8,
                    160,
                )
                .unwrap(),
            );
        }),
        ("ASR thread count", |config| config.asr.num_threads = 2),
        ("multilingual ASR", |config| {
            config.asr.multilingual_enabled = true;
        }),
        ("enabled ASR models", |config| {
            config
                .asr
                .enabled_models
                .push(AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8);
        }),
        ("Turn Detector", |config| {
            config.turn.detector = TurnDetector::Namo;
        }),
        ("interim recognition topology", |config| {
            config.turn.interim_result_enabled = false;
        }),
        ("noise cancellation", |config| {
            config.noise_cancellation.enabled = true;
        }),
        ("noise cancellation target", |config| {
            config.noise_cancellation.target = crate::config::NoiseCancellationTarget::VadAndAsr;
        }),
        ("model directory", |config| {
            config.models.dir = Some("other-models".to_string());
        }),
        ("input source", |config| {
            config.input.source_kind = InputSourceKind::WebSocket;
        }),
        ("ASR decoding mode", |config| {
            config.asr.mode = AsrMode::Accurate;
        }),
        ("developer listener", |config| {
            config.streaming_recognition.enabled = true;
        }),
        ("new local translation route", |config| {
            config
                .translation
                .mappings
                .push(translation_mapping(TranslationBackend::Local));
        }),
        ("new local speech route", |config| {
            config
                .speech
                .mappings
                .push(speech_mapping(SpeechBackend::LocalTts));
        }),
    ];

    for status in [
        RecognitionStatus::WaitingForClient,
        RecognitionStatus::Listening,
        RecognitionStatus::Draining,
    ] {
        for (name, mutate) in cases {
            let previous = ParapperConfig::default();
            let state = test_app_state(&previous, status);
            let config_path = state.config_path.clone();
            let mut next = previous.clone();
            mutate(&mut next);

            let error = state.set_config(next).await.expect_err(name).to_string();

            assert!(
                error.contains("recognition must be stopped"),
                "{name} returned an unclear error in {status:?}: {error}"
            );
            assert_eq!(state.get_config().await, previous, "{name} in {status:?}");
            assert_eq!(
                state.runtime_config_snapshot().unwrap(),
                previous,
                "{name} in {status:?}"
            );
            assert_eq!(
                persisted_config(&config_path),
                previous,
                "{name} in {status:?}"
            );
            remove_test_state(state);
        }
    }
}

#[tokio::test]
async fn running_recognition_accepts_one_transaction_of_runtime_parameters() {
    let previous = ParapperConfig::default();
    let state = test_app_state(&previous, RecognitionStatus::Listening);
    let mut next = previous.clone();
    next.input.volume_db = 6.0;
    next.segmentation.vad_threshold = 0.25;
    next.segmentation.segment_start_speech_ms = 160;
    next.turn.interim_result_silence_ms = 192;
    next.turn.check_silence_ms = 640;
    next.turn.namo_confidence_threshold = 0.65;
    next.turn.namo_context_max_tokens = 128;
    next.turn.rerecognize_full_on_complete = true;
    next.asr.normalize_input_audio = false;
    next.neo.http_enabled = true;
    next.neo.http_port = 15521;
    next.streaming_recognition.http_url = "http://127.0.0.1:15523/events".to_string();
    next.translation.enabled = true;
    next.translation.ync_plugin_port = 8081;
    next.translation.send_timing = NeoSendTiming::Interim;
    next.translation
        .mappings
        .push(translation_mapping(TranslationBackend::Ync));
    next.speech
        .mappings
        .push(speech_mapping(SpeechBackend::Ync));

    let saved = state.set_config(next.clone()).await.unwrap();

    assert_eq!(saved, next.normalized());
    remove_test_state(state);
}

#[tokio::test]
async fn running_profile_recognition_keeps_gain_and_mute_live_but_rejects_session_changes() {
    type ProfileMutation = fn(&mut ParapperConfig);

    let allowed: [(&str, ProfileMutation); 3] = [
        ("profile volume", |config| {
            config.stt_profiles[0].input.volume_db = 3.0;
        }),
        ("profile mute", |config| {
            config.stt_profiles[1].input.muted = true;
        }),
        ("profile volume and mute", |config| {
            config.stt_profiles[0].input.volume_db = -5.0;
            config.stt_profiles[1].input.muted = true;
        }),
    ];
    let rejected: [(&str, ProfileMutation); 9] = [
        ("profile device", |config| {
            config.stt_profiles[0].input.device_id = Some("other-device".to_owned());
        }),
        ("profile channel", |config| {
            config.stt_profiles[0].input.channel_index = 1;
        }),
        ("profile display color", |config| {
            config.stt_profiles[0].display_color = SttProfileDisplayColor::Blue;
        }),
        ("profile noise cancellation", |config| {
            config.stt_profiles[0].noise_cancellation.enabled = true;
        }),
        ("profile Turn detector", |config| {
            config.stt_profiles[0].turn.detector = TurnDetector::Namo;
        }),
        ("profile ASR", |config| {
            config.stt_profiles[0].asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
        }),
        ("profile set", |config| {
            config.stt_profiles.pop();
        }),
        ("profile add", |config| {
            config
                .stt_profiles
                .push(stt_profile("profile-c", "device-c", 0));
        }),
        ("profile reorder", |config| {
            config.stt_profiles.reverse();
        }),
    ];

    for (name, mutate) in allowed {
        let previous = profile_config();
        let state = test_app_state(&previous, RecognitionStatus::Listening);
        let mut next = previous.clone();
        mutate(&mut next);

        state
            .set_config(next.clone())
            .await
            .unwrap_or_else(|error| panic!("{name} should be allowed: {error}"));
        assert_eq!(state.get_config().await, next.normalized(), "{name}");
        remove_test_state(state);
    }

    for (name, mutate) in rejected {
        let previous = profile_config();
        let state = test_app_state(&previous, RecognitionStatus::Listening);
        let mut next = previous.clone();
        mutate(&mut next);

        let error = state.set_config(next).await.expect_err(name).to_string();
        assert!(
            error.contains("recognition must be stopped"),
            "{name}: {error}"
        );
        assert_eq!(state.get_config().await, previous, "{name}");
        remove_test_state(state);
    }
}

#[tokio::test]
async fn running_recognition_saves_each_profiles_live_vad_and_turn_parameters() {
    type ProfileMutation = fn(&mut SttProfileConfig);
    let changes: &[(&str, ProfileMutation)] = &[
        ("VAD threshold", |profile| {
            profile.segmentation.vad_threshold = 0.42;
        }),
        ("speech start duration", |profile| {
            profile.segmentation.segment_start_speech_ms = 192;
        }),
        ("interim silence", |profile| {
            profile.turn.interim_result_silence_ms = 640;
        }),
        ("turn silence", |profile| {
            profile.turn.check_silence_ms = 1280;
        }),
        ("Namo confidence", |profile| {
            profile.turn.namo_confidence_threshold = 0.65;
        }),
        ("Namo context", |profile| {
            profile.turn.namo_context_max_tokens = 128;
        }),
        ("final re-recognition", |profile| {
            profile.turn.rerecognize_full_on_complete = !profile.turn.rerecognize_full_on_complete;
        }),
        ("audio normalization", |profile| {
            profile.asr.normalize_input_audio = !profile.asr.normalize_input_audio;
        }),
    ];
    for status in [
        RecognitionStatus::Listening,
        RecognitionStatus::WaitingForClient,
        RecognitionStatus::Draining,
    ] {
        for index in 0..2 {
            let previous = profile_config();
            let state = test_app_state(&previous, status);
            let mut expected = previous;
            for (name, mutate) in changes {
                mutate(&mut expected.stt_profiles[index]);
                let saved = state
                    .set_config(expected.clone())
                    .await
                    .unwrap_or_else(|error| panic!("{status:?} profile {index} {name}: {error}"));
                expected = expected.normalized();
                assert_eq!(saved, expected, "{name}");
                assert_eq!(state.runtime_config_snapshot().unwrap(), expected, "{name}");
                assert_eq!(
                    ParapperConfig::load(&state.config_path).unwrap(),
                    expected,
                    "{name}"
                );
            }
            remove_test_state(state);
        }
    }
}

#[tokio::test]
async fn stopped_recognition_accepts_session_fixed_config_for_the_next_start() {
    let previous = ParapperConfig::default();
    let state = test_app_state(&previous, RecognitionStatus::Stopped);
    let mut next = previous;
    next.asr.model = AsrModel::NemoParakeetTdtCtc0_6BJa35000Int8;
    next.turn.detector = TurnDetector::Namo;

    let saved = state.set_config(next.clone()).await.unwrap();

    assert_eq!(saved, next.normalized());
    assert_eq!(state.get_config().await, saved);
    assert_eq!(state.runtime_config_snapshot().unwrap(), saved);
    remove_test_state(state);
}

#[test]
fn recognition_slot_rejects_desktop_and_websocket_double_ownership_symmetrically() {
    let cases = [
        (
            RecognitionSessionOwner::Desktop,
            RecognitionSessionOwner::WebSocket {
                session_id: "network".to_string(),
            },
        ),
        (
            RecognitionSessionOwner::WebSocket {
                session_id: "network".to_string(),
            },
            RecognitionSessionOwner::Desktop,
        ),
    ];

    for (first, second) in cases {
        let mut slot = RecognitionSessionSlot::default();
        slot.insert(first.clone(), 1_u8).unwrap();

        let active = slot.insert(second, 2_u8).unwrap_err();

        assert_eq!(active, first);
        assert_eq!(slot.owner(), Some(&first));
    }
}

#[test]
fn recognition_slot_releases_only_the_matching_owner() {
    let network = RecognitionSessionOwner::WebSocket {
        session_id: "network".to_string(),
    };
    let mut slot = RecognitionSessionSlot::default();
    slot.insert(network.clone(), 7_u8).unwrap();

    assert_eq!(slot.take(&RecognitionSessionOwner::Desktop), None);
    assert_eq!(slot.owner(), Some(&network));
    assert_eq!(slot.take(&network), Some(7));
    assert_eq!(slot.owner(), None);
}
