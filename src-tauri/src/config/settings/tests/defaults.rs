use super::*;

#[test]
fn default_config_uses_morph_without_requiring_namo_models() {
    let config = ParapperConfig::default().normalized();
    assert_eq!(config.turn.detector, TurnDetector::Morph);
    assert!(config.requires_japanese_morph_analyzer());
    assert_eq!(
        config.required_namo_turn_detector_languages(),
        Vec::<AsrLanguage>::new()
    );
}

#[test]
fn default_config_uses_desktop_audio_without_opening_an_external_listener() {
    let config = ParapperConfig::default();

    assert_eq!(config.input.source_kind, InputSourceKind::DesktopAudio);
    assert!(!config.streaming_recognition.enabled);
    assert_eq!(
        config
            .streaming_recognition
            .validated_bind_addr()
            .expect("loopback defaults should be valid")
            .to_string(),
        "127.0.0.1:18082"
    );
}

#[test]
fn lan_streaming_recognition_bind_requires_an_explicit_api_key() {
    let mut config = ParapperConfig::default().streaming_recognition;
    config.bind_address = "0.0.0.0".to_string();
    assert!(config.validated_bind_addr().is_err());
    config.api_key = Some("   ".to_string());
    assert!(config.validated_bind_addr().is_err());

    config.api_key = Some("secret".to_string());
    assert_eq!(
        config
            .validated_bind_addr()
            .expect("LAN bind with an API key should be valid")
            .to_string(),
        "0.0.0.0:18082"
    );
}

#[test]
fn default_config_uses_neo_http_port() {
    assert_eq!(ParapperConfig::default().neo.http_port, 15520);
}

#[test]
fn default_config_does_not_require_neo_for_normal_use() {
    assert!(!ParapperConfig::default().neo.http_enabled);
}

#[test]
fn default_config_sends_interim_text_to_neo() {
    assert_eq!(
        ParapperConfig::default().neo.send_timing,
        NeoSendTiming::Interim
    );
}

#[test]
fn default_config_has_ul_unas_noise_cancellation_available_but_disabled() {
    let config = ParapperConfig::default();

    assert!(!config.noise_cancellation.enabled);
    assert_eq!(
        config.noise_cancellation.model,
        NoiseCancellationModel::UlUnas
    );
    assert_eq!(
        config.noise_cancellation.target,
        NoiseCancellationTarget::VadOnly
    );
}
