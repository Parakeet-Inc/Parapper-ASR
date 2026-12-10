use anyhow::{Result, bail};
use parapper_models::asr::{AsrLanguage, AsrModel, contracts::NemotronContract};
use parapper_stt_engine::{SttEngineConfig, turn::TurnDetector};

pub(crate) fn recognition_config(
    use_morph: bool,
    show_interim: bool,
    rerecognize_full_on_complete: bool,
    nemotron_latency_ms: u32,
    [start, interim, completion]: [u32; 3],
) -> Result<SttEngineConfig> {
    if ![start, interim, completion]
        .into_iter()
        .all(|ms| (32..=30_000).contains(&ms))
    {
        bail!("invalid browser VAD timings");
    }
    let mut config = SttEngineConfig::default();
    config.asr.language = AsrLanguage::Japanese;
    config.asr.model = AsrModel::KanariaJaLocal;
    if nemotron_latency_ms != 0 {
        let contract =
            NemotronContract::japanese_fine_tuned(nemotron_latency_ms).ok_or_else(|| {
                anyhow::anyhow!("unsupported Nemotron latency: {nemotron_latency_ms} ms")
            })?;
        config.asr.interim_model = parapper_models::asr::AsrModelConfig::nemotron(
            contract.export.model(),
            contract.latency.milliseconds,
        );
    }
    config.asr.enabled_models = vec![config.asr.model];
    config
        .asr
        .enabled_models
        .extend(config.asr.interim_model.map(|selection| selection.model));
    config.turn.detector = if use_morph {
        TurnDetector::Morph
    } else {
        TurnDetector::Simple
    };
    config.turn.interim_result_enabled = show_interim;
    config.turn.rerecognize_full_on_complete = rerecognize_full_on_complete;
    config.segmentation.segment_start_speech_ms = start;
    config.turn.interim_result_silence_ms = interim;
    config.turn.check_silence_ms = completion;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_vad_settings_control_segmentation_and_suppress_streaming_interims() {
        for (use_morph, show_interim, latency) in
            [(true, true, 0), (false, true, 160), (true, false, 160)]
        {
            let config =
                recognition_config(use_morph, show_interim, true, latency, [128, 192, 640])
                    .unwrap();
            let vad = config.recognition_config();
            let detector = if use_morph {
                TurnDetector::Morph
            } else {
                TurnDetector::Simple
            };
            assert_eq!(config.turn.detector, detector);
            assert_eq!(vad.interim_result_enabled, show_interim);
            assert_eq!(vad.segment_start_speech_ms, 128);
            assert_eq!(vad.interim_result_silence_ms, 192);
            assert_eq!(vad.turn_check_silence_ms, 640);
            assert_eq!(
                vad.streaming_interim_asr_enabled,
                show_interim && latency != 0
            );
            assert_eq!(config.asr.model, AsrModel::KanariaJaLocal);
        }
    }
}
