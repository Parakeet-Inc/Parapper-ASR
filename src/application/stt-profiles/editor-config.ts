import { configWithAsrModel } from "../asr/asr-mode";
import type { AsrModel, ParapperConfig, SttProfileConfig } from "../types";

/** Adapts one nested STT profile to legacy editor components during migration. */
export const sttProfileEditorConfig = (
  config: ParapperConfig,
  profile: SttProfileConfig,
): ParapperConfig => ({
  ...config,
  input_device_host: profile.input.device_host,
  input_device_id: profile.input.device_id,
  input_device_name: profile.input.device_name,
  input_muted: profile.input.muted,
  noise_cancellation_enabled: profile.noise_cancellation.enabled,
  noise_cancellation_model: profile.noise_cancellation.model,
  noise_cancellation_target: profile.noise_cancellation.target,
  vad_threshold: profile.segmentation.vad_threshold,
  vad_interval_ms: profile.segmentation.vad_interval_ms,
  segment_start_speech_ms: profile.segmentation.segment_start_speech_ms,
  turn_detector: profile.turn.detector,
  interim_result_enabled: profile.turn.interim_result_enabled,
  interim_result_silence_ms: profile.turn.interim_result_silence_ms,
  turn_check_silence_ms: profile.turn.check_silence_ms,
  namo_turn_confidence_threshold: profile.turn.namo_confidence_threshold,
  namo_context_max_tokens: profile.turn.namo_context_max_tokens,
  turn_rerecognize_full_on_complete: profile.turn.rerecognize_full_on_complete,
  asr_language: profile.asr.language,
  asr_model: profile.asr.model,
  interim_asr_model: profile.asr.interim_model,
  asr_precision: profile.asr.precision,
  asr_num_threads: profile.asr.num_threads,
  asr_mode: profile.asr.mode,
  asr_hotwords_enabled: profile.asr.hotwords_enabled,
  asr_hotwords: profile.asr.hotwords,
  asr_normalize_input_audio: profile.asr.normalize_input_audio,
  multilingual_asr_enabled: profile.asr.multilingual_enabled,
  enabled_asr_models: profile.asr.enabled_models,
  asr_runtime_profiles: profile.asr.runtime_profiles,
});

export const updateSttProfileFromEditorField = <K extends keyof ParapperConfig>(
  profile: SttProfileConfig,
  key: K,
  value: ParapperConfig[K],
): SttProfileConfig => {
  switch (key) {
    case "noise_cancellation_enabled":
      return {
        ...profile,
        noise_cancellation: {
          ...profile.noise_cancellation,
          enabled: value as boolean,
        },
      };
    case "noise_cancellation_model":
      return {
        ...profile,
        noise_cancellation: {
          ...profile.noise_cancellation,
          model: value as SttProfileConfig["noise_cancellation"]["model"],
        },
      };
    case "noise_cancellation_target":
      return {
        ...profile,
        noise_cancellation: {
          ...profile.noise_cancellation,
          target: value as SttProfileConfig["noise_cancellation"]["target"],
        },
      };
    case "vad_threshold":
    case "vad_interval_ms":
    case "segment_start_speech_ms":
      return {
        ...profile,
        segmentation: {
          ...profile.segmentation,
          [key]: value,
        },
      } as SttProfileConfig;
    case "turn_detector":
    case "interim_result_enabled":
    case "interim_result_silence_ms":
    case "turn_check_silence_ms":
    case "namo_turn_confidence_threshold":
    case "namo_context_max_tokens":
    case "turn_rerecognize_full_on_complete": {
      const turnKey =
        key === "turn_check_silence_ms"
          ? "check_silence_ms"
          : key === "namo_turn_confidence_threshold"
            ? "namo_confidence_threshold"
            : key === "namo_context_max_tokens"
              ? "namo_context_max_tokens"
              : key === "turn_rerecognize_full_on_complete"
                ? "rerecognize_full_on_complete"
                : key === "turn_detector"
                  ? "detector"
                  : key;
      return {
        ...profile,
        turn: { ...profile.turn, [turnKey]: value },
      } as SttProfileConfig;
    }
    case "asr_language":
    case "asr_model":
    case "interim_asr_model":
    case "asr_precision":
    case "asr_num_threads":
    case "asr_mode":
    case "asr_hotwords_enabled":
    case "asr_hotwords":
    case "asr_normalize_input_audio":
    case "multilingual_asr_enabled":
    case "enabled_asr_models":
    case "asr_runtime_profiles": {
      const asrKey =
        key === "asr_language"
          ? "language"
          : key === "asr_model"
            ? "model"
            : key === "interim_asr_model"
              ? "interim_model"
              : key === "asr_precision"
                ? "precision"
                : key === "asr_num_threads"
                  ? "num_threads"
                  : key === "asr_normalize_input_audio"
                    ? "normalize_input_audio"
                    : key === "multilingual_asr_enabled"
                      ? "multilingual_enabled"
                      : key === "enabled_asr_models"
                        ? "enabled_models"
                        : key === "asr_runtime_profiles"
                          ? "runtime_profiles"
                          : key.replace("asr_", "");
      return {
        ...profile,
        asr: { ...profile.asr, [asrKey]: value },
      } as SttProfileConfig;
    }
    default:
      return profile;
  }
};

export const sttProfileWithAsrModel = (
  profile: SttProfileConfig,
  model: AsrModel,
): SttProfileConfig => {
  const selected = configWithAsrModel(
    {
      asr_language: profile.asr.language,
      asr_model: profile.asr.model,
      asr_precision: profile.asr.precision,
      asr_mode: profile.asr.mode,
    },
    model,
  );
  return {
    ...profile,
    asr: {
      ...profile.asr,
      language: selected.asr_language,
      model: selected.asr_model,
      precision: selected.asr_precision,
      mode: selected.asr_mode,
    },
  };
};
