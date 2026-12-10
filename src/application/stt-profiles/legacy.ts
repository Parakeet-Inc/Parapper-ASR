import { asrModelOption } from "../asr/model-options";
import { normalizeInputGainDb } from "../config-state/input-gain";
import type {
  AsrLanguage,
  ParapperConfig,
  RecognitionSourceConfig,
  SttProfileConfig,
  SttProfileDisplayColor,
} from "../types";

export const DEFAULT_STT_PROFILE_ID = "stt-profile-1";
export const DEFAULT_STT_PROFILE_DISPLAY_COLOR: SttProfileDisplayColor =
  "green";

const sttProfileAsrFromLegacy = (
  config: ParapperConfig,
  model = config.asr_model,
  interimModel = config.interim_asr_model,
  language: AsrLanguage = config.asr_language,
): SttProfileConfig["asr"] => ({
  language,
  model,
  interim_model: interimModel,
  precision: config.asr_precision,
  num_threads: config.asr_num_threads,
  mode: config.asr_mode,
  hotwords_enabled: config.asr_hotwords_enabled,
  hotwords: config.asr_hotwords,
  normalize_input_audio: config.asr_normalize_input_audio,
  multilingual_enabled: config.multilingual_asr_enabled,
  enabled_models: config.enabled_asr_models,
  // Runtime routing is flattened into the profile's model fields. Nested
  // runtime profiles are not accepted by the profile schema.
  runtime_profiles: [],
});

const sttProfileBaseFromLegacy = (
  config: ParapperConfig,
): Pick<SttProfileConfig, "noise_cancellation" | "segmentation" | "turn"> => ({
  noise_cancellation: {
    enabled: config.noise_cancellation_enabled,
    model: config.noise_cancellation_model,
    target: config.noise_cancellation_target,
  },
  segmentation: {
    vad_threshold: config.vad_threshold,
    vad_interval_ms: config.vad_interval_ms,
    segment_start_speech_ms: config.segment_start_speech_ms,
  },
  turn: {
    detector: config.turn_detector,
    interim_result_enabled: config.interim_result_enabled,
    interim_result_silence_ms: config.interim_result_silence_ms,
    check_silence_ms: config.turn_check_silence_ms,
    namo_confidence_threshold: config.namo_turn_confidence_threshold,
    namo_context_max_tokens: config.namo_context_max_tokens,
    rerecognize_full_on_complete: config.turn_rerecognize_full_on_complete,
  },
});

export const virtualSttProfileFromLegacy = (
  config: ParapperConfig,
): SttProfileConfig => ({
  id: DEFAULT_STT_PROFILE_ID,
  name: DEFAULT_STT_PROFILE_ID,
  enabled: true,
  neo_http_enabled: true,
  developer_http_enabled: true,
  display_color: DEFAULT_STT_PROFILE_DISPLAY_COLOR,
  input: {
    device_host: config.input_device_host,
    device_id: config.input_device_id,
    device_name: config.input_device_name,
    channel_index: 0,
    volume_db: normalizeInputGainDb(config.input_volume_db),
    muted: config.input_muted ?? false,
  },
  ...sttProfileBaseFromLegacy(config),
  asr: sttProfileAsrFromLegacy(config),
  delivery_profile_id: null,
});

const asrModelConfigForRuntime = (
  config: ParapperConfig,
  runtimeId: string | null | undefined,
) => {
  const runtime = config.asr_runtime_profiles?.find(
    ({ id }) => id === runtimeId,
  );
  if (!runtime) return undefined;
  const { id: _id, ...modelConfig } = runtime;
  return modelConfig;
};

const virtualSttProfileFromRecognitionSource = (
  config: ParapperConfig,
  source: RecognitionSourceConfig,
): SttProfileConfig => {
  const completionModel =
    asrModelConfigForRuntime(
      config,
      source.asr_route_policy?.completion_runtime_id,
    )?.model ?? config.asr_model;
  const interimModel = source.asr_route_policy
    ? (asrModelConfigForRuntime(
        config,
        source.asr_route_policy.interim_runtime_id,
      ) ?? null)
    : config.interim_asr_model;

  return {
    id: source.source_id,
    name: source.speaker_label,
    enabled: true,
    neo_http_enabled: true,
    developer_http_enabled: true,
    display_color: DEFAULT_STT_PROFILE_DISPLAY_COLOR,
    input: {
      device_host: config.capture_endpoint?.device_host ?? null,
      device_id: config.capture_endpoint?.device_id ?? null,
      device_name: config.capture_endpoint?.device_name ?? null,
      channel_index: source.channel_index,
      volume_db: normalizeInputGainDb(config.input_volume_db),
      muted: config.input_muted ?? false,
    },
    ...sttProfileBaseFromLegacy(config),
    asr: sttProfileAsrFromLegacy(
      config,
      completionModel,
      interimModel,
      asrModelOption(completionModel).language,
    ),
    delivery_profile_id: source.delivery_profile_id ?? null,
  };
};

export const effectiveSttProfiles = (config: ParapperConfig) => {
  if (config.stt_profiles?.length) return config.stt_profiles;
  if (config.capture_endpoint && config.recognition_sources?.length) {
    return config.recognition_sources.map((source) =>
      virtualSttProfileFromRecognitionSource(config, source),
    );
  }
  return [virtualSttProfileFromLegacy(config)];
};

export const materializeSttProfiles = (
  config: ParapperConfig,
  profiles = effectiveSttProfiles(config),
): ParapperConfig => ({
  ...config,
  input_source_kind: "desktop_audio",
  capture_endpoint: null,
  recognition_sources: [],
  asr_runtime_profiles: [],
  stt_profiles: [...profiles],
});
