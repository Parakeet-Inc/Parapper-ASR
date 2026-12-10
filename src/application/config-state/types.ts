import type { modelContracts } from "../../lib/model-contracts.generated";

export type NemotronContract = typeof modelContracts.nemotron;
type NemotronModel =
  NemotronContract["models"][keyof NemotronContract["models"]]["model"];

export type AsrModelConfig =
  | {
      model: NemotronModel;
      params: {
        latency_ms: NemotronContract["latencies"][keyof NemotronContract["latencies"]]["milliseconds"];
      };
    }
  | { model: Exclude<AsrModel, NemotronModel>; params?: never };

export type AsrPrecision = "int8" | "int8_float32" | "float32";
export type AsrMode = "fast" | "accurate";
export type AsrLanguage =
  | "japanese"
  | "english"
  | "european_multilingual"
  | "multilingual";
export type TurnDetector = "simple" | "morph" | "namo";
export type NoiseCancellationModel = "ul_unas";
export type NoiseCancellationTarget = "vad_only" | "vad_and_asr";
/**
 * A deliberately small, persisted palette for marking the source of a
 * recognition result. Keep this in sync with Rust's SttProfileDisplayColor.
 */
export type SttProfileDisplayColor =
  | "green"
  | "blue"
  | "violet"
  | "red"
  | "orange"
  | "yellow"
  | "white";
export type LanChildProfile = {
  name: string;
  color: SttProfileDisplayColor;
};
export type NeoSendTiming = "interim" | "final";
export type DeveloperConnectionMode = "http" | "web_socket";
export type SpeechSourceKind = "recognition" | "translation";
export type SpeechBackend = "ync" | "local_tts";
export type TranslationBackend = "ync" | "local";
export type LocalTranslationModel = "lfm2_q4" | "cat_translate_0_8b_q4_k_quant";
export type TranslationLanguage = "en" | "ja";
export type LocalTtsVoice =
  | "supertonic_2_onnx"
  | "supertonic_3_onnx"
  | "supertonic_3_onnx_quantized";
export type AsrModel =
  | "reazonspeech_k2_v2"
  | "kanaria_ja_local"
  | "nemo_parakeet_tdt_ctc_0_6b_ja_35000_int8"
  | "nemo_parakeet_tdt_0_6b_v2_int8"
  | "nemo_parakeet_tdt_0_6b_v3_int8"
  | NemotronModel;

/** A surface form and optional pronunciation hints used by ASR hotword biasing. */
export type AsrHotword = {
  surface: string;
  readings: string[];
  score: number | null;
};

export type InputSourceKind = "desktop_audio" | "web_socket";
export type StreamingRecognitionOutputMode =
  | "web_socket_only"
  | "web_socket_and_desktop";

export type CaptureEndpointConfig = {
  id: string;
  device_host: string;
  device_id: string;
  device_name: string | null;
};

export type RecognitionSourceConfig = {
  source_id: string;
  speaker_label: string;
  capture_endpoint_id: string;
  channel_index: number;
  asr_route_policy?: AsrRoutePolicyConfig | null;
  delivery_profile_id?: string | null;
};

export type SttProfileInputConfig = {
  kind?: "desktop_audio" | "lan_caption";
  device_host: string | null;
  device_id: string | null;
  device_name: string | null;
  channel_index: number;
  volume_db: number;
  muted: boolean;
};

export type SttProfileNoiseCancellationConfig = {
  enabled: boolean;
  model: NoiseCancellationModel;
  target: NoiseCancellationTarget;
};

export type SttProfileSegmentationConfig = {
  vad_threshold: number;
  vad_interval_ms: number;
  segment_start_speech_ms: number;
};

export type SttProfileTurnConfig = {
  detector: TurnDetector;
  interim_result_enabled: boolean;
  interim_result_silence_ms: number;
  check_silence_ms: number;
  namo_confidence_threshold: number;
  namo_context_max_tokens: number;
  rerecognize_full_on_complete: boolean;
};

export type SttProfileAsrConfig = {
  language: AsrLanguage;
  model: AsrModel;
  interim_model: AsrModelConfig | null;
  precision: AsrPrecision;
  num_threads: number;
  mode: AsrMode;
  hotwords_enabled: boolean;
  hotwords: AsrHotword[];
  normalize_input_audio: boolean;
  multilingual_enabled: boolean;
  enabled_models: AsrModel[];
  runtime_profiles: AsrRuntimeProfileConfig[];
};

export type SttProfileConfig = {
  id: string;
  name: string;
  enabled: boolean;
  neo_http_enabled: boolean;
  developer_http_enabled: boolean;
  display_color: SttProfileDisplayColor;
  input: SttProfileInputConfig;
  noise_cancellation: SttProfileNoiseCancellationConfig;
  segmentation: SttProfileSegmentationConfig;
  turn: SttProfileTurnConfig;
  asr: SttProfileAsrConfig;
  delivery_profile_id: string | null;
};

export type DeliveryProfileConfig = {
  id: string;
  gui_enabled: boolean;
  translation_mapping_ids: string[];
  speech_mapping_ids: string[];
  http_profile_ids: string[];
  neo_text_enabled: boolean;
};

export type HttpPayloadFormat = "text_event_v1";
export type HttpArtifactKind = "recognition" | "translation";

export type HttpDeliveryProfileConfig = {
  id: string;
  url: string;
  payload_format: HttpPayloadFormat;
  artifact_kinds: HttpArtifactKind[];
  send_timing: NeoSendTiming;
};

export type AsrRuntimeProfileConfig = { id: string } & AsrModelConfig;

export type AsrRoutePolicyConfig = {
  interim_runtime_id?: string | null;
  completion_runtime_id: string;
};

export type ParapperConfig = {
  neo_http_enabled: boolean;
  neo_http_port: number;
  input_source_kind: InputSourceKind;
  input_device_id: string | null;
  input_device_host: string | null;
  input_device_name: string | null;
  input_volume_db: number;
  input_muted?: boolean;
  capture_endpoint?: CaptureEndpointConfig | null;
  recognition_sources?: RecognitionSourceConfig[];
  stt_profiles?: SttProfileConfig[];
  delivery_profiles?: DeliveryProfileConfig[];
  http_delivery_profiles?: HttpDeliveryProfileConfig[];
  asr_language: AsrLanguage;
  asr_model: AsrModel;
  interim_asr_model: AsrModelConfig | null;
  asr_precision: AsrPrecision;
  asr_num_threads: number;
  asr_mode: AsrMode;
  asr_hotwords_enabled: boolean;
  asr_hotwords: AsrHotword[];
  asr_normalize_input_audio: boolean;
  multilingual_asr_enabled: boolean;
  enabled_asr_models: AsrModel[];
  asr_runtime_profiles?: AsrRuntimeProfileConfig[];
  translation_enabled: boolean;
  ync_plugin_port: number;
  translation_local_server_port: number;
  translation_local_server_model: LocalTranslationModel;
  translation_send_timing: NeoSendTiming;
  translation_mappings: TranslationMapping[];
  speech_mappings: SpeechMapping[];
  model_dir: string | null;
  vad_threshold: number;
  vad_interval_ms: number;
  segment_start_speech_ms: number;
  turn_detector: TurnDetector;
  interim_result_enabled: boolean;
  interim_result_silence_ms: number;
  turn_check_silence_ms: number;
  namo_turn_confidence_threshold: number;
  namo_context_max_tokens: number;
  turn_rerecognize_full_on_complete: boolean;
  noise_cancellation_enabled: boolean;
  noise_cancellation_model: NoiseCancellationModel;
  noise_cancellation_target: NoiseCancellationTarget;
  vrc_osc_micmute: boolean;
  streaming_recognition_enabled: boolean;
  developer_connection_mode: DeveloperConnectionMode;
  developer_http_url: string;
  streaming_recognition_bind_address: string;
  streaming_recognition_port: number;
  streaming_recognition_api_key: string | null;
  streaming_recognition_output_mode: StreamingRecognitionOutputMode;
  debug_asr_audio_playback: boolean;
  recognition_log_limit: number | null;
  debug_audio_log_limit: number | null;
};

export type TranslationHttpListenerStatus = {
  state: "stopped" | "starting" | "running" | "stopping" | "error";
  port: number | null;
  error: string | null;
};

export type ConfigPreset = {
  name: string;
  built_in: boolean;
  config: ParapperConfig;
};

export type MappingInput =
  | { kind: "unassigned" }
  | { kind: "all" }
  | { kind: "profile"; id: string };

export type TranslationMapping = {
  id: string;
  input_source: MappingInput;
  backend: TranslationBackend;
  local_model: LocalTranslationModel;
  source_lang: TranslationLanguage;
  target_lang: TranslationLanguage;
};

export type SpeechMapping = {
  id: string;
  input_source: MappingInput;
  source_lang?: string | null;
  source_kind: SpeechSourceKind;
  target_lang: string | null;
  backend: SpeechBackend;
  talker: string;
  local_tts_voice: LocalTtsVoice | null;
  local_tts_language: string | null;
  local_tts_speaker_id: number | null;
  output_device_id: string | null;
  output_device_host: string | null;
  output_device_name: string | null;
  muted: boolean;
  volume: number;
};
