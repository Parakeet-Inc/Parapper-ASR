import type {
  AsrLanguage,
  AsrModel,
  NemotronContract,
  SpeechSourceKind,
  SttProfileDisplayColor,
} from "../config-state/types";

export type RecognitionStatus =
  | "idle"
  | "waiting_for_client"
  | "listening"
  | "draining"
  | "stopped"
  | "error";

export type AudioInputKind = "built_in" | "usb" | "bluetooth" | "headset";

export type AudioOutputKind =
  | "built_in_speaker"
  | "earpiece"
  | "usb"
  | "bluetooth"
  | "headset"
  | "hdmi"
  | "line";

export type AudioDeviceInfo = {
  id: string;
  host: string;
  display_name: string;
  input_kind?: AudioInputKind;
  input_address?: string;
  output_kind?: AudioOutputKind;
  output_address?: string;
  channels: number;
  sample_rate: number;
};

export type InputLevelEvent = {
  source_id?: string | null;
  pre_gain_level: number;
  post_gain_level: number;
};

export type VadStateEvent = {
  source_id?: string | null;
  state: "speech" | "silence";
  probability: number;
};

export type RecognizedTextEvent = {
  source_asr_model_export?: keyof NemotronContract["models"];
  id: string;
  source: RecognitionSourceMeta;
  is_final: boolean;
  update_mode: "append" | "replace";
  text: string;
  source_asr_model: AsrModel;
  source_asr_latency_ms?:
    | NemotronContract["latencies"][keyof NemotronContract["latencies"]]["milliseconds"]
    | null;
  source_language: AsrLanguage;
  detected_language: string | null;
  recognized_at_millis: number;
  audio_seconds: number;
  elapsed_millis: number;
  audio_frames: number;
  debug_asr_audio_sample_rate: number | null;
  debug_asr_audio_samples: number[] | null;
};

export type RecognitionSourceMeta = {
  identity: SourceIdentitySnapshot;
  turn_session_id: number;
  turn_id: number;
  turn_revision: number;
  output_sequence: number;
  segment_id: number;
  previous_segment_id: number | null;
};

export type SourceIdentitySnapshot = {
  source_id: string;
  speaker_label: string;
  capture_endpoint_id: string;
  channel_index: number | null;
  display_color?: SttProfileDisplayColor;
};

export type TranslationTextEvent = {
  id: string;
  source_recognition_id: string;
  source: RecognitionSourceMeta;
  source_asr_model: AsrModel;
  source_text: string;
  source_detected_language: string | null;
  target_lang: string;
  translated_text: string;
  is_final: boolean;
  update_mode: "append" | "replace";
  translated_at_millis: number;
  elapsed_millis: number;
  status: "success" | "failure";
  error: string | null;
};

export type SpeechRequestEvent = {
  id: string;
  source_event_id: string;
  source: RecognitionSourceMeta;
  source_kind: SpeechSourceKind;
  target_lang: string | null;
  elapsed_millis: number;
  status: "accepted" | "failure";
  error: string | null;
};

export type AsrMissingEvent = {
  kind: "asr" | "language_id" | "turn_detector";
  reason: string;
};

export type OscMuteStateEvent = {
  muted: boolean | null;
};

export type ConnectionStateEvent = {
  target: "neo" | "vrchat";
  found: boolean;
  detail: string | null;
};

export type ModelAssetStatus = {
  installed: boolean;
  preparing: boolean;
  path: string;
};

export type ModelStatus = {
  root_dir: string;
  vad: ModelAssetStatus;
  asr: ModelAssetStatus;
  japanese_morph: ModelAssetStatus | null;
  language_id: ModelAssetStatus | null;
  turn_detectors: ModelAssetStatus[];
  tts: ModelAssetStatus[];
  local_translation: ModelAssetStatus | null;
  noise_cancellation: ModelAssetStatus | null;
};

export type ModelDownloadProgress = {
  file_name: string;
  file_index: number;
  total_files: number;
  downloaded_bytes: number;
  total_bytes: number | null;
  progress: number;
  finished: boolean;
};

export type ErrorSeverity = "warning" | "fatal";

export type ParapperErrorType =
  | "AUDIO_INPUT"
  | "MICROPHONE_UNAVAILABLE"
  | "MICROPHONE_PERMISSION_DENIED"
  | "MICROPHONE_PERMISSION_SETTINGS"
  | "RESAMPLER"
  | "VAD"
  | "ASR"
  | "RECOGNITION_BUSY"
  | "MODEL_DOWNLOAD"
  | "NEO_HTTP"
  | "OSC_QUERY"
  | "FILE_SAVE"
  | "CONFIG"
  | "UNKNOWN";

export type ParapperErrorPayload = {
  errorType: ParapperErrorType;
  severity: ErrorSeverity;
  detail: string | null;
};
