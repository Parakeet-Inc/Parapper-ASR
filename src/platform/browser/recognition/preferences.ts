import type { BrowserRecognitionSettings } from "./workers/worker-protocol";
import {
  hasInvalidHotwords,
  sanitizeHotwords,
} from "../../../application/asr/asr-hotwords";
import {
  nemotronDefaultLatency,
  nemotronLatencies,
  nemotronModelConfig,
} from "../../../application/asr/nemotron";
import { defaultFrontendConfig } from "../../../application/default-frontend-config";
import type { AsrHotword, ParapperConfig } from "../../../application/types";
import { readLocalPreference } from "../../local-preferences";
import type { BrowserMode } from "../model-assets/model-catalog";

const browserRecognitionDefaults = {
  noise_cancellation_enabled: true,
  noise_cancellation_target: "vad_only",
  turn_detector: "morph",
  interim_result_enabled: true,
  turn_rerecognize_full_on_complete: true,
  vad_interval_ms: 32,
  segment_start_speech_ms: 96,
  interim_result_silence_ms: 96,
  turn_check_silence_ms: 320,
} as const;

export const defaults: ParapperConfig = {
  ...defaultFrontendConfig,
  input_source_kind: "desktop_audio",
  asr_model: "kanaria_ja_local",
  asr_precision: "int8",
  enabled_asr_models: ["kanaria_ja_local"],
  streaming_recognition_enabled: false,
  ...browserRecognitionDefaults,
};

export const preferencesKey = "parapper-browser-recognition-settings";
export const defaultPreferences = {
  segment_start_speech_ms: browserRecognitionDefaults.segment_start_speech_ms,
  interim_result_silence_ms:
    browserRecognitionDefaults.interim_result_silence_ms,
  turn_check_silence_ms: browserRecognitionDefaults.turn_check_silence_ms,
  noise_cancellation_enabled:
    browserRecognitionDefaults.noise_cancellation_enabled,
  noise_cancellation_target:
    browserRecognitionDefaults.noise_cancellation_target,
  turn_detector: "morph",
  interim_result_enabled: true,
  turn_rerecognize_full_on_complete:
    browserRecognitionDefaults.turn_rerecognize_full_on_complete,
  asr_mode: "fast",
  asr_hotwords_enabled: false,
  asr_hotwords: [],
  nemotronLatency: nemotronDefaultLatency,
} satisfies BrowserRecognitionSettings;

function isHotword(value: unknown): value is AsrHotword {
  if (!value || typeof value !== "object") return false;
  const entry = value as Partial<AsrHotword>;
  return (
    typeof entry.surface === "string" &&
    Array.isArray(entry.readings) &&
    entry.readings.every((reading) => typeof reading === "string") &&
    (entry.score === null || typeof entry.score === "number")
  );
}

export function normalizePreferences(
  candidate: Record<string, unknown>,
): BrowserRecognitionSettings {
  const milliseconds = (value: unknown, fallback: number) =>
    typeof value === "number" && Number.isInteger(value)
      ? Math.max(32, Math.min(30_000, value))
      : fallback;
  const latency = candidate.nemotronLatency;
  const entries = Array.isArray(candidate.asr_hotwords)
    ? candidate.asr_hotwords.filter(isHotword)
    : [];
  return {
    segment_start_speech_ms: milliseconds(
      candidate.segment_start_speech_ms,
      defaultPreferences.segment_start_speech_ms,
    ),
    interim_result_silence_ms: milliseconds(
      candidate.interim_result_silence_ms,
      defaultPreferences.interim_result_silence_ms,
    ),
    turn_check_silence_ms: milliseconds(
      candidate.turn_check_silence_ms,
      defaultPreferences.turn_check_silence_ms,
    ),
    noise_cancellation_enabled: candidate.noise_cancellation_enabled !== false,
    noise_cancellation_target:
      candidate.noise_cancellation_target === "vad_and_asr"
        ? "vad_and_asr"
        : defaultPreferences.noise_cancellation_target,
    turn_detector: candidate.turn_detector === "simple" ? "simple" : "morph",
    interim_result_enabled: candidate.interim_result_enabled !== false,
    turn_rerecognize_full_on_complete:
      candidate.turn_rerecognize_full_on_complete !== false,
    asr_mode: candidate.asr_mode === "accurate" ? "accurate" : "fast",
    asr_hotwords_enabled: candidate.asr_hotwords_enabled === true,
    asr_hotwords: hasInvalidHotwords(entries) ? [] : sanitizeHotwords(entries),
    nemotronLatency:
      nemotronLatencies.find((entry) => entry === latency) ??
      defaultPreferences.nemotronLatency,
  };
}

export function loadPreferences() {
  try {
    const saved: unknown = JSON.parse(
      readLocalPreference(preferencesKey) ?? "null",
    );
    if (saved && typeof saved === "object")
      return normalizePreferences(saved as Record<string, unknown>);
  } catch {
    // An unavailable or invalid local preference store still allows recognition.
  }
  return defaultPreferences;
}

export function configForMode(
  mode: BrowserMode,
  { nemotronLatency, ...preferences }: BrowserRecognitionSettings,
): ParapperConfig {
  const asr_model = "kanaria_ja_local";
  const interim_asr_model = mode.interim
    ? nemotronModelConfig("japaneseFineTuned", nemotronLatency)
    : null;
  return {
    ...defaults,
    ...preferences,
    asr_language: "japanese",
    asr_model,
    interim_asr_model,
    enabled_asr_models: interim_asr_model
      ? [asr_model, interim_asr_model.model]
      : [asr_model],
  };
}
