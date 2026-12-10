import type { NemotronLatencyMs } from "../../../../application/asr/nemotron";
import type {
  ParapperConfig,
  RecognizedTextEvent,
} from "../../../../application/types";
import type { BrowserTranscript } from "../../asr/kanaria";
import type { FeatureWindow } from "../../asr/nemotron";
import type { BrowserModelId } from "../../model-assets/model-catalog";
import type { ModelBundle } from "../../model-assets/model-store";
import type { RecognitionRuntime } from "../../model-assets/runtime-download";
import type { PreparedOrtRuntime } from "../load-ort";

export type BrowserModels = {
  final: ModelBundle;
  interim?: ModelBundle;
};

export type BrowserRecognitionSettings = Pick<
  ParapperConfig,
  | "segment_start_speech_ms"
  | "interim_result_silence_ms"
  | "turn_check_silence_ms"
  | "noise_cancellation_enabled"
  | "noise_cancellation_target"
  | "interim_result_enabled"
  | "turn_rerecognize_full_on_complete"
  | "asr_mode"
  | "asr_hotwords_enabled"
  | "asr_hotwords"
> & { nemotronLatency: NemotronLatencyMs; turn_detector: "simple" | "morph" };

export type WorkerCommand =
  | {
      type: "initialize";
      runtimeBase: string;
      models: BrowserModels;
      settings: BrowserRecognitionSettings;
      runtime: RecognitionRuntime;
      session: number;
    }
  | { type: "audio"; samples: Float32Array }
  | { type: "flush" };

export type AsrCommand =
  | {
      type: "initialize";
      runtimeBase: string;
      models: BrowserModels;
      settings: BrowserRecognitionSettings;
      ort: PreparedOrtRuntime;
      core: Blob;
    }
  | {
      type: "validate";
      runtimeBase: string;
      modelId: BrowserModelId;
      bundle: ModelBundle;
      ort: PreparedOrtRuntime;
      core: Blob;
    }
  | { type: "transcribe"; features: FeatureWindow }
  | { type: "stream"; streamId: number; window?: FeatureWindow };

export type AsrReply = {
  transcript: BrowserTranscript;
  elapsedMs: number;
};

export type WorkerResult = Pick<
  RecognizedTextEvent,
  | "text"
  | "is_final"
  | "source"
  | "source_asr_model"
  | "source_asr_latency_ms"
  | "source_language"
  | "detected_language"
  | "source_asr_model_export"
  | "elapsed_millis"
  | "audio_frames"
>;

export type WorkerNotification =
  | { type: "result"; result: WorkerResult }
  | { type: "vad"; probability: number }
  | { type: "asrError"; detail: string }
  | { type: "fatal"; detail: string };
