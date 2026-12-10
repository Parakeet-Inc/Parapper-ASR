import { frontendPreviewEvents } from "../../application/app-state/fixtures";
import { defaultFrontendConfig } from "../../application/default-frontend-config";
import type {
  FrontendCapabilities,
  FrontendEvent,
  FrontendServices,
} from "../../application/frontend-services";
import type {
  ConfigPreset,
  ModelStatus,
  RecognitionStatus,
} from "../../application/types";

const unsupported = (capability: string): never => {
  throw new Error(`${capability} is not available in the web preview`);
};

const installedAsset = (path: string) => ({
  installed: true,
  preparing: false,
  path,
});

const previewModelStatus: ModelStatus = {
  root_dir: "memory://models",
  vad: installedAsset("memory://models/vad"),
  asr: installedAsset("memory://models/asr"),
  japanese_morph: null,
  language_id: null,
  turn_detectors: [],
  tts: [],
  local_translation: null,
  noise_cancellation: null,
};

export const memoryCapabilities: FrontendCapabilities = {
  localAudioDevices: false,
  outputAudioDevices: false,
  modelManagement: false,
  systemAudioPermission: false,
  externalConnectionProbe: false,
  fileExport: false,
  recognitionControl: true,
  speechControl: false,
  localTranslationServer: false,
};

export const createMemoryFrontendServices = (): FrontendServices => {
  let config = structuredClone(defaultFrontendConfig);
  let status: RecognitionStatus = "idle";
  let presets: ConfigPreset[] = [];
  const listeners = new Set<(event: FrontendEvent) => void>();
  let audioContext: AudioContext | null = null;
  let audioSource: AudioBufferSourceNode | null = null;
  const emit = (event: FrontendEvent) =>
    listeners.forEach((listener) => listener(event));

  return {
    config: {
      load: async () => structuredClone(config),
      save: async (nextConfig) => {
        config = structuredClone(nextConfig);
        return structuredClone(config);
      },
      reset: async () => {
        config = structuredClone(defaultFrontendConfig);
        return structuredClone(config);
      },
    },
    recognition: {
      status: async () => status,
      start: async () => {
        status = "listening";
        emit({ type: "recognitionStatusChanged", payload: status });
        frontendPreviewEvents
          .filter((event) => event.type !== "recognitionStatusChanged")
          .forEach(emit);
        return status;
      },
      stop: async () => {
        status = "stopped";
        emit({ type: "recognitionStatusChanged", payload: status });
        return status;
      },
    },
    events: {
      subscribe: async (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    },
    models: {
      status: async () => structuredClone(previewModelStatus),
      hasAnyInstalled: async () => true,
      download: async () => unsupported("model management"),
      downloadLocalTranslation: async () => unsupported("model management"),
      isLocalTranslationInstalled: async () => false,
    },
    audioDevices: {
      inputDevices: async () => [],
      outputDevices: async () => [],
      requestLoopbackPermission: async () =>
        unsupported("system audio permission"),
      openLoopbackPermissionSettings: async () =>
        unsupported("system audio permission"),
    },
    presets: {
      list: async () => structuredClone(presets),
      save: async (name, presetConfig) => {
        presets = [
          ...presets.filter((preset) => preset.name !== name),
          {
            name,
            built_in: false,
            config: structuredClone(presetConfig),
          },
        ];
        return structuredClone(presets);
      },
      delete: async (name) => {
        presets = presets.filter((preset) => preset.name !== name);
        return structuredClone(presets);
      },
    },
    connections: {
      checkNeo: async () => unsupported("external connection probe"),
      checkVrchat: async () => unsupported("external connection probe"),
      findNeoPort: async () => unsupported("external connection probe"),
      findYncPluginPort: async () => unsupported("external connection probe"),
      fetchNeoVoices: async () => unsupported("external connection probe"),
    },
    speech: {
      stop: async () => unsupported("speech control"),
    },
    hotwordReadings: {
      suggest: async () => unsupported("hotword reading autofill"),
    },
    translationServer: {
      status: async () => ({ state: "stopped", port: null, error: null }),
      start: async () => unsupported("local translation server"),
      stop: async () => unsupported("local translation server"),
    },
    system: {
      saveRecognitionCsv: async () => unsupported("file export"),
      saveAsrInputWav: async () => unsupported("file export"),
      openExternalUrl: async (url) => {
        window.open(url, "_blank", "noopener,noreferrer");
      },
      playAudio: async (samples, sampleRate) => {
        audioContext ??= new AudioContext();
        if (audioContext.state === "suspended") {
          await audioContext.resume();
        }
        audioSource?.stop();
        const buffer = audioContext.createBuffer(1, samples.length, sampleRate);
        buffer.copyToChannel(Float32Array.from(samples), 0);
        const source = audioContext.createBufferSource();
        source.buffer = buffer;
        source.connect(audioContext.destination);
        source.start();
        audioSource = source;
      },
      loadRustLicenses: async () => {
        const response = await fetch("/licenses/rust.json");
        if (!response.ok) {
          throw new Error(`Failed to load Rust licenses: ${response.status}`);
        }
        return response.json();
      },
    },
  };
};
