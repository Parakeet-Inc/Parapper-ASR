import { browserLayout } from "./browser-layout";
import {
  browserModes,
  downloadsForMode,
  downloadSize,
  modelCatalog,
} from "./model-assets/model-catalog";
import type { BrowserMode, BrowserModelId } from "./model-assets/model-catalog";
import { downloadBrowserModel } from "./model-assets/model-download";
import { openModelStore, runtimePrefix } from "./model-assets/model-store";
import {
  downloadRuntimeBundle,
  runtimeDownload,
} from "./model-assets/runtime-download";
import type { RuntimeBundle } from "./model-assets/runtime-download";
import {
  configForMode,
  defaultPreferences,
  defaults,
  loadPreferences,
  normalizePreferences,
  preferencesKey,
} from "./recognition/preferences";
import {
  BrowserRecognition,
  runtimeUrl,
  validateModel,
} from "./recognition/runtime";
import { nemotronLatencyForConfig } from "../../application/asr/nemotron";
import {
  inputGainDbToLinear,
  normalizeInputGainDb,
} from "../../application/config-state/input-gain";
import type { DeviceIdentity } from "../../application/device-layout";
import type {
  BrowserModelDownloadProgress,
  BrowserModelService,
  FrontendCapabilities,
  FrontendEvent,
  FrontendServices,
} from "../../application/frontend-services";
import { effectiveSttProfiles } from "../../application/stt-profiles/stt-profiles";
import type {
  ModelStatus,
  ParapperConfig,
  RecognizedTextEvent,
} from "../../application/types";
import { readLocalPreference, saveLocalPreference } from "../local-preferences";

const unsupported = async (): Promise<never> => {
  throw new Error("This feature is unavailable in the browser version");
};

export const browserCapabilities = (
  device: DeviceIdentity = navigator,
  url?: URL,
): FrontendCapabilities => ({
  browser: true,
  mobile: browserLayout(device, url) === "mobile",
  localAudioDevices: false,
  outputAudioDevices: false,
  modelManagement: true,
  recognitionControl: true,
  systemAudioPermission: false,
  externalConnectionProbe: false,
  fileExport: false,
  speechControl: false,
  localTranslationServer: false,
});

export function createBrowserFrontendServices(
  forwardCaption?: (caption: RecognizedTextEvent) => void,
): FrontendServices {
  const modeKey = "parapper-browser-recognition-mode";
  let mode =
    browserModes.find((entry) => entry.id === readLocalPreference(modeKey)) ??
    browserModes[0];
  let preferences = loadPreferences();
  let config = configForMode(mode, preferences);
  let preparing = false;
  let storePromise: ReturnType<typeof openModelStore> | undefined;
  const store = () =>
    (storePromise ??= openModelStore().catch((error: unknown) => {
      storePromise = undefined;
      throw error;
    }));
  let runtimePromise: ReturnType<typeof runtimeDownload> | undefined;
  const runtimePlan = () =>
    (runtimePromise ??= runtimeDownload(runtimeUrl().href).catch(
      (error: unknown) => {
        runtimePromise = undefined;
        throw error;
      },
    ));
  const runtimeStorageKey = (key: string) => runtimePrefix + key;
  const key = (id: BrowserModelId) => {
    const { cachePrefix, url } = modelCatalog[id];
    return cachePrefix + url;
  };
  const modelKeys = downloadsForMode(browserModes[1]);
  const loadBundle = async (id: BrowserModelId) =>
    (await store()).load(key(id));
  const installed = async () => {
    const storage = await store();
    const found = new Set<BrowserModelId>();
    for (const id of modelKeys) {
      if (await storage.has(key(id))) {
        found.add(id);
      }
    }
    return found;
  };
  const listeners = new Set<(event: FrontendEvent) => void>();
  const recognition = new BrowserRecognition((event) => {
    listeners.forEach((listener) => listener(event));
    if (event.type === "recognizedTextReceived")
      forwardCaption?.(event.payload);
  });
  const gain = () => {
    const { muted, volume_db } = effectiveSttProfiles(config)[0].input;
    return muted ? 0 : inputGainDbToLinear(volume_db);
  };
  const saveConfig = async (
    candidate: ParapperConfig,
    nemotronLatency = nemotronLatencyForConfig(candidate.interim_asr_model) ??
      preferences.nemotronLatency,
  ) => {
    const nextPreferences = normalizePreferences({
      ...candidate,
      nemotronLatency,
    });
    saveLocalPreference(preferencesKey, JSON.stringify(nextPreferences));
    preferences = nextPreferences;
    const modeDefaults = configForMode(mode, preferences);
    const profile = effectiveSttProfiles(modeDefaults)[0];
    const input = effectiveSttProfiles(candidate)[0].input;
    const volume = normalizeInputGainDb(input.volume_db);
    config = {
      ...modeDefaults,
      stt_profiles: [
        {
          ...profile,
          input: {
            ...profile.input,
            muted: input.muted === true,
            volume_db: volume,
          },
        },
      ],
    };
    recognition.setGain(gain());
    return structuredClone(config);
  };
  const modelStatusFor = (
    runtimeInstalled: boolean,
    asrInstalled: boolean,
  ): ModelStatus => ({
    root_dir: "",
    vad: { installed: runtimeInstalled, preparing, path: "" },
    asr: { installed: asrInstalled, preparing, path: "" },
    japanese_morph: null,
    language_id: null,
    turn_detectors: [],
    tts: [],
    local_translation: null,
    noise_cancellation: null,
  });
  const modelStatus = async (): Promise<ModelStatus> => {
    const [cached, storage, runtime] = await Promise.all([
      installed(),
      store(),
      runtimePlan(),
    ]);
    const runtimeInstalled = await storage.has(runtimeStorageKey(runtime.key));
    return modelStatusFor(
      runtimeInstalled,
      runtimeInstalled && downloadsForMode(mode).every((id) => cached.has(id)),
    );
  };
  const assertCanChangeModels = () => {
    if (preparing || recognition.capturing) {
      throw new Error("認識またはモデルの準備を停止してください");
    }
  };
  const changeModels = async (change: () => Promise<void>) => {
    assertCanChangeModels();
    preparing = true;
    try {
      const locks = globalThis.navigator?.locks;
      if (!locks) {
        await change();
        return;
      }
      await locks.request(
        "parapper-browser-models",
        { ifAvailable: true },
        async (lock) => {
          if (!lock)
            throw new Error("Another Parapper tab is changing model storage");
          await change();
        },
      );
    } finally {
      preparing = false;
    }
  };
  function activateMode(candidate: BrowserMode) {
    saveLocalPreference(modeKey, candidate.id);
    mode = candidate;
    return saveConfig(config);
  }

  const browser: BrowserModelService = {
    list: async () => {
      const [cached, storage, runtime] = await Promise.all([
        installed(),
        store(),
        runtimePlan(),
      ]);
      const runtimeInstalled = await storage.has(
        runtimeStorageKey(runtime.key),
      );
      return browserModes.map((entry) => {
        const required = downloadsForMode(entry);
        return {
          id: entry.id,
          models: configForMode(entry, preferences).enabled_asr_models,
          selected: entry.id === mode.id,
          totalBytes: downloadSize(required, new Set()) + runtime.bytes,
          downloadBytes:
            downloadSize(required, cached) +
            (runtimeInstalled ? 0 : runtime.bytes),
        };
      });
    },
    deleteStoredModels: async () => {
      await changeModels(async () => (await store()).clear());
      return modelStatusFor(false, false);
    },
    select: async (modeId, signal, onProgress) => {
      const requested = browserModes.find((entry) => entry.id === modeId);
      if (!requested) throw new Error("Unknown browser recognition mode");
      await changeModels(async () => {
        signal.throwIfAborted();
        const required = downloadsForMode(requested);
        const cached = await installed();
        const missing = required.filter((id) => !cached.has(id));
        const [storage, runtime] = await Promise.all([store(), runtimePlan()]);
        const assetKey = runtimeStorageKey(runtime.key);
        let files = await storage.load<RuntimeBundle>(assetKey);
        const totalBytes =
          downloadSize(required, cached) + (files ? 0 : runtime.bytes);
        let receivedBytes = 0;
        const report = (phase: BrowserModelDownloadProgress["phase"]) =>
          onProgress({ phase, receivedBytes, totalBytes });
        let lastUpdate = Number.NEGATIVE_INFINITY;
        const received = (bytes: number) => {
          receivedBytes += bytes;
          const now = performance.now();
          if (now - lastUpdate >= 120) {
            lastUpdate = now;
            report("downloading");
          }
        };
        if (!files) {
          report("downloading");
          files = await downloadRuntimeBundle(runtime, signal, received);
          if (!missing.length) report("preparing");
          signal.throwIfAborted();
          await storage.save(files, assetKey);
        }
        for (const id of missing) {
          signal.throwIfAborted();
          report("downloading");
          const downloaded = await downloadBrowserModel(id, signal, received);
          report("preparing");
          await validateModel(
            id,
            downloaded,
            { paths: runtime.paths, files },
            signal,
          );
          signal.throwIfAborted();
          await storage.save(downloaded, key(id));
        }
        signal.throwIfAborted();
        await activateMode(requested);
      });
      return modelStatus();
    },
  };

  return {
    config: {
      load: async () => structuredClone(config),
      save: saveConfig,
      reset: () => saveConfig(defaults, defaultPreferences.nemotronLatency),
    },
    recognition: {
      status: async () => recognition.status,
      start: async (beforeStart) => {
        if (recognition.capturing) return recognition.status;
        if (preparing) throw new Error("モデルを準備中です");
        return recognition.start(async () => {
          await beforeStart?.();
          const settings = preferences;
          const selectedMode = mode;
          const [final, runtime, storage] = await Promise.all([
            loadBundle(selectedMode.final),
            runtimePlan(),
            store(),
          ]);
          const files = await storage.load<RuntimeBundle>(
            runtimeStorageKey(runtime.key),
          );
          const interim =
            selectedMode.interim && settings.interim_result_enabled
              ? await loadBundle(selectedMode.interim)
              : undefined;
          if (
            !files ||
            !final ||
            (selectedMode.interim &&
              settings.interim_result_enabled &&
              !interim)
          ) {
            throw new Error("設定で認識モードを選び、モデルを準備してください");
          }
          return {
            models: { final, interim },
            assets: { paths: runtime.paths, files },
            input: {
              sourceId: effectiveSttProfiles(config)[0].id,
              gain: gain(),
            },
            settings,
          };
        });
      },
      stop: () => recognition.stop(),
    },
    events: {
      subscribe: async (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
    },
    models: {
      status: modelStatus,
      hasAnyInstalled: async () => (await modelStatus()).asr.installed,
      download: unsupported,
      browser,
      downloadLocalTranslation: unsupported,
      isLocalTranslationInstalled: async () => false,
    },
    audioDevices: {
      inputDevices: async () => [],
      outputDevices: async () => [],
      requestLoopbackPermission: unsupported,
      openLoopbackPermissionSettings: unsupported,
    },
    presets: { list: async () => [], save: unsupported, delete: unsupported },
    connections: {
      checkNeo: unsupported,
      checkVrchat: unsupported,
      findNeoPort: unsupported,
      findYncPluginPort: unsupported,
      fetchNeoVoices: unsupported,
    },
    speech: { stop: unsupported },
    hotwordReadings: { suggest: unsupported },
    translationServer: {
      status: unsupported,
      start: unsupported,
      stop: unsupported,
    },
    system: {
      saveRecognitionCsv: unsupported,
      saveAsrInputWav: unsupported,
      openExternalUrl: unsupported,
      playAudio: unsupported,
      loadRustLicenses: unsupported,
    },
  };
}
