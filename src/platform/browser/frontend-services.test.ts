import { afterEach, beforeEach, expect, it, vi } from "vitest";

import type { ParapperConfig } from "../../application/types";

vi.mock("./recognition/load-ort", () => ({
  selectOrtRuntime: async (base: string) => ({
    mjs: new URL("ort.mjs", base).href,
    wasm: new URL("ort.wasm", base).href,
  }),
}));

const runtimeKey = "browser-runtime:test:ort.wasm";
const runtimeSizes = {
  "ort.wasm": 16,
  "core_bg.wasm": 4,
  "silero_vad.onnx": 4,
  "ulunas_stream_simple.onnx": 4,
  "system.wasm.dic.gz": 12,
};

beforeEach(() => {
  vi.stubGlobal("document", { baseURI: "https://demo.example/site/" });
  vi.stubGlobal("__PARAPPER_BROWSER_RUNTIME_FILES__", {
    wasm: "core.js",
    sizes: runtimeSizes,
    revision: "test",
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.resetModules();
});

it.each([
  ["Android phone", "Mozilla/5.0 (Linux; Android 15) Mobile", "Linux", 5, true],
  [
    "iPhone",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)",
    "iPhone",
    5,
    true,
  ],
  [
    "iPad using a desktop user agent",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "MacIntel",
    5,
    true,
  ],
  [
    "touchscreen Windows PC",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Win32",
    10,
    false,
  ],
  [
    "Mac desktop",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "MacIntel",
    0,
    false,
  ],
] as const)(
  "%s selects the corresponding browser layout",
  async (_name, userAgent, platform, maxTouchPoints, mobile) => {
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
    const { browserCapabilities } = await import("./frontend-services");
    expect(
      browserCapabilities({ userAgent, platform, maxTouchPoints }),
    ).toMatchObject({
      mobile,
      browser: true,
      localAudioDevices: false,
      outputAudioDevices: false,
    });
  },
);

it("restores recognition settings and maps the retired English mode to Japanese", async () => {
  vi.stubEnv("VITE_PARAPPER_KANARIA_URL", "https://models.example/kanaria/");
  vi.stubEnv(
    "VITE_PARAPPER_NEMOTRON_JA_URL",
    "https://models.example/nemotron/",
  );
  const mode = "parapper-browser-recognition-mode";
  const stored = new Map([[mode, "ja-streaming"]]);
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => stored.set(key, value),
  });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  const { createBrowserFrontendServices } = await import("./frontend-services");
  const { config } = createBrowserFrontendServices();
  const defaults = await config.load();
  const userSettings = {
    segment_start_speech_ms: 128,
    interim_result_silence_ms: 192,
    turn_check_silence_ms: 640,
    turn_detector: "simple",
    interim_result_enabled: false,
    noise_cancellation_enabled: false,
    noise_cancellation_target: "vad_and_asr",
    interim_asr_model: {
      model: "nemotron_ja_local",
      params: { latency_ms: 560 },
    },
    asr_mode: "accurate",
    asr_hotwords_enabled: true,
    asr_hotwords: [{ surface: "東京", readings: ["とうきょう"], score: 30 }],
  } satisfies Partial<ParapperConfig>;

  await config.save({ ...defaults, ...userSettings });
  const reopened = createBrowserFrontendServices();
  expect(await reopened.config.load()).toMatchObject(userSettings);

  stored.set(mode, "en-streaming");
  expect(await createBrowserFrontendServices().config.load()).toMatchObject({
    ...userSettings,
    asr_language: "japanese",
    asr_model: "kanaria_ja_local",
    interim_asr_model: null,
  });
});

it("requires the official Kanaria download when only legacy imports are cached", async () => {
  const url = "https://models.example/kanaria/resolve/pinned-revision/";
  vi.stubEnv("VITE_PARAPPER_KANARIA_URL", url);
  vi.stubEnv("VITE_PARAPPER_KANARIA_BYTES", "256");
  vi.stubEnv(
    "VITE_PARAPPER_NEMOTRON_JA_URL",
    "https://models.example/nemotron/",
  );
  vi.stubEnv("VITE_PARAPPER_NEMOTRON_JA_BYTES", "512");
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  // The authenticated demo could save manual imports under its distribution URL.
  const retiredKeys = new Set(["kanaria-rnnt", url]);
  vi.stubGlobal("indexedDB", {
    open: () => {
      const request = {
        onsuccess: () => {},
        result: {
          transaction: () => ({
            objectStore: () => ({
              getKey: (key: string) => {
                const query = {
                  onsuccess: () => {},
                  result: retiredKeys.has(key) ? key : undefined,
                };
                queueMicrotask(() => query.onsuccess());
                return query;
              },
            }),
          }),
        },
      };
      queueMicrotask(() => request.onsuccess());
      return request;
    },
  });
  const { createBrowserFrontendServices } = await import("./frontend-services");
  const { models } = createBrowserFrontendServices();

  expect(await models.status()).toMatchObject({ asr: { installed: false } });
  expect(await models.browser?.list()).toMatchObject([
    { id: "ja-simple", models: ["kanaria_ja_local"], downloadBytes: 296 },
    {
      id: "ja-streaming",
      models: ["kanaria_ja_local", "nemotron_ja_local"],
      downloadBytes: 808,
    },
  ]);
});

it("opens the browser app and applies settings when localStorage is blocked", async () => {
  vi.stubGlobal("localStorage", {
    getItem: () => {
      throw new DOMException("Storage blocked", "SecurityError");
    },
    setItem: () => {
      throw new DOMException("Storage blocked", "SecurityError");
    },
  });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  const { createBrowserFrontendServices } = await import("./frontend-services");
  const { config } = createBrowserFrontendServices();

  await config.save({ ...(await config.load()), turn_detector: "simple" });

  expect(await config.load()).toMatchObject({
    asr_model: "kanaria_ja_local",
    turn_detector: "simple",
  });
});

it("starts browser recognition at 320 ms by default and preserves a saved 160 ms selection", async () => {
  const key = "parapper-browser-recognition-settings";
  const stored = new Map([
    ["parapper-browser-recognition-mode", "ja-streaming"],
  ]);
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => stored.set(key, value),
  });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  vi.stubGlobal("document", { baseURI: "https://demo.example/site/" });
  const encoder = new Blob(["test"]);
  const bundle = {
    encoder,
    decoder: encoder,
    joiner: encoder,
    tokens: encoder,
  };
  const assets = {
    wasm: encoder,
    core: encoder,
    vad: encoder,
    noise: encoder,
    dictionary: encoder,
  };
  vi.stubGlobal("indexedDB", {
    open: () =>
      idbResponse({
        transaction: () => ({
          objectStore: () => ({
            get: (key: string) =>
              idbResponse(key === runtimeKey ? assets : bundle),
          }),
        }),
      }),
  });
  const fetch = vi.fn();
  vi.stubGlobal("fetch", fetch);
  const { BrowserRecognition } = await import("./recognition/runtime");
  const startedLatencies: string[] = [];
  const start = vi
    .spyOn(BrowserRecognition.prototype, "start")
    .mockImplementation(async (prepare) => {
      const { settings, assets: loaded } = await prepare();
      expect(loaded.files).toEqual(assets);
      startedLatencies.push(settings.nemotronLatency);
      return "listening";
    });
  const { createBrowserFrontendServices } = await import("./frontend-services");
  try {
    for (const savedLatency of [null, "160"] as const) {
      if (savedLatency) {
        stored.set(key, JSON.stringify({ nemotronLatency: savedLatency }));
      }
      const { recognition, config } = createBrowserFrontendServices();
      await expect(recognition.start()).resolves.toBe("listening");
      expect((await config.load()).interim_asr_model).toEqual({
        model: "nemotron_ja_local",
        params: { latency_ms: savedLatency ? 160 : 320 },
      });
    }
    expect(startedLatencies).toEqual(["320", "160"]);
    expect(JSON.parse(stored.get(key)!).nemotronLatency).toBe("160");
    expect(fetch).not.toHaveBeenCalled();
  } finally {
    start.mockRestore();
  }
});

it("enables full-turn re-recognition for existing browser settings and remembers turning it off", async () => {
  const stored = new Map([
    ["parapper-browser-recognition-settings", '{"turn_detector":"simple"}'],
  ]);
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => stored.set(key, value),
  });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  const { createBrowserFrontendServices } = await import("./frontend-services");
  const { config } = createBrowserFrontendServices();
  const initial = await config.load();

  expect(initial).toMatchObject({
    turn_detector: "simple",
    turn_rerecognize_full_on_complete: true,
  });
  await config.save({ ...initial, turn_rerecognize_full_on_complete: false });

  expect(await createBrowserFrontendServices().config.load()).toMatchObject({
    turn_detector: "simple",
    turn_rerecognize_full_on_complete: false,
  });
});

it("retries model storage after an IndexedDB block and closes the abandoned open", async () => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  const database = {
    close: vi.fn(),
    transaction: () => ({
      objectStore: () => ({
        getKey: (key: string) =>
          idbResponse(
            key.startsWith("kanaria-files:") || key === runtimeKey
              ? key
              : undefined,
          ),
      }),
    }),
  };
  const abandonedDatabase = { ...database, close: vi.fn() };
  const first = {
    onblocked: () => {},
    onsuccess: () => {},
    result: abandonedDatabase,
  };
  const open = vi
    .fn(() => idbResponse(database))
    .mockImplementationOnce(() => first);
  vi.stubGlobal("indexedDB", { open });
  const { createBrowserFrontendServices } = await import("./frontend-services");
  const { models } = createBrowserFrontendServices();

  const blocked = models.status();
  first.onblocked();
  await expect(blocked).rejects.toThrow("Close other Parapper tabs");
  first.onsuccess();

  await expect(models.status()).resolves.toMatchObject({
    asr: { installed: true },
  });
  expect(open).toHaveBeenCalledTimes(2);
  expect(abandonedDatabase.close).toHaveBeenCalledOnce();
  expect(database.close).not.toHaveBeenCalled();
});

it("adds only the missing runtime download when Kanaria is already stored", async () => {
  const url = "https://models.example/kanaria/resolve/pinned/";
  vi.stubEnv("VITE_PARAPPER_KANARIA_URL", url);
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn() });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  const records = new Map<string, unknown>([["kanaria-files:" + url, {}]]);
  vi.stubGlobal("indexedDB", {
    open: () =>
      idbResponse({
        transaction: () => {
          const transaction = {
            oncomplete: () => {},
            objectStore: () => ({
              getKey: (key: string) =>
                idbResponse(records.has(key) ? key : undefined),
              get: (key: string) => idbResponse(records.get(key)),
              put: (value: unknown, key: string) => records.set(key, value),
              getAllKeys: () => {
                const keys = idbResponse([...records.keys()]);
                queueMicrotask(() => transaction.oncomplete());
                return keys;
              },
              delete: (key: string) => records.delete(key),
            }),
          };
          return transaction;
        },
      }),
  });
  const fetch = vi.fn(async (url: URL) => {
    const name = url.pathname.split("/").at(-1)! as keyof typeof runtimeSizes;
    return new Response(new Uint8Array(runtimeSizes[name]));
  });
  vi.stubGlobal("fetch", fetch);
  const { createBrowserFrontendServices } = await import("./frontend-services");
  const { models } = createBrowserFrontendServices();
  const service = models.browser!;
  expect(await models.status()).toMatchObject({ asr: { installed: false } });
  expect((await service.list())[0]).toMatchObject({
    downloadBytes: 40,
  });
  const progress = vi.fn();
  const downloading = service.select(
    "ja-simple",
    new AbortController().signal,
    progress,
  );
  await expect(service.deleteStoredModels()).rejects.toThrow();
  await downloading;
  expect(
    fetch.mock.calls.map(([url]) => url.pathname.split("/").at(-1)).sort(),
  ).toEqual(Object.keys(runtimeSizes).sort());
  expect(progress).toHaveBeenLastCalledWith({
    phase: "preparing",
    receivedBytes: 40,
    totalBytes: 40,
  });
  expect(records.has("kanaria-files:" + url)).toBe(true);
  expect(await models.status()).toMatchObject({ asr: { installed: true } });
  expect((await service.list())[0]).toMatchObject({ downloadBytes: 0 });
});

it("deletes current and retired browser model files while keeping recognition preferences", async () => {
  const kanariaUrl = "https://models.example/kanaria/";
  const nemotronUrl = "https://models.example/nemotron/";
  vi.stubEnv("VITE_PARAPPER_KANARIA_URL", kanariaUrl);
  vi.stubEnv("VITE_PARAPPER_NEMOTRON_JA_URL", nemotronUrl);
  const preferenceKey = "parapper-browser-recognition-settings";
  const selections = new Map([
    ["parapper-browser-recognition-mode", "ja-streaming"],
    [preferenceKey, JSON.stringify({ nemotronLatency: "560" })],
  ]);
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => selections.get(key) ?? null,
    setItem: (key: string, value: string) => selections.set(key, value),
  });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  const records = new Set([
    "kanaria-rnnt",
    "kanaria-files:" + kanariaUrl,
    "nemotron-ja-fp32:" + nemotronUrl,
    runtimeKey,
  ]);
  vi.stubGlobal("indexedDB", {
    open: () =>
      idbResponse({
        transaction: () => {
          const transaction = {
            oncomplete: () => {},
            objectStore: () => ({
              getKey: (key: string) =>
                idbResponse(records.has(key) ? key : undefined),
              clear: () => {
                queueMicrotask(() => {
                  records.clear();
                  transaction.oncomplete();
                });
              },
            }),
          };
          return transaction;
        },
      }),
  });
  const fetch = vi.fn();
  vi.stubGlobal("fetch", fetch);
  const { createBrowserFrontendServices } = await import("./frontend-services");
  const { models, config } = createBrowserFrontendServices();
  const service = models.browser!;
  const before = await config.load();

  expect(await models.status()).toMatchObject({ asr: { installed: true } });
  await expect(service.deleteStoredModels()).resolves.toMatchObject({
    asr: { installed: false },
    vad: { installed: false },
  });
  expect([...records]).toEqual([]);
  expect(await service.list()).toMatchObject([
    { selected: false, downloadBytes: expect.any(Number) },
    { selected: true, downloadBytes: expect.any(Number) },
  ]);
  for (const mode of await service.list()) {
    expect(mode.downloadBytes).toBe(mode.totalBytes);
  }
  expect(await config.load()).toEqual(before);
  expect(fetch).not.toHaveBeenCalled();
});

function idbResponse<T>(result: T) {
  const request = { result, onsuccess: () => {} };
  queueMicrotask(() => request.onsuccess());
  return request;
}
