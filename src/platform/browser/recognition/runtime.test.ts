import { afterEach, expect, it, vi } from "vitest";

import { defaultPreferences } from "./preferences";
import { BrowserRecognition } from "./runtime";

const recognition = vi.hoisted(() => ({
  pushAudio: vi.fn(async (_samples: Float32Array) => {}),
  finish: vi.fn<() => Promise<void>>(),
}));
vi.mock("./session", () => ({
  createRecognitionSession: async () => recognition,
}));

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

const preparedCapture = async () => {
  const blob = new Blob();
  return {
    models: {
      final: { encoder: blob, decoder: blob, joiner: blob, tokens: blob },
    },
    assets: {
      paths: { mjs: "ort.mjs", wasm: "ort.wasm" },
      files: {
        wasm: blob,
        core: blob,
        vad: blob,
        noise: blob,
        dictionary: blob,
      },
    },
    input: { sourceId: "mic", gain: 1 },
    settings: defaultPreferences,
  };
};

it("drains accepted microphone PCM before stopping even if the worklet fails to acknowledge", async () => {
  vi.useFakeTimers();
  const port = {
    postMessage: vi.fn(),
    onmessage: null as
      | ((event: MessageEvent<Float32Array | null>) => void)
      | null,
  };
  const track = { stop: vi.fn(), addEventListener: vi.fn() };
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  vi.stubGlobal("navigator", {
    mediaDevices: { getUserMedia: async () => stream },
  });
  vi.stubGlobal("window", {
    addEventListener: vi.fn(),
    setTimeout: globalThis.setTimeout,
    clearTimeout: globalThis.clearTimeout,
  });
  vi.stubGlobal("document", { baseURI: "https://demo.example/site/" });
  vi.stubGlobal("__PARAPPER_BROWSER_RUNTIME_FILES__", { worklet: "pcm.js" });
  vi.stubGlobal(
    "AudioContext",
    class {
      audioWorklet = { addModule: async () => {} };
      destination = {};
      resume = async () => {};
      close = async () => {};
      createMediaStreamSource = () => ({ connect: (node: unknown) => node });
      createGain = () => ({
        gain: { value: 1 },
        connect: (node: unknown) => node,
      });
    },
  );
  vi.stubGlobal(
    "AudioWorkletNode",
    class {
      port = port;
      connect = () => {};
    },
  );
  let drain!: () => void;
  recognition.finish.mockImplementation(
    () =>
      new Promise<void>((resolve) => {
        drain = resolve;
      }),
  );
  const emit = vi.fn();
  const capture = new BrowserRecognition(emit);
  await capture.start(preparedCapture);
  const samples = Float32Array.of(0.1, 0.2);
  port.onmessage?.({ data: samples } as MessageEvent<Float32Array>);
  expect(recognition.pushAudio).toHaveBeenCalledWith(samples);

  const stopped = capture.stop();
  await vi.advanceTimersByTimeAsync(500);
  expect(port.postMessage).toHaveBeenCalledWith("flush");
  expect(track.stop).toHaveBeenCalledOnce();
  expect(recognition.finish).toHaveBeenCalledOnce();
  expect(capture.status).toBe("draining");
  drain();
  await expect(stopped).resolves.toBe("stopped");
  expect(emit).toHaveBeenCalledWith({
    type: "applicationError",
    payload: {
      errorType: "AUDIO_INPUT",
      severity: "warning",
      detail: "Microphone did not deliver its last samples",
    },
  });
});

it("finishes startup on cancel even when audio resume never resolves", async () => {
  vi.useFakeTimers();
  const getUserMedia = vi.fn();
  const close = vi.fn(async () => {});
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia } });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  vi.stubGlobal("document", { baseURI: "https://demo.example/site/" });
  vi.stubGlobal("__PARAPPER_BROWSER_RUNTIME_FILES__", { worklet: "pcm.js" });
  vi.stubGlobal(
    "AudioContext",
    class {
      audioWorklet = { addModule: async () => {} };
      resume = () => new Promise<void>(() => {});
      close = close;
    },
  );
  vi.stubGlobal("AudioWorkletNode", class {});

  const emit = vi.fn();
  const capture = new BrowserRecognition(emit);
  const started = vi.fn();
  void capture.start(preparedCapture).then(started);
  await vi.advanceTimersByTimeAsync(0);
  expect(started).not.toHaveBeenCalled();
  await expect(capture.stop()).resolves.toBe("stopped");
  await vi.advanceTimersByTimeAsync(0);

  expect(started).toHaveBeenCalledExactlyOnceWith("stopped");
  expect(emit).toHaveBeenCalledExactlyOnceWith({
    type: "recognitionStatusChanged",
    payload: "stopped",
  });
  expect(getUserMedia).not.toHaveBeenCalled();
  expect(close).toHaveBeenCalledOnce();
});

it("releases a microphone that resolves after startup was canceled", async () => {
  vi.useFakeTimers();
  const track = { stop: vi.fn() };
  const stream = { getTracks: () => [track] };
  let allowMic!: (value: typeof stream) => void;
  const getUserMedia = vi.fn(
    () =>
      new Promise<typeof stream>((resolve) => {
        allowMic = resolve;
      }),
  );
  vi.stubGlobal("navigator", { mediaDevices: { getUserMedia } });
  vi.stubGlobal("window", { addEventListener: vi.fn() });
  vi.stubGlobal("document", { baseURI: "https://demo.example/site/" });
  vi.stubGlobal("__PARAPPER_BROWSER_RUNTIME_FILES__", { worklet: "pcm.js" });
  vi.stubGlobal(
    "AudioContext",
    class {
      audioWorklet = { addModule: async () => {} };
      resume = async () => {};
      close = async () => {};
    },
  );
  vi.stubGlobal("AudioWorkletNode", class {});

  const capture = new BrowserRecognition(vi.fn());
  const pending = capture.start(preparedCapture);
  await vi.advanceTimersByTimeAsync(0);
  expect(getUserMedia).toHaveBeenCalledOnce();
  await expect(capture.stop()).resolves.toBe("stopped");
  await expect(pending).resolves.toBe("stopped");
  allowMic(stream);
  await vi.advanceTimersByTimeAsync(0);
  expect(track.stop).toHaveBeenCalledOnce();
});
