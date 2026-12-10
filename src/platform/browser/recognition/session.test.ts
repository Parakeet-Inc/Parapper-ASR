import { afterEach, expect, it, vi } from "vitest";

import { createRecognitionSession } from "./session";
import type {
  BrowserRecognitionSettings,
  WorkerCommand,
  WorkerResult,
} from "./workers/worker-protocol";

class RecognitionWorker {
  static instance: RecognitionWorker;
  onmessage?: (event: { data: unknown }) => void;
  terminate = vi.fn();
  frames: Float32Array[] = [];
  private flushId?: number;

  constructor() {
    RecognitionWorker.instance = this;
  }

  postMessage(
    command: WorkerCommand & { id: number },
    transfer?: Transferable[],
  ) {
    const message = structuredClone(command, { transfer });
    if (message.type === "audio") this.frames.push(message.samples);
    if (message.type === "flush") {
      this.flushId = message.id;
      return;
    }
    queueMicrotask(() => this.deliver({ type: "done", id: message.id }));
  }

  deliver(data: unknown) {
    this.onmessage?.({ data });
  }

  completeFlush() {
    if (this.flushId === undefined) throw new Error("Missing finish request");
    this.deliver({ type: "done", id: this.flushId });
  }
}

const settings: BrowserRecognitionSettings = {
  asr_mode: "fast",
  asr_hotwords_enabled: false,
  asr_hotwords: [],
  interim_result_enabled: true,
  interim_result_silence_ms: 96,
  segment_start_speech_ms: 96,
  turn_check_silence_ms: 320,
  noise_cancellation_enabled: false,
  noise_cancellation_target: "vad_only",
  nemotronLatency: "160",
  turn_detector: "morph",
  turn_rerecognize_full_on_complete: true,
};

const setup = async (onUpdate = vi.fn(), onError = vi.fn()) => {
  vi.stubGlobal("Worker", RecognitionWorker);
  const one = new Blob();
  return createRecognitionSession({
    runtimeBase: "https://example.test/runtime/",
    runtime: {
      paths: { mjs: "ort.mjs", wasm: "ort.wasm" },
      files: { wasm: one, core: one, vad: one, noise: one, dictionary: one },
    },
    models: { final: { encoder: one, decoder: one, joiner: one, tokens: one } },
    settings,
    sourceId: "mic",
    onUpdate,
    onError,
  });
};

const result = (text: string, isFinal: boolean, sequence: number) => ({
  type: "result",
  result: {
    text,
    is_final: isFinal,
    source_asr_model: "kanaria_ja_local",
    source_language: "japanese",
    detected_language: "ja",
    elapsed_millis: 20,
    audio_frames: 8192,
    source: {
      identity: {
        source_id: "internal",
        speaker_label: "",
        capture_endpoint_id: "mic",
        channel_index: null,
      },
      turn_session_id: 4,
      turn_id: 2,
      turn_revision: sequence,
      output_sequence: sequence,
      segment_id: 1,
      previous_segment_id: null,
    },
  } satisfies WorkerResult,
});

afterEach(() => vi.unstubAllGlobals());

it("accepts arbitrary PCM boundaries and finishes only after delivering the final turn snapshot", async () => {
  const updates = vi.fn();
  const session = await setup(updates);
  const worker = RecognitionWorker.instance;
  const pcm = Float32Array.from({ length: 519 }, (_, i) => i / 519);
  await session.pushAudio(pcm.subarray(0, 127));
  expect(worker.frames).toEqual([]);
  await session.pushAudio(pcm.subarray(127));
  expect(worker.frames).toEqual([pcm.slice(0, 512)]);
  expect(pcm.length).toBe(519);

  worker.deliver(result("とうきょう", false, 1));
  const finished = vi.fn();
  const finish = session.finish();
  expect(session.finish()).toBe(finish);
  void finish.then(finished);
  await Promise.resolve();
  expect(finished).not.toHaveBeenCalled();
  expect(Array.from(worker.frames[1])).toEqual([
    ...pcm.slice(512),
    ...new Float32Array(505),
  ]);
  await expect(session.pushAudio(pcm)).rejects.toThrow();

  worker.deliver(result("東京。", true, 2));
  worker.completeFlush();
  await finish;
  expect(
    updates.mock.calls.map(([event]) => [
      event.turnId,
      event.text,
      event.isFinal,
    ]),
  ).toEqual([
    ["turn-4-mic-2", "とうきょう", false],
    ["turn-4-mic-2", "東京。", true],
  ]);
  expect(finished).toHaveBeenCalledOnce();
  expect(worker.terminate).toHaveBeenCalledOnce();
});

it("rejects audio beyond the pending duration limit and reports a worker failure once", async () => {
  const onError = vi.fn();
  const session = await setup(vi.fn(), onError);
  const worker = RecognitionWorker.instance;

  await expect(session.pushAudio(new Float32Array(32_769))).rejects.toThrow(
    /audio buffer/i,
  );
  expect(worker.frames).toEqual([]);
  worker.deliver({ type: "fatal", detail: "model failed" });
  worker.deliver({ type: "fatal", detail: "duplicate" });
  expect(onError).toHaveBeenCalledExactlyOnceWith(new Error("model failed"));
  await expect(session.finish()).rejects.toThrow("model failed");
});
