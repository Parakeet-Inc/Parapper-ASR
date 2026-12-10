import { defaultPreferences } from "./preferences";
import recognizerWorkerUrl from "./workers/recognizer.worker?worker&url";
import type {
  BrowserModels,
  BrowserRecognitionSettings,
  WorkerCommand,
  WorkerNotification,
  WorkerResult,
} from "./workers/worker-protocol";
import { WorkerSession } from "./workers/worker-session";
import { recognitionSourceRowId } from "../../../application/app-state/recognition-source";
import { modelContracts } from "../../../lib/model-contracts.generated";
import type { RecognitionRuntime } from "../model-assets/runtime-download";
import { spaceAssetUrl } from "../space-asset-url";

const frameSamples = modelContracts.silero.chunkSamples;
const pendingSampleLimit = 64 * frameSamples;
let nextSession = 0;

export type RecognitionUpdate = {
  /** Every update contains the full text for this turn. */
  turnId: string;
  text: string;
  isFinal: boolean;
  result: WorkerResult;
};

type SessionOptions = {
  runtimeBase: string;
  runtime: RecognitionRuntime;
  models: BrowserModels;
  settings?: BrowserRecognitionSettings;
  sourceId?: string;
  signal?: AbortSignal;
  onUpdate: (update: RecognitionUpdate) => void;
  onVad?: (probability: number) => void;
  onError?: (error: Error) => void;
  onAsrError?: (detail: string) => void;
};

export type RecognitionSession = {
  /**
   * Accepts mono 16 kHz PCM at any frame boundary. The caller retains its
   * buffer. Resolves after input processing and rejects if the queue is full.
   * Text updates are delivered independently through onUpdate.
   */
  pushAudio(samples: Float32Array): Promise<void>;
  /** Delivers the last updates before resolving and releases the workers. */
  finish(): Promise<void>;
};

export async function createRecognitionSession({
  runtimeBase,
  runtime,
  models,
  settings = defaultPreferences,
  sourceId,
  signal,
  onUpdate,
  onVad,
  onError,
  onAsrError,
}: SessionOptions): Promise<RecognitionSession> {
  signal?.throwIfAborted();
  const tail = new Float32Array(frameSamples);
  let used = 0;
  let pendingSamples = 0;
  let ready = false;
  let closed = false;
  let failure: Error | undefined;
  let finishing: Promise<void> | undefined;

  const close = (error?: Error) => {
    if (closed) return;
    closed = true;
    failure = error;
    signal?.removeEventListener("abort", abort);
    worker.close(error);
  };
  const fail = (error: Error) => {
    if (closed) return;
    close(error);
    if (ready) onError?.(error);
  };
  const abort = () =>
    close(new DOMException("Recognition canceled", "AbortError"));

  const worker = new WorkerSession<WorkerCommand, void, WorkerNotification>(
    new Worker(spaceAssetUrl(recognizerWorkerUrl, runtimeBase), {
      type: "module",
    }),
    (message) => {
      if (closed) return;
      if (message.type === "fatal") {
        fail(new Error(message.detail));
      } else if (message.type === "vad") {
        onVad?.(message.probability);
      } else if (message.type === "asrError") {
        onAsrError?.(message.detail);
      } else {
        const { result } = message;
        if (sourceId !== undefined) result.source.identity.source_id = sourceId;
        onUpdate({
          turnId: recognitionSourceRowId(result.source),
          text: result.text,
          isFinal: result.is_final,
          result,
        });
      }
    },
    fail,
  );
  signal?.addEventListener("abort", abort, { once: true });
  try {
    await worker.send({
      type: "initialize",
      models,
      settings,
      runtimeBase,
      runtime,
      session: ++nextSession,
    });
    signal?.throwIfAborted();
    if (failure) throw failure;
    ready = true;
  } catch (error) {
    close();
    throw error;
  }

  const sendAudio = async (samples: Float32Array<ArrayBuffer>) => {
    const count = samples.length;
    pendingSamples += count;
    try {
      await worker.send({ type: "audio", samples }, [samples.buffer]);
    } catch (error) {
      fail(error instanceof Error ? error : new Error(String(error)));
      throw error;
    } finally {
      pendingSamples -= count;
    }
  };

  return {
    async pushAudio(samples) {
      if (closed || finishing)
        throw failure ?? new Error("Recognition is no longer accepting audio");
      if (pendingSamples + used + samples.length > pendingSampleLimit)
        throw new RangeError("Recognition audio buffer is full");
      const aligned =
        Math.floor((used + samples.length) / frameSamples) * frameSamples;
      if (aligned === 0) {
        tail.set(samples, used);
        used += samples.length;
        return;
      }

      const frames = new Float32Array(aligned);
      frames.set(tail.subarray(0, used));
      frames.set(samples.subarray(0, aligned - used), used);
      const remainder = samples.subarray(aligned - used);
      tail.set(remainder);
      used = remainder.length;
      await sendAudio(frames);
    },
    finish() {
      if (finishing) return finishing;
      if (closed) return failure ? Promise.reject(failure) : Promise.resolve();
      // Worker commands are processed in order. Flush follows all accepted PCM.
      tail.fill(0, used);
      const last = used > 0 ? sendAudio(tail) : undefined;
      finishing = Promise.all([last, worker.send({ type: "flush" })])
        .then(() => close())
        .catch((error: Error) => {
          fail(error);
          throw error;
        });
      return finishing;
    },
  };
}
