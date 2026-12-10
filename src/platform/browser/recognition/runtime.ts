import { createRecognitionSession } from "./session";
import type { RecognitionSession } from "./session";
import { browserWorkletUrl } from "./wasm-url";
import asrWorkerUrl from "./workers/asr.worker?worker&url";
import type {
  AsrCommand,
  BrowserModels,
  BrowserRecognitionSettings,
} from "./workers/worker-protocol";
import { WorkerSession } from "./workers/worker-session";
import type { FrontendEvent } from "../../../application/frontend-services";
import type { RecognitionStatus } from "../../../application/types";
import { modelContracts } from "../../../lib/model-contracts.generated";
import type { BrowserModelId } from "../model-assets/model-catalog";
import type { ModelBundle } from "../model-assets/model-store";
import type { RecognitionRuntime } from "../model-assets/runtime-download";
import { spaceAssetUrl } from "../space-asset-url";

export const runtimeUrl = () =>
  spaceAssetUrl(
    new URL(import.meta.env.BASE_URL + "runtime/", document.baseURI),
    document.URL ?? document.baseURI,
  );

export async function validateModel(
  modelId: BrowserModelId,
  bundle: ModelBundle,
  { paths, files }: RecognitionRuntime,
  signal?: AbortSignal,
) {
  signal?.throwIfAborted();
  const runtime = runtimeUrl();
  const worker = new WorkerSession<AsrCommand>(
    new Worker(spaceAssetUrl(asrWorkerUrl, runtime), { type: "module" }),
  );
  const abort = () =>
    worker.close(new DOMException("Model download canceled", "AbortError"));
  signal?.addEventListener("abort", abort, { once: true });
  try {
    await worker.send({
      type: "validate",
      modelId,
      bundle,
      ort: { paths, wasm: files.wasm },
      core: files.core,
      runtimeBase: runtime.href,
    });
  } finally {
    signal?.removeEventListener("abort", abort);
    worker.close();
  }
}

type Input = { sourceId: string; gain: number };
type PreparedCapture = {
  models: BrowserModels;
  assets: RecognitionRuntime;
  input: Input;
  settings: BrowserRecognitionSettings;
};
type Capture = {
  abort: AbortController;
  recognition?: RecognitionSession;
  context: AudioContext;
  stream?: MediaStream;
  worklet?: AudioWorkletNode;
  gain?: GainNode;
  flushAudio?: () => void;
  stopping?: Promise<RecognitionStatus>;
};

export class BrowserRecognition {
  status: RecognitionStatus = "idle";
  private active?: Capture;
  private emit: (event: FrontendEvent) => void;

  constructor(emit: (event: FrontendEvent) => void) {
    this.emit = emit;
    window.addEventListener("pagehide", () => this.end("stopped"));
  }

  private updateStatus(status: RecognitionStatus) {
    this.status = status;
    this.emit({ type: "recognitionStatusChanged", payload: status });
    return status;
  }

  private end(next?: RecognitionStatus) {
    const capture = this.active;
    this.active = undefined;
    capture?.stream?.getTracks().forEach((track) => track.stop());
    capture?.flushAudio?.();
    capture?.abort.abort();
    if (capture) void capture.context.close().catch(() => {});
    if (next) this.updateStatus(next);
  }

  get capturing() {
    return this.active !== undefined;
  }

  setGain(gain: number) {
    if (this.active?.gain) this.active.gain.gain.value = gain;
  }

  async start(prepare: () => Promise<PreparedCapture>) {
    if (this.active) return this.status;
    if (
      !navigator.mediaDevices?.getUserMedia ||
      !globalThis.AudioContext ||
      !globalThis.AudioWorkletNode
    ) {
      throw new Error(
        "Microphone recognition requires an HTTPS page and a browser with AudioWorklet",
      );
    }
    // Request resume from the original button gesture. The silent sink renders
    // the worklet without opening a hardware playback stream.
    const audioOptions = {
      latencyHint: "interactive" as const,
      sinkId: { type: "none" },
    };
    const context = new AudioContext(audioOptions);
    const capture: Capture = {
      context,
      abort: new AbortController(),
    };
    const { signal } = capture.abort;
    const fail = (error: Error) => this.failCapture(capture, error);
    this.active = capture;
    let cancelStartup!: () => void;
    const canceled = new Promise<never>((_, reject) => {
      cancelStartup = () => reject(signal.reason);
      signal.addEventListener("abort", cancelStartup, { once: true });
    });
    const wait = async <T>(operation: Promise<T>) => {
      const result = await Promise.race([operation, canceled]);
      signal.throwIfAborted();
      return result;
    };
    try {
      await wait(context.resume());
      const { models, assets, input, settings } = await wait(prepare());
      const runtime = runtimeUrl();
      await wait(context.audioWorklet.addModule(browserWorkletUrl(runtime)));
      const recognition = await wait(
        createRecognitionSession({
          models,
          settings,
          runtimeBase: runtime.href,
          runtime: assets,
          signal,
          sourceId: input.sourceId,
          onError: fail,
          onAsrError: (detail) => {
            if (this.active === capture)
              this.emit({
                type: "applicationError",
                payload: { errorType: "ASR", severity: "warning", detail },
              });
          },
          onVad: (probability) => {
            if (this.active !== capture) return;
            this.emit({
              type: "vadStateChanged",
              payload: {
                source_id: input.sourceId,
                probability,
                state: probability > 0.5 ? "speech" : "silence",
              },
            });
          },
          onUpdate: ({ result }) => {
            if (this.active !== capture) return;
            this.emit({
              type: "recognizedTextReceived",
              payload: {
                ...result,
                id: `browser-${result.source.turn_session_id}-${result.source.output_sequence}`,
                update_mode: "replace",
                recognized_at_millis: Date.now(),
                audio_seconds:
                  result.audio_frames / modelContracts.silero.sampleRateHz,
                debug_asr_audio_sample_rate: null,
                debug_asr_audio_samples: null,
              },
            });
          },
        }),
      );
      const stream = await wait(
        navigator.mediaDevices
          .getUserMedia({
            audio: {
              channelCount: 1,
              noiseSuppression: false,
              autoGainControl: false,
            },
            video: false,
          })
          .then((stream) => {
            if (this.active !== capture)
              stream.getTracks().forEach((track) => track.stop());
            else capture.stream = stream;
            return stream;
          }),
      );
      if (this.active !== capture) return this.status;
      capture.recognition = recognition;
      const source = context.createMediaStreamSource(stream);
      const gain = context.createGain();
      gain.gain.value = input.gain;
      const worklet = new AudioWorkletNode(context, "parapper-pcm", {
        processorOptions: {
          frameSamples: modelContracts.silero.chunkSamples,
          targetSampleRate: modelContracts.silero.sampleRateHz,
        },
        channelCount: 1,
        channelCountMode: "explicit",
      });
      capture.gain = gain;
      capture.worklet = worklet;
      worklet.port.onmessage = ({
        data,
      }: MessageEvent<Float32Array | null>) => {
        if (this.active !== capture) return;
        if (data === null) {
          capture.flushAudio?.();
          return;
        }
        let peak = 0;
        for (const sample of data) peak = Math.max(peak, Math.abs(sample));
        this.emit({
          type: "inputLevelChanged",
          payload: {
            source_id: input.sourceId,
            pre_gain_level: peak,
            post_gain_level: peak,
          },
        });
        void recognition.pushAudio(data).catch(fail);
      };
      worklet.onprocessorerror = () =>
        fail(new Error("Microphone processing stopped"));
      stream.getAudioTracks().forEach((track) =>
        track.addEventListener("ended", () => {
          if (this.active === capture) void this.stop().catch(fail);
        }),
      );
      source.connect(gain).connect(worklet).connect(context.destination);
      return this.updateStatus("listening");
    } catch (error) {
      if (this.active === capture) {
        this.end();
        throw error;
      }
      return this.status;
    } finally {
      signal.removeEventListener("abort", cancelStartup);
    }
  }

  stop(): Promise<RecognitionStatus> {
    const capture = this.active;
    if (!capture) return Promise.resolve(this.updateStatus("stopped"));
    const { worklet, recognition } = capture;
    if (!worklet || !recognition) {
      this.end();
      return Promise.resolve(this.updateStatus("stopped"));
    }
    capture.stopping ??= Promise.resolve().then(() =>
      this.stopCapture(capture, worklet, recognition),
    );
    return capture.stopping;
  }

  private async stopCapture(
    capture: Capture,
    worklet: AudioWorkletNode,
    recognition: RecognitionSession,
  ) {
    if (this.active !== capture) return this.status;
    this.updateStatus("draining");
    try {
      const acknowledged = await new Promise<boolean>((resolve) => {
        const timeout = window.setTimeout(() => resolve(false), 500);
        capture.flushAudio = () => {
          window.clearTimeout(timeout);
          resolve(true);
        };
        worklet.port.postMessage("flush");
      });
      worklet.port.onmessage = null;
      capture.stream?.getTracks().forEach((track) => track.stop());
      if (this.active === capture) {
        await recognition.finish();
        if (!acknowledged)
          this.emit({
            type: "applicationError",
            payload: {
              errorType: "AUDIO_INPUT",
              severity: "warning",
              detail: "Microphone did not deliver its last samples",
            },
          });
      }
      if (this.active === capture) this.end("stopped");
    } catch (error) {
      this.failCapture(capture, error);
      throw error;
    }
    return this.status;
  }

  private failCapture(capture: Capture, error: unknown) {
    if (this.active !== capture) return;
    this.end("error");
    this.emit({
      type: "applicationError",
      payload: {
        errorType: "AUDIO_INPUT",
        severity: "fatal",
        detail: error instanceof Error ? error.message : String(error),
      },
    });
  }
}
