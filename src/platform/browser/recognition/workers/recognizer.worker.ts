import type * as Ort from "onnxruntime-web";

import asrWorkerUrl from "./asr.worker?worker&url";
import {
  requireFloatOutput,
  requireOnnxPorts,
  requireTensorShape,
} from "../../asr/onnx-contract";
import { loadOrt } from "../load-ort";
import type { PreparedOrtRuntime } from "../load-ort";
import { createVadPreprocessor } from "../noise-cancellation";
import type { NoiseFrames } from "../noise-cancellation";
import { browserWasmUrl } from "../wasm-url";
import type {
  AsrCommand,
  AsrReply,
  WorkerCommand,
  WorkerNotification,
  WorkerResult,
} from "./worker-protocol";
import {
  listenForWorkerCommands,
  WorkerCommandError,
  WorkerSession,
} from "./worker-session";
import { modelContracts } from "../../../../lib/model-contracts.generated";
import { disposeOutputs } from "../../asr/kanaria";
import { spaceAssetUrl } from "../../space-asset-url";

const { silero } = modelContracts;
const frameSamples = silero.chunkSamples;
type InferenceStep = {
  command: Extract<AsrCommand, { type: "transcribe" | "stream" }>;
  transfer: Transferable[];
};
type Core = {
  pushVadFrame(samples: Float32Array, probability: number): void;
  takeRequest(): bigint | undefined;
  nextInference(id: bigint): InferenceStep | null;
  finish(
    id: bigint,
    pieces: string[],
    timestamps: Float32Array,
    durations: Float32Array,
    elapsed: number,
  ): void;
  failRequest(id: bigint, detail: string): boolean;
  takeResult(): string | undefined;
  flush(): void;
};
type CoreModule = {
  default(options: { module_or_path: ArrayBuffer }): Promise<unknown>;
  BrowserCore: new (
    session: number,
    useMorph: boolean,
    showInterim: boolean,
    nemotronLatencyMs: number,
    vadMillis: Uint32Array,
    dictionary: Uint8Array,
    rerecognizeFullOnComplete?: boolean,
  ) => Core;
  NoiseFrames: new () => NoiseFrames;
};

const scope = globalThis as unknown as {
  postMessage: (message: WorkerNotification) => void;
};

const createVad = async (ort: typeof Ort, model: Blob) => {
  const session = await ort.InferenceSession.create(await model.arrayBuffer(), {
    executionProviders: ["wasm"],
  });
  requireOnnxPorts(
    session,
    "Silero VAD",
    [silero.audioInput, silero.rateInput, silero.stateInput],
    [silero.probabilityOutput, silero.stateOutput],
  );
  requireTensorShape(
    session.inputMetadata,
    silero.stateInput,
    "float32",
    silero.stateShape,
  );
  const state = new Float32Array(
    silero.stateShape.reduce<number>((size, axis) => size * axis, 1),
  );
  const input = new Float32Array(silero.contextSamples + frameSamples);
  return async (samples: Float32Array) => {
    input.set(samples, silero.contextSamples);
    const feeds = {
      [silero.audioInput]: new ort.Tensor("float32", input, [1, input.length]),
      [silero.rateInput]: new ort.Tensor(
        "int64",
        BigInt64Array.of(BigInt(silero.sampleRateHz)),
        [],
      ),
      [silero.stateInput]: new ort.Tensor("float32", state, silero.stateShape),
    };
    try {
      const results = await session.run(feeds);
      try {
        const nextState = requireFloatOutput(
          results,
          silero.stateOutput,
          silero.stateShape,
        );
        const probabilities = requireFloatOutput(
          results,
          silero.probabilityOutput,
        );
        if (probabilities.length !== 1)
          throw new Error("Silero did not return a single speech probability");
        state.set(nextState);
        input.set(samples.subarray(samples.length - silero.contextSamples), 0);
        return probabilities[0];
      } finally {
        disposeOutputs(results);
      }
    } finally {
      disposeOutputs(feeds);
    }
  };
};

const loadDictionary = async (dictionary: Blob) => {
  const expanded = dictionary
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(expanded).arrayBuffer());
};

type InitializeCommand = Extract<WorkerCommand, { type: "initialize" }>;

const loadCoreRuntime = async (runtimeBase: string, core: Blob) => {
  const coreUrl = browserWasmUrl(runtimeBase);
  const wasm = (await import(/* @vite-ignore */ coreUrl)) as CoreModule;
  await wasm.default({ module_or_path: await core.arrayBuffer() });
  return wasm;
};

const prepareAudioProcessing = async (
  command: InitializeCommand,
  ortRuntime: PreparedOrtRuntime,
) => {
  const {
    runtimeBase,
    settings,
    models,
    runtime: { files },
  } = command;
  const useMorph = settings.turn_detector === "morph";
  const coreRuntime = loadCoreRuntime(runtimeBase, files.core);
  const audioModels = loadOrt(runtimeBase, 1, ortRuntime).then((ort) =>
    Promise.all([
      createVad(ort, files.vad),
      settings.noise_cancellation_enabled
        ? coreRuntime.then((wasm) =>
            createVadPreprocessor(ort, new wasm.NoiseFrames(), files.noise),
          )
        : undefined,
    ]),
  );
  const [wasm, [vad, enhance], dictionary] = await Promise.all([
    coreRuntime,
    audioModels,
    useMorph ? loadDictionary(files.dictionary) : new Uint8Array(),
  ]);
  const core = new wasm.BrowserCore(
    command.session,
    useMorph,
    settings.interim_result_enabled,
    models.interim ? Number(settings.nemotronLatency) : 0,
    Uint32Array.of(
      settings.segment_start_speech_ms,
      settings.interim_result_silence_ms,
      settings.turn_check_silence_ms,
    ),
    dictionary,
    settings.turn_rerecognize_full_on_complete,
  );
  return { core, vad, enhance };
};

const initialize = async (command: InitializeCommand) => {
  const { runtimeBase, settings, models } = command;
  const enhanceAsr = settings.noise_cancellation_target === "vad_and_asr";
  let activeAsr: Promise<void> | null = null;
  let fatal: Error | undefined;
  const fail = (cause: unknown) => {
    if (fatal) return;
    fatal = cause instanceof Error ? cause : new Error(String(cause));
    asr.close(fatal);
    scope.postMessage({ type: "fatal", detail: fatal.message });
  };
  const asr = new WorkerSession<AsrCommand, AsrReply | void>(
    new Worker(spaceAssetUrl(asrWorkerUrl, runtimeBase), { type: "module" }),
    undefined,
    fail,
  );
  const { paths, files } = command.runtime;
  const ort = { paths, wasm: files.wasm };
  const [{ core, vad, enhance }] = await Promise.all([
    prepareAudioProcessing(command, ort),
    asr.send({
      type: "initialize",
      runtimeBase,
      models,
      settings,
      ort,
      core: files.core,
    }),
  ]).catch((error: unknown) => {
    asr.close();
    throw error;
  });

  const transcribe = async (id: bigint): Promise<AsrReply> => {
    let result: AsrReply = {
      transcript: { pieces: [], timestamps: [] },
      elapsedMs: 0,
    };
    for (
      let step = core.nextInference(id);
      step;
      step = core.nextInference(id)
    ) {
      const reply = await asr.send(step.command, step.transfer);
      if (!reply) throw new Error("Missing ASR result");
      result = {
        transcript: reply.transcript,
        elapsedMs: result.elapsedMs + reply.elapsedMs,
      };
    }
    return result;
  };

  const dispatch = () => {
    if (fatal) throw fatal;
    for (let result = core.takeResult(); result; result = core.takeResult()) {
      scope.postMessage({
        type: "result",
        result: JSON.parse(result) as WorkerResult,
      });
    }
    if (activeAsr) return;
    const request = core.takeRequest();
    if (request !== undefined) activeAsr = complete(request);
  };

  const complete = async (id: bigint) => {
    try {
      const reply = await transcribe(id).catch((error: unknown) => {
        if (fatal || !(error instanceof WorkerCommandError)) throw error;
        if (core.failRequest(id, error.message)) {
          scope.postMessage({ type: "asrError", detail: error.message });
        }
        return undefined;
      });
      if (reply) {
        const { transcript, elapsedMs } = reply;
        core.finish(
          id,
          transcript.pieces,
          Float32Array.from(transcript.timestamps),
          Float32Array.from(
            transcript.durations ?? [],
            (duration) => duration ?? Number.NaN,
          ),
          Math.round(elapsedMs),
        );
      }
      activeAsr = null;
      dispatch();
    } catch (error) {
      activeAsr = null;
      fail(error);
    }
  };

  const handleFrame = async (frame: Float32Array) => {
    if (fatal) throw fatal;
    // UL-UNAS introduces one hop of delay. Keep VAD and ASR samples aligned.
    const { raw, enhanced } = enhance
      ? await enhance(frame)
      : { raw: frame, enhanced: frame };
    const probability = await vad(enhanced);
    core.pushVadFrame(enhanceAsr ? enhanced : raw, probability);
    dispatch();
    return probability;
  };

  return {
    async audio(samples: Float32Array) {
      if (samples.length % frameSamples !== 0)
        throw new Error("Incomplete audio frame");
      let probability = 0;
      for (let offset = 0; offset < samples.length; offset += frameSamples) {
        probability = await handleFrame(
          samples.subarray(offset, offset + frameSamples),
        );
      }
      scope.postMessage({ type: "vad", probability });
    },
    async flush() {
      if (enhance) await handleFrame(new Float32Array(frameSamples));
      core.flush();
      dispatch();
      while (activeAsr) await activeAsr;
      if (fatal) throw fatal;
    },
  };
};

let recognition: Awaited<ReturnType<typeof initialize>> | undefined;
listenForWorkerCommands(async (command: WorkerCommand) => {
  if (command.type === "initialize") {
    recognition = await initialize(command);
    return;
  }
  if (!recognition) throw new Error("Recognition model is not ready");
  if (command.type === "audio") return recognition.audio(command.samples);
  return recognition.flush();
});
