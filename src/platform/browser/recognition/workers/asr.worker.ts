import { browserAsrThreadLimit, loadOrt } from "../load-ort";
import { browserWasmUrl } from "../wasm-url";
import type { AsrCommand, AsrReply } from "./worker-protocol";
import { listenForWorkerCommands } from "./worker-session";
import {
  japaneseNemotronBaseLatency,
  nemotronLatencySpec,
} from "../../../../application/asr/nemotron";
import { modelContracts } from "../../../../lib/model-contracts.generated";
import { loadKanaria } from "../../asr/kanaria";
import type { KanariaDecoderConstructor } from "../../asr/kanaria";
import { loadNemotron } from "../../asr/nemotron";
import type { NemotronDecoderConstructor } from "../../asr/nemotron";

const kanariaProbeFrames = 24;

const japaneseNemotronPrompt = () => {
  const configured = import.meta.env.VITE_PARAPPER_NEMOTRON_JA_PROMPT;
  const prompt = configured === undefined ? undefined : Number(configured);
  if (
    prompt !== undefined &&
    (!configured?.trim() || !Number.isSafeInteger(prompt) || prompt < 0)
  )
    throw new Error("Invalid Japanese Nemotron prompt ID");
  return prompt;
};

const loadDecoders = async (runtimeBase: string, core: Blob) => {
  const wasm = await import(/* @vite-ignore */ browserWasmUrl(runtimeBase));
  await wasm.default({ module_or_path: await core.arrayBuffer() });
  return wasm as {
    KanariaDecoder: KanariaDecoderConstructor;
    NemotronDecoder: NemotronDecoderConstructor;
  };
};

const validate = async (command: Extract<AsrCommand, { type: "validate" }>) => {
  const [ort, { KanariaDecoder, NemotronDecoder }] = await Promise.all([
    loadOrt(command.runtimeBase, browserAsrThreadLimit, command.ort),
    loadDecoders(command.runtimeBase, command.core),
  ]);
  const { modelId, bundle } = command;
  if (modelId === "kanaria") {
    const recognize = await loadKanaria(ort, bundle, KanariaDecoder);
    await recognize(
      new Float32Array(kanariaProbeFrames * modelContracts.kanaria.featureBins),
      kanariaProbeFrames,
    );
    return;
  }

  const model = await loadNemotron(
    ort,
    bundle,
    NemotronDecoder,
    japaneseNemotronBaseLatency,
    japaneseNemotronPrompt(),
  );
  const stream = model.newStream();
  const { windowFrames } = nemotronLatencySpec(japaneseNemotronBaseLatency);
  try {
    await model.push(stream, [
      {
        features: new Float32Array(
          windowFrames * modelContracts.nemotron.architecture.featureBins,
        ),
        frames: windowFrames,
      },
    ]);
  } finally {
    stream.search.free();
  }
};

const initialize = async (
  command: Extract<AsrCommand, { type: "initialize" }>,
) => {
  const [ort, { KanariaDecoder, NemotronDecoder }] = await Promise.all([
    loadOrt(command.runtimeBase, browserAsrThreadLimit, command.ort),
    loadDecoders(command.runtimeBase, command.core),
  ]);
  const { interim, final } = command.models;
  const { settings } = command;
  const finalKanaria = await loadKanaria(ort, final, KanariaDecoder, {
    accurate: settings.asr_mode === "accurate",
    hotwords: settings.asr_hotwords_enabled ? settings.asr_hotwords : [],
  });
  const streaming = interim
    ? await loadNemotron(
        ort,
        interim,
        NemotronDecoder,
        settings.nemotronLatency,
        japaneseNemotronPrompt(),
      )
    : undefined;
  let stream:
    | {
        id: number;
        state: ReturnType<NonNullable<typeof streaming>["newStream"]>;
      }
    | undefined;

  return async (
    request: Extract<AsrCommand, { type: "transcribe" | "stream" }>,
  ): Promise<AsrReply> => {
    const started = performance.now();
    if (request.type === "transcribe") {
      stream?.state.search.free();
      stream = undefined;
      const { features, frames } = request.features;
      const transcript = await finalKanaria(features, frames);
      return { transcript, elapsedMs: performance.now() - started };
    }
    if (!streaming) throw new Error("Nemotron model is not ready");
    if (stream?.id !== request.streamId) {
      stream?.state.search.free();
      stream = { id: request.streamId, state: streaming.newStream() };
    }
    const transcript = await streaming.push(
      stream.state,
      request.window ? [request.window] : [],
    );
    return { transcript, elapsedMs: performance.now() - started };
  };
};

let recognize: Awaited<ReturnType<typeof initialize>> | undefined;
listenForWorkerCommands(async (command: AsrCommand) => {
  if (command.type === "validate") return validate(command);
  if (command.type === "initialize") {
    recognize = await initialize(command);
    return;
  }
  if (!recognize) throw new Error("Recognition model is not ready");
  return recognize(command);
});
