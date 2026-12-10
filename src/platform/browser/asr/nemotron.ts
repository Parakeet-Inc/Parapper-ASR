import type * as Ort from "onnxruntime-web";

import { disposeOutputs, parseIndexedTokens, runtimeOptions } from "./kanaria";
import type { BrowserTranscript } from "./kanaria";
import { requireNemotronSessionEncoder } from "./nemotron-latency";
import { requireOnnxPorts, requireTensorShape } from "./onnx-contract";
import { nemotronLatencySpec } from "../../../application/asr/nemotron";
import type { NemotronLatencyMs } from "../../../application/asr/nemotron";
import { modelContracts } from "../../../lib/model-contracts.generated";
import type { ModelBundle } from "../model-assets/model-store";

export type FeatureWindow = { features: Float32Array; frames: number };
type Cache = {
  channel: Float32Array;
  time: Float32Array;
  length: bigint;
};
const {
  featureBins,
  encoderWidth,
  predictorWidth,
  predictorLayers,
  cacheLayers,
  cacheTimeFrames,
  encoder: enc,
  predictor: pred,
  joiner: join,
} = modelContracts.nemotron.architecture;
const spec = modelContracts.nemotron.exports.japaneseFineTuned;
const predictorShape = [predictorLayers, 1, predictorWidth];
const predictorElements = predictorLayers * predictorWidth;

const f32 = (tensor: Ort.Tensor, size: number): Float32Array => {
  const data = tensor?.type === "float32" ? tensor.data : undefined;
  if (!(data instanceof Float32Array) || data.length !== size) {
    throw new Error("Unexpected NeMo output shape");
  }
  // WASM has already copied its output to a JavaScript array. The array
  // remains usable after disposing the tensor wrapper.
  return data;
};

type PredictorState = {
  hidden: Float32Array;
  cell: Float32Array;
};
type Prediction = PredictorState & { values: Float32Array };

export type NemotronDecoderConstructor = new (tokens: string) => {
  frame(): number;
  label(): number;
  pushLogits(logits: Float32Array): boolean;
  transcript(): string;
  free(): void;
};

export async function loadNemotron(
  ort: typeof Ort,
  bundle: ModelBundle,
  Decoder: NemotronDecoderConstructor,
  latency: NemotronLatencyMs,
  prompt?: number,
) {
  await requireNemotronSessionEncoder(bundle.encoder);
  const vocabulary = parseIndexedTokens(await bundle.tokens.text());
  if (
    vocabulary.indexOf(modelContracts.blankToken) !== spec.blankId ||
    vocabulary.lastIndexOf(modelContracts.blankToken) !== spec.blankId
  ) {
    throw new Error("Invalid Japanese Nemotron blank token");
  }
  const tokens = JSON.stringify(vocabulary);
  const { windowFrames } = nemotronLatencySpec(latency);
  const channelShape = [1, cacheLayers, spec.cacheChannelFrames, encoderWidth];
  const timeShape = [1, cacheLayers, encoderWidth, cacheTimeFrames];
  const sessions: Ort.InferenceSession[] = [];
  const floatTensor = (data: Float32Array, dims: number[]) =>
    new ort.Tensor("float32", data, dims);
  const int64 = (value: bigint) =>
    new ort.Tensor("int64", BigInt64Array.of(value), [1]);
  const int32 = (value: number, dims: number[]) =>
    new ort.Tensor("int32", Int32Array.of(value), dims);
  const run = async <T>(
    session: Ort.InferenceSession,
    feeds: Record<string, Ort.Tensor>,
    read: (outputs: Record<string, Ort.Tensor>) => T | Promise<T>,
  ) => {
    try {
      const outputs = await session.run(feeds);
      try {
        return await read(outputs);
      } finally {
        disposeOutputs(outputs);
      }
    } finally {
      disposeOutputs(feeds);
    }
  };
  try {
    for (const part of ["encoder", "decoder", "joiner"] as const) {
      sessions.push(
        await ort.InferenceSession.create(
          await bundle[part].arrayBuffer(),
          part === "encoder"
            ? {
                ...runtimeOptions,
                freeDimensionOverrides: {
                  [modelContracts.nemotron.japaneseWindowDimension]:
                    windowFrames,
                },
              }
            : runtimeOptions,
        ),
      );
    }
    const [encoder, decoder, joiner] = sessions;
    const hasPrompt = encoder.inputNames.includes(enc.prompt);
    requireOnnxPorts(
      encoder,
      "Japanese Nemotron encoder",
      [
        enc.features,
        enc.length,
        enc.channelCache,
        enc.timeCache,
        enc.channelCacheLength,
        ...(hasPrompt ? [enc.prompt] : []),
      ],
      [
        enc.encoded,
        enc.encodedLength,
        enc.nextChannelCache,
        enc.nextTimeCache,
        enc.nextChannelCacheLength,
      ],
    );
    requireOnnxPorts(
      decoder,
      "Japanese Nemotron predictor",
      [pred.token, pred.length, pred.hidden, pred.cell],
      [pred.prediction, pred.nextHidden, pred.nextCell],
    );
    requireOnnxPorts(
      joiner,
      "Japanese Nemotron joiner",
      [join.encoded, join.prediction],
      [join.logits],
    );
    requireTensorShape(encoder.inputMetadata, enc.features, "float32", [
      1,
      featureBins,
      windowFrames,
    ]);
    requireTensorShape(
      encoder.inputMetadata,
      enc.channelCache,
      "float32",
      channelShape,
    );
    requireTensorShape(
      encoder.inputMetadata,
      enc.timeCache,
      "float32",
      timeShape,
    );
    requireTensorShape(encoder.outputMetadata, enc.encoded, "float32", [
      1,
      encoderWidth,
      null,
    ]);
    requireTensorShape(
      decoder.inputMetadata,
      pred.hidden,
      "float32",
      predictorShape,
    );
    requireTensorShape(
      decoder.inputMetadata,
      pred.cell,
      "float32",
      predictorShape,
    );
    requireTensorShape(joiner.inputMetadata, join.encoded, "float32", [
      1,
      encoderWidth,
      1,
    ]);
    requireTensorShape(joiner.inputMetadata, join.prediction, "float32", [
      1,
      predictorWidth,
      1,
    ]);
    if (hasPrompt && prompt === undefined) {
      throw new Error(
        "Nemotron 3.5 requires the Japanese prompt ID from the release",
      );
    }

    const predict = (label: number, state: PredictorState) =>
      run(
        decoder,
        {
          [pred.token]: int32(label, [1, 1]),
          [pred.length]: int32(1, [1]),
          [pred.hidden]: floatTensor(state.hidden, predictorShape),
          [pred.cell]: floatTensor(state.cell, predictorShape),
        },
        (out) => ({
          values: f32(out[pred.prediction], predictorWidth),
          hidden: f32(out[pred.nextHidden], predictorElements),
          cell: f32(out[pred.nextCell], predictorElements),
        }),
      );

    const decode = async (
      out: Record<string, Ort.Tensor>,
      state: ReturnType<typeof newStream>,
    ) => {
      const { dims, data } = out[enc.encoded];
      const count = Number(out[enc.encodedLength].data[0]);
      if (
        dims.length !== 3 ||
        dims[0] !== 1 ||
        dims[1] !== encoderWidth ||
        !Number.isSafeInteger(count) ||
        count < 0 ||
        count > dims[2]
      ) {
        throw new Error("Invalid NeMo encoder output");
      }
      const frame = new Float32Array(encoderWidth);
      const { search } = state;
      const firstFrame = search.frame();
      for (let cursor = 0; cursor < count; cursor++) {
        for (let feature = 0; feature < encoderWidth; feature++)
          frame[feature] = Number(data[feature * dims[2] + cursor]);
        while (search.frame() === firstFrame + cursor) {
          const guess = (state.pending ??= await predict(
            search.label(),
            state.predictor,
          ));
          const emitted = await run(
            joiner,
            {
              [join.encoded]: floatTensor(frame, [1, encoderWidth, 1]),
              [join.prediction]: floatTensor(guess.values, [
                1,
                predictorWidth,
                1,
              ]),
            },
            (joined) => {
              const logits = joined[join.logits]?.data as Float32Array;
              if (!(logits instanceof Float32Array))
                throw new Error("Unexpected Nemotron logits");
              return search.pushLogits(logits);
            },
          );
          if (emitted) {
            state.predictor = { hidden: guess.hidden, cell: guess.cell };
            state.pending = undefined;
          }
        }
      }
    };

    const newStream = () => {
      const predictor: PredictorState = {
        hidden: new Float32Array(predictorElements),
        cell: new Float32Array(predictorElements),
      };
      const cache: Cache = {
        channel: new Float32Array(
          channelShape.reduce((count, dimension) => count * dimension, 1),
        ),
        time: new Float32Array(
          timeShape.reduce((count, dimension) => count * dimension, 1),
        ),
        length: 0n,
      };
      return {
        search: new Decoder(tokens),
        predictor,
        pending: undefined as Prediction | undefined,
        cache,
      };
    };
    const push = async (
      state: ReturnType<typeof newStream>,
      windows: FeatureWindow[],
    ) => {
      for (const window of windows) {
        const cache = state.cache;
        const feeds: Record<string, Ort.Tensor> = {
          [enc.features]: floatTensor(window.features, [
            1,
            featureBins,
            window.frames,
          ]),
          [enc.length]: int64(BigInt(window.frames)),
          [enc.channelCache]: floatTensor(cache.channel, channelShape),
          [enc.timeCache]: floatTensor(cache.time, timeShape),
          [enc.channelCacheLength]: int64(cache.length),
        };
        if (hasPrompt && prompt !== undefined) {
          feeds[enc.prompt] = int64(BigInt(prompt));
        }
        await run(encoder, feeds, async (out) => {
          state.cache = {
            channel: f32(out[enc.nextChannelCache], cache.channel.length),
            time: f32(out[enc.nextTimeCache], cache.time.length),
            length: (out[enc.nextChannelCacheLength].data as BigInt64Array)[0],
          };
          await decode(out, state);
        });
      }
      return JSON.parse(state.search.transcript()) as BrowserTranscript;
    };
    return { newStream, push };
  } catch (error) {
    await Promise.allSettled(sessions.map((session) => session.release()));
    throw error;
  }
}
