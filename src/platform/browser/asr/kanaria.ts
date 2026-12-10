import type * as Ort from "onnxruntime-web";

import { requireOnnxPorts, requireTensorShape } from "./onnx-contract";
import type { AsrHotword } from "../../../application/types";
import { modelContracts } from "../../../lib/model-contracts.generated";
import type { ModelBundle } from "../model-assets/model-store";

const { kanaria: contract, blankToken } = modelContracts;
const contextSize = contract.initialContext.length;
const width = contract.projectionWidth;

export type BrowserTranscript = {
  pieces: string[];
  timestamps: number[];
  durations?: (number | null)[];
};

type DecoderSearch = {
  contexts(): BigInt64Array<ArrayBuffer>;
  pushLogits(logits: Float32Array): void;
  reset(): void;
  finish(): string;
  free(): void;
};

export type KanariaDecoderConstructor = new (
  tokens: string,
  accurate: boolean,
  hotwords: string,
) => DecoderSearch;

export const runtimeOptions = {
  executionProviders: ["wasm"],
  graphOptimizationLevel: "all",
} as const;

export function parseIndexedTokens(text: string) {
  const lines = text.trimEnd().split(/\r?\n/);
  const tokens = Array<string>(lines.length);
  for (const line of lines) {
    const split = line.lastIndexOf(" ");
    const id = line.slice(split + 1);
    const index = Number(id);
    if (
      split < 1 ||
      !/^\d+$/.test(id) ||
      index >= tokens.length ||
      tokens[index] !== undefined
    ) {
      throw new Error("Invalid indexed token table");
    }
    tokens[index] = line.slice(0, split).replaceAll("▁", " ");
  }
  return tokens;
}

export function parseTokens(text: string) {
  const tokens = parseIndexedTokens(text);
  if (tokens[contract.blankId] !== blankToken)
    throw new Error("Kanaria blank token must be ID 0");
  return tokens;
}

export function disposeOutputs(outputs: Record<string, Ort.Tensor>) {
  for (const tensor of Object.values(outputs)) tensor.dispose();
}

export async function loadKanaria(
  ort: typeof Ort,
  model: ModelBundle,
  Decoder: KanariaDecoderConstructor,
  {
    accurate = false,
    hotwords = [],
  }: {
    accurate?: boolean;
    hotwords?: readonly AsrHotword[];
  } = {},
) {
  const tokens = parseTokens(await model.tokens.text());
  const search = new Decoder(
    JSON.stringify(tokens),
    accurate,
    JSON.stringify(hotwords),
  );
  const sessions: Ort.InferenceSession[] = [];
  try {
    for (const part of ["encoder", "decoder", "joiner"] as const) {
      sessions.push(
        await ort.InferenceSession.create(await model[part].arrayBuffer(), {
          ...runtimeOptions,
        }),
      );
    }
    const [encoder, decoder, joiner] = sessions;
    const encoderOutputs = [
      contract.encoderOutput,
      contract.encoderLengthOutput,
    ];
    requireOnnxPorts(
      encoder,
      "Kanaria encoder",
      [contract.featureInput, contract.featureLengthInput],
      encoder.outputNames.includes(contract.encoderFeaturesOutput)
        ? [...encoderOutputs, contract.encoderFeaturesOutput]
        : encoderOutputs,
    );
    requireOnnxPorts(
      decoder,
      "Kanaria predictor",
      [contract.predictorInput],
      [contract.predictorOutput],
    );
    requireOnnxPorts(
      joiner,
      "Kanaria joiner",
      [contract.encoderOutput, contract.predictorOutput],
      [contract.joinerOutput],
    );
    requireTensorShape(
      encoder.inputMetadata,
      contract.featureInput,
      "float32",
      [1, null, contract.featureBins],
    );
    requireTensorShape(
      encoder.outputMetadata,
      contract.encoderOutput,
      "float32",
      [1, null, width],
    );
    requireTensorShape(
      decoder.inputMetadata,
      contract.predictorInput,
      "int64",
      [null, contextSize],
    );
    requireTensorShape(
      joiner.inputMetadata,
      contract.encoderOutput,
      "float32",
      [null, width],
    );
    requireTensorShape(
      joiner.inputMetadata,
      contract.predictorOutput,
      "float32",
      [null, width],
    );
    requireTensorShape(
      joiner.outputMetadata,
      contract.joinerOutput,
      "float32",
      [null, tokens.length],
    );

    const predict = async (contexts: BigInt64Array<ArrayBuffer>) => {
      const rows = contexts.length / contextSize;
      const y = new ort.Tensor("int64", contexts, [rows, contextSize]);
      try {
        const output = await decoder.run({ [contract.predictorInput]: y });
        try {
          if (output[contract.predictorOutput].data.length !== rows * width)
            throw new Error("Invalid Kanaria decoder width");
          return Float32Array.from(
            output[contract.predictorOutput].data as Float32Array,
          );
        } finally {
          disposeOutputs(output);
        }
      } finally {
        y.dispose();
      }
    };

    const scoreFrame = async (
      frame: Float32Array,
      predictions: Float32Array,
    ) => {
      const rows = predictions.length / width;
      const frames = new Float32Array(rows * width);
      for (let row = 0; row < rows; row++) frames.set(frame, row * width);
      const encoder_out = new ort.Tensor("float32", frames, [rows, width]);
      const decoder_out = new ort.Tensor("float32", predictions, [rows, width]);
      try {
        const output = await joiner.run({
          [contract.encoderOutput]: encoder_out,
          [contract.predictorOutput]: decoder_out,
        });
        try {
          const logits = output[contract.joinerOutput].data as Float32Array;
          if (logits.length !== rows * tokens.length) {
            throw new Error("Kanaria token count differs from joiner output");
          }
          search.pushLogits(logits);
        } finally {
          disposeOutputs(output);
        }
      } finally {
        encoder_out.dispose();
        decoder_out.dispose();
      }
    };

    const decode = async (encoded: Float32Array, frames: number) => {
      const cache = new Map<string, Float32Array>();
      for (let frame = 0; frame < frames; frame++) {
        const contexts = search.contexts();
        const rows = contexts.length / contextSize;
        const keys: string[] = [];
        const missing: bigint[] = [];
        const missingKeys: string[] = [];
        for (let row = 0; row < rows; row++) {
          const context = contexts.subarray(
            row * contextSize,
            (row + 1) * contextSize,
          );
          const key = context.join(":");
          keys.push(key);
          if (!cache.has(key)) {
            missing.push(...context);
            missingKeys.push(key);
          }
        }
        if (missing.length) {
          const values = await predict(BigInt64Array.from(missing));
          for (const [row, key] of missingKeys.entries()) {
            cache.set(key, values.subarray(row * width, (row + 1) * width));
          }
        }
        const predictions = new Float32Array(rows * width);
        for (const [row, key] of keys.entries())
          predictions.set(cache.get(key)!, row * width);
        await scoreFrame(
          encoded.subarray(frame * width, (frame + 1) * width),
          predictions,
        );
      }
      return JSON.parse(search.finish()) as BrowserTranscript;
    };

    const recognize = async (features: Float32Array, frames: number) => {
      if (frames === 0) return { pieces: [], timestamps: [] };
      const x = new ort.Tensor("float32", features, [
        1,
        frames,
        contract.featureBins,
      ]);
      const x_lens = new ort.Tensor(
        "int64",
        BigInt64Array.of(BigInt(frames)),
        [1],
      );
      const encoded = await (async () => {
        try {
          return await encoder.run(
            {
              [contract.featureInput]: x,
              [contract.featureLengthInput]: x_lens,
            },
            encoderOutputs,
          );
        } finally {
          x.dispose();
          x_lens.dispose();
        }
      })();
      try {
        const enc = encoded[contract.encoderOutput];
        const count = Number(encoded[contract.encoderLengthOutput].data[0]);
        if (
          enc.dims.length !== 3 ||
          enc.dims[0] !== 1 ||
          enc.dims[2] !== width ||
          !Number.isSafeInteger(count) ||
          count < 0 ||
          count > enc.dims[1]
        ) {
          throw new Error("Invalid Kanaria encoder shape");
        }
        const values = enc.data as Float32Array;
        return await decode(values, count);
      } catch (error) {
        search.reset();
        throw error;
      } finally {
        disposeOutputs(encoded);
      }
    };
    return recognize;
  } catch (error) {
    search.free();
    await Promise.allSettled(sessions.map((session) => session.release()));
    throw error;
  }
}
