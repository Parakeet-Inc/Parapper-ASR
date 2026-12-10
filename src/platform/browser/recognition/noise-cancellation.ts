import type * as Ort from "onnxruntime-web";

import { modelContracts } from "../../../lib/model-contracts.generated";
import { disposeOutputs, runtimeOptions } from "../asr/kanaria";
import {
  requireFloatOutput,
  requireOnnxPorts,
  requireTensorShape,
} from "../asr/onnx-contract";

export type NoiseFrames = {
  analyze(hop: Float32Array): Float32Array;
  synthesize(spectrum: Float32Array): Float32Array;
};

const { contract, spectrumShape, outputDelaySamples } = modelContracts.ulUnas;
const { hopSize } = contract;
const cacheTensors = [
  contract.convCache,
  contract.tfaCache,
  contract.interCache,
];

export async function createVadPreprocessor(
  ort: typeof Ort,
  frames: NoiseFrames,
  model: Blob,
) {
  const session = await ort.InferenceSession.create(
    await model.arrayBuffer(),
    runtimeOptions,
  );
  requireOnnxPorts(
    session,
    "UL-UNAS",
    [contract.spectrumInput, ...cacheTensors.map(({ input }) => input)],
    [contract.spectrumOutput, ...cacheTensors.map(({ output }) => output)],
  );
  requireTensorShape(
    session.inputMetadata,
    contract.spectrumInput,
    "float32",
    spectrumShape,
  );
  requireTensorShape(
    session.outputMetadata,
    contract.spectrumOutput,
    "float32",
    spectrumShape,
  );
  const caches = cacheTensors.map((spec) => {
    requireTensorShape(
      session.inputMetadata,
      spec.input,
      "float32",
      spec.shape,
    );
    requireTensorShape(
      session.outputMetadata,
      spec.output,
      "float32",
      spec.shape,
    );
    return {
      spec,
      state: new Float32Array(
        spec.shape.reduce<number>((size, axis) => size * axis, 1),
      ),
    };
  });
  const rawTail = new Float32Array(outputDelaySamples);

  return async (input: Float32Array) => {
    const raw = new Float32Array(input.length);
    const enhanced = new Float32Array(input.length);
    for (let offset = 0; offset < input.length; offset += hopSize) {
      const hop = input.subarray(offset, offset + hopSize);
      const feeds: Record<string, Ort.Tensor> = {
        [contract.spectrumInput]: new ort.Tensor(
          "float32",
          frames.analyze(hop),
          spectrumShape,
        ),
      };
      for (const { spec, state } of caches) {
        feeds[spec.input] = new ort.Tensor("float32", state, spec.shape);
      }
      try {
        const output = await session.run(feeds);
        try {
          const spectrum = requireFloatOutput(
            output,
            contract.spectrumOutput,
            spectrumShape,
          );
          const nextCaches = caches.map(({ spec }) =>
            requireFloatOutput(output, spec.output, spec.shape),
          );
          for (const [index, { state }] of caches.entries()) {
            state.set(nextCaches[index]);
          }
          enhanced.set(frames.synthesize(spectrum), offset);
        } finally {
          disposeOutputs(output);
        }
      } finally {
        disposeOutputs(feeds);
      }
      raw.set(rawTail, offset);
      rawTail.set(hop);
    }
    return { raw, enhanced };
  };
}
