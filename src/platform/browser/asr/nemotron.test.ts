import { Tensor } from "onnxruntime-web";
import type * as Ort from "onnxruntime-web";
import { expect, it, vi } from "vitest";

import { loadNemotron } from "./nemotron";
import { modelContracts } from "../../../lib/model-contracts.generated";

it("feeds the WASM cache arrays directly to the next encoder window after disposing their tensors", async () => {
  const { architecture, exports, latencies } = modelContracts.nemotron;
  const { encoder: enc, predictor: pred, joiner: join } = architecture;
  const spec = exports.japaneseFineTuned;
  const vocabularySize = 3;
  const frames = latencies["80"].windowFrames;
  const channelShape = [
    1,
    architecture.cacheLayers,
    spec.cacheChannelFrames,
    architecture.encoderWidth,
  ];
  const timeShape = [
    1,
    architecture.cacheLayers,
    architecture.encoderWidth,
    architecture.cacheTimeFrames,
  ];
  const float = (shape: number[]) =>
    new Tensor(
      "float32",
      new Float32Array(shape.reduce((size, axis) => size * axis, 1)),
      shape,
    );
  const int64 = (value: bigint) =>
    new Tensor("int64", BigInt64Array.of(value), [1]);
  const nextChannel = float(channelShape);
  const nextTime = float(timeShape);
  const channelData = nextChannel.data as Float32Array;
  const timeData = nextTime.data as Float32Array;
  channelData[0] = 1.25;
  timeData[timeData.length - 1] = -2.5;

  const session = (
    inputNames: string[],
    outputNames: string[],
    run: Ort.InferenceSession["run"],
  ) => ({
    inputNames,
    outputNames,
    inputMetadata: inputNames.map((name) => ({
      name,
      isTensor: true,
      type: "float32",
      shape: [],
    })),
    outputMetadata: outputNames.map((name) => ({
      name,
      isTensor: true,
      type: "float32",
      shape: [],
    })),
    run,
  });
  const encode = vi.fn(async (feeds: Record<string, Ort.Tensor>) => {
    if (encode.mock.calls.length === 2) {
      expect(nextChannel.location).toBe("none");
      expect(nextTime.location).toBe("none");
      expect(feeds[enc.channelCache].data).toBe(channelData);
      expect(feeds[enc.timeCache].data).toBe(timeData);
      expect((feeds[enc.channelCache].data as Float32Array)[0]).toBe(1.25);
      expect((feeds[enc.timeCache].data as Float32Array).at(-1)).toBe(-2.5);
      expect(feeds[enc.channelCacheLength].data[0]).toBe(1n);
    }
    const firstWindow = encode.mock.calls.length === 1;
    return {
      [enc.encoded]: float([1, architecture.encoderWidth, 1]),
      [enc.encodedLength]: int64(1n),
      [enc.nextChannelCache]: firstWindow ? nextChannel : float(channelShape),
      [enc.nextTimeCache]: firstWindow ? nextTime : float(timeShape),
      [enc.nextChannelCacheLength]: int64(1n),
    };
  });
  const predictor = () =>
    float([architecture.predictorLayers, 1, architecture.predictorWidth]);
  const create = vi
    .fn()
    .mockResolvedValueOnce(
      session(
        [
          enc.features,
          enc.length,
          enc.channelCache,
          enc.timeCache,
          enc.channelCacheLength,
        ],
        [
          enc.encoded,
          enc.encodedLength,
          enc.nextChannelCache,
          enc.nextTimeCache,
          enc.nextChannelCacheLength,
        ],
        encode,
      ),
    )
    .mockResolvedValueOnce(
      session(
        [pred.token, pred.length, pred.hidden, pred.cell],
        [pred.prediction, pred.nextHidden, pred.nextCell],
        async () => ({
          [pred.prediction]: float([1, architecture.predictorWidth, 1]),
          [pred.nextHidden]: predictor(),
          [pred.nextCell]: predictor(),
        }),
      ),
    )
    .mockResolvedValueOnce(
      session([join.encoded, join.prediction], [join.logits], async () => ({
        [join.logits]: float([1, vocabularySize]),
      })),
    );

  class Decoder {
    cursor = 0;
    frame() {
      return this.cursor;
    }
    label() {
      return spec.blankId;
    }
    pushLogits() {
      this.cursor++;
      return false;
    }
    transcript() {
      return "{}";
    }
    free() {}
  }

  const content = new Blob();
  const key = new TextEncoder().encode(
    modelContracts.nemotron.japaneseLatenciesMetadataKey,
  );
  const value = new TextEncoder().encode(Object.keys(latencies).join(","));
  const metadata = Uint8Array.of(
    0x0a,
    key.length,
    ...key,
    0x12,
    value.length,
    ...value,
  );
  const encoder = new Blob([Uint8Array.of(0x72, metadata.length), metadata]);
  const tokens = new Blob([
    Array.from({ length: vocabularySize }, (_, i) =>
      i === spec.blankId
        ? modelContracts.blankToken + " " + i
        : "t" + i + " " + i,
    ).join("\n"),
  ]);
  const model = await loadNemotron(
    { Tensor, InferenceSession: { create } } as unknown as typeof Ort,
    { encoder, decoder: content, joiner: content, tokens },
    Decoder,
    "80",
  );
  expect(create.mock.calls[0][1]).toMatchObject({
    freeDimensionOverrides: {
      [modelContracts.nemotron.japaneseWindowDimension]: frames,
    },
  });
  const stream = model.newStream();
  const window = {
    features: new Float32Array(frames * architecture.featureBins),
    frames,
  };
  await model.push(stream, [window, window]);
  expect(encode).toHaveBeenCalledTimes(2);
  expect(stream.search.frame()).toBe(2);
});
