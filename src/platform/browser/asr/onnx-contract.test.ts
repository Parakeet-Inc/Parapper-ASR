import { expect, it } from "vitest";

import { requireTensorShape } from "./onnx-contract";
import { modelContracts } from "../../../lib/model-contracts.generated";

const { stateInput: name, stateShape } = modelContracts.silero;

it("accepts Silero dynamic batch metadata from ONNX Runtime Web", () => {
  for (const dynamicAxis of [4294967295, -1, "batch"]) {
    expect(() =>
      requireTensorShape(
        [
          {
            name,
            isTensor: true,
            type: "float32",
            shape: [2, dynamicAxis, 128],
          },
        ],
        name,
        "float32",
        stateShape,
      ),
    ).not.toThrow();
  }
});

it("rejects a fixed Silero state shape with incompatible axes", () => {
  expect(() =>
    requireTensorShape(
      [{ name, isTensor: true, type: "float32", shape: [2, 128, 1] }],
      name,
      "float32",
      stateShape,
    ),
  ).toThrow(/model contract/);
});
