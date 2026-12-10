import type * as Ort from "onnxruntime-web";

// ORT Web may expose ONNX's dynamic dimension as an unsigned 32-bit value.
const unsignedDynamicDimension = 0xffffffff;

export function requireOnnxPorts(
  session: Ort.InferenceSession,
  label: string,
  inputs: readonly string[],
  outputs: readonly string[],
) {
  if (
    session.inputNames.length !== inputs.length ||
    !inputs.every((name) => session.inputNames.includes(name)) ||
    session.outputNames.length !== outputs.length ||
    !outputs.every((name) => session.outputNames.includes(name))
  ) {
    throw new Error(
      `${label} ONNX inputs or outputs do not match the model contract`,
    );
  }
}

export function requireTensorShape(
  values: readonly Ort.InferenceSession.ValueMetadata[],
  name: string,
  type: Ort.Tensor.Type,
  shape: readonly (number | null)[],
) {
  const value = values.find((value) => value.name === name);
  if (
    !value?.isTensor ||
    value.type !== type ||
    (value.shape.length !== 0 &&
      (value.shape.length !== shape.length ||
        value.shape.some(
          (axis, index) =>
            typeof axis === "number" &&
            axis !== -1 &&
            axis !== unsignedDynamicDimension &&
            shape[index] !== null &&
            axis !== shape[index],
        )))
  ) {
    throw new Error(`ONNX tensor ${name} does not match the model contract`);
  }
}

export function requireFloatOutput(
  outputs: Readonly<Record<string, Ort.Tensor>>,
  name: string,
  shape?: readonly number[],
): Float32Array {
  const tensor = outputs[name];
  if (
    tensor?.type !== "float32" ||
    !(tensor.data instanceof Float32Array) ||
    (shape &&
      (tensor.dims.length !== shape.length ||
        tensor.dims.some((axis, index) => axis !== shape[index])))
  ) {
    throw new Error(`ONNX output ${name} does not match the model contract`);
  }
  return tensor.data;
}
