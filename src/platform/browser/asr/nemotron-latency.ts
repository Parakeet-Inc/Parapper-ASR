import { readOnnxMetadata } from "./onnx-metadata";
import { modelContracts } from "../../../lib/model-contracts.generated";

export async function requireNemotronSessionEncoder(encoder: Blob) {
  const declared = await readOnnxMetadata(
    encoder,
    modelContracts.nemotron.japaneseLatenciesMetadataKey,
  ).catch(() => undefined);
  const supported = new Set(declared?.split(","));
  const expected = Object.keys(modelContracts.nemotron.latencies);
  if (!expected.every((ms) => supported.has(ms))) {
    throw new Error(
      "Download the current Nemotron model to use the shared encoder for all five latencies.",
    );
  }
}
