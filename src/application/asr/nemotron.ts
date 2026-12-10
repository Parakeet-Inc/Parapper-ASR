import { modelContracts } from "../../lib/model-contracts.generated";
import type { AsrModel, AsrModelConfig } from "../types";

const nemotronModels = modelContracts.nemotron.models;
const nemotronExports = Object.keys(nemotronModels) as NemotronExportId[];
export type NemotronExportId = keyof typeof nemotronModels;
export type NemotronLatencyMs = keyof typeof modelContracts.nemotron.latencies;
export const nemotronDefaultLatency =
  `${modelContracts.nemotron.defaultLatencyMs}` as const;
export const japaneseNemotronBaseLatency =
  `${modelContracts.nemotron.japaneseFineTunedBaseLatencyMs}` as const;

export const nemotronLatencies = Object.keys(
  modelContracts.nemotron.latencies,
) as NemotronLatencyMs[];

export const nemotronLatencySpec = (latency: NemotronLatencyMs) =>
  modelContracts.nemotron.latencies[latency];

export const nemotronExportForModel = (
  model: AsrModel | undefined,
): NemotronExportId | undefined =>
  nemotronExports.find((id) => nemotronModels[id].model === model);

export const nemotronLatencyForConfig = (
  modelConfig: AsrModelConfig | null,
): NemotronLatencyMs | undefined =>
  nemotronLatencies.find(
    (value) =>
      nemotronLatencySpec(value).milliseconds ===
      modelConfig?.params?.latency_ms,
  );

export const nemotronModelConfig = (
  id: NemotronExportId,
  latency: NemotronLatencyMs,
): AsrModelConfig => ({
  model: nemotronModels[id].model,
  params: { latency_ms: nemotronLatencySpec(latency).milliseconds },
});

export const nemotronModelConfigForExport = (
  id: NemotronExportId,
  currentConfig: AsrModelConfig | null,
): AsrModelConfig =>
  nemotronModelConfig(
    id,
    nemotronLatencyForConfig(currentConfig) ?? nemotronDefaultLatency,
  );
