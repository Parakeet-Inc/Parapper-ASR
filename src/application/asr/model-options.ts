import { modelContracts } from "../../lib/model-contracts.generated";
import type { AsrLanguage, AsrModel, AsrPrecision } from "../types";

export const asrPrecisionOptions: { label: string; value: AsrPrecision }[] = [
  { label: "int8", value: "int8" },
  { label: "int8-fp32", value: "int8_float32" },
  { label: "float32", value: "float32" },
];

type AsrModelOption = {
  labelKey: string;
  value: AsrModel;
  language: AsrLanguage;
  supportedPrecisions: AsrPrecision[];
  defaultPrecision: AsrPrecision;
  implementation:
    | "reazonspeech_k2"
    | "nemo_parakeet_tdt_ctc"
    | "nemo_parakeet_tdt"
    | "nemotron";
  capability: "completion_and_interim" | "interim_only";
};

const reazonspeechOption: AsrModelOption = {
  labelKey: "options.asrModel.reazonspeechK2V2",
  value: "reazonspeech_k2_v2",
  language: "japanese",
  supportedPrecisions: ["int8", "int8_float32", "float32"],
  defaultPrecision: "int8_float32",
  implementation: "reazonspeech_k2",
  capability: "completion_and_interim",
};

export const asrModelOptions: AsrModelOption[] = [
  {
    labelKey: "options.asrModel.kanariaJaLocal",
    value: "kanaria_ja_local",
    language: "japanese",
    supportedPrecisions: ["int8_float32"],
    defaultPrecision: "int8_float32",
    implementation: "reazonspeech_k2",
    capability: "completion_and_interim",
  },
  reazonspeechOption,
  {
    labelKey: "options.asrModel.nemoParakeetTdtCtcJa35000Int8",
    value: "nemo_parakeet_tdt_ctc_0_6b_ja_35000_int8",
    language: "japanese",
    supportedPrecisions: ["int8"],
    defaultPrecision: "int8",
    implementation: "nemo_parakeet_tdt_ctc",
    capability: "completion_and_interim",
  },
  {
    labelKey: "options.asrModel.nemoParakeetTdtV2Int8",
    value: "nemo_parakeet_tdt_0_6b_v2_int8",
    language: "english",
    supportedPrecisions: ["int8"],
    defaultPrecision: "int8",
    implementation: "nemo_parakeet_tdt",
    capability: "completion_and_interim",
  },
  {
    labelKey: "options.asrModel.nemoParakeetTdtV3Int8",
    value: "nemo_parakeet_tdt_0_6b_v3_int8",
    language: "european_multilingual",
    supportedPrecisions: ["int8"],
    defaultPrecision: "int8",
    implementation: "nemo_parakeet_tdt",
    capability: "completion_and_interim",
  },
  ...(
    [
      ["officialEnglish", "english", "nemotronEnglish"],
      ["officialMultilingual", "multilingual", "nemotronMultilingual"],
      ["japaneseFineTuned", "japanese", "nemotronJapanese"],
    ] as const
  ).map(([exportId, language, label]) => ({
    labelKey: "settings.interimAsrModel." + label,
    value: modelContracts.nemotron.models[exportId].model,
    language,
    supportedPrecisions: ["int8" as const],
    defaultPrecision: "int8" as const,
    implementation: "nemotron" as const,
    capability: "interim_only" as const,
  })),
];

export const completionAsrModelOptions = asrModelOptions.filter(
  (option) => option.capability === "completion_and_interim",
);

export const asrModelOption = (model: AsrModel) =>
  asrModelOptions.find((option) => option.value === model) ??
  reazonspeechOption;
