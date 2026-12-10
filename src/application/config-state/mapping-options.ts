import { modelContracts } from "../../lib/model-contracts.generated";
import { DEFAULT_STT_PROFILE_ID } from "../stt-profiles/stt-profiles";
import type {
  LocalTranslationModel,
  ParapperConfig,
  TranslationLanguage,
} from "../types";

export const translationLanguageOptions: {
  value: TranslationLanguage;
  label: string;
}[] = [
  { value: "en", label: "English" },
  { value: "ja", label: "Japanese" },
];

const englishLanguageNames = new Intl.DisplayNames("en", { type: "language" });
export const recognitionLanguageOptions = [
  ...translationLanguageOptions,
  ...modelContracts.asrLanguageCodes
    .filter((code) => code !== "en" && code !== "ja")
    .map((code) => ({
      value: code,
      label: englishLanguageNames.of(code) ?? code,
    }))
    .sort((left, right) => left.label.localeCompare(right.label, "en")),
];

export const DEFAULT_LOCAL_TRANSLATION_MODEL: LocalTranslationModel = "lfm2_q4";

export const localTranslationModelOptions: {
  value: LocalTranslationModel;
  label: string;
}[] = [
  {
    value: "lfm2_q4",
    label: "LFM2-350M-ENJP-MT-ONNX / ONNX Community Q4",
  },
  {
    value: "cat_translate_0_8b_q4_k_quant",
    label: "CAT-Translate 0.8B ONNX Q4 block16",
  },
];

export const makeId = (prefix: string) =>
  `${prefix}-${globalThis.crypto?.randomUUID?.() ?? Date.now().toString(36)}`;

export const mappingSourceId = (config: ParapperConfig, actual: string) =>
  actual === "legacy-single-source" &&
  !config.stt_profiles?.length &&
  !config.capture_endpoint
    ? DEFAULT_STT_PROFILE_ID
    : actual;
