import type { BrowserModeId } from "../../../application/frontend-services";
import { modelContracts } from "../../../lib/model-contracts.generated";

const publicSpace = import.meta.env.MODE === "public-space";
const releaseFiles = {
  decoder: "decoder.onnx",
  encoder: "encoder.q8.onnx",
  joiner: "joiner.onnx",
  tokens: "tokens.txt",
} as const;

const kanariaOverride = import.meta.env.VITE_PARAPPER_KANARIA_URL?.trim();
const customKanariaUrl =
  !publicSpace && kanariaOverride && !/\.tar(?:$|[?#])/i.test(kanariaOverride)
    ? kanariaOverride
    : undefined;
const customNemotronUrl = publicSpace
  ? undefined
  : import.meta.env.VITE_PARAPPER_NEMOTRON_JA_URL?.trim() || undefined;
const configuredBytes = (value: string | undefined, fallback: number) => {
  const bytes = Number(value);
  return Number.isSafeInteger(bytes) && bytes > 0 ? bytes : fallback;
};

export const modelCatalog = {
  kanaria: {
    url:
      customKanariaUrl ??
      "https://huggingface.co/Parakeet-Inc/kanaria/resolve/ead5e7489283b69b7d3ee5657c41695cadeacaa4/onnx/v1_0/",
    bytes: customKanariaUrl
      ? configuredBytes(
          import.meta.env.VITE_PARAPPER_KANARIA_BYTES,
          288_522_240,
        )
      : 287_007_395,
    files: customKanariaUrl ? modelContracts.kanaria.files : releaseFiles,
    cachePrefix: "kanaria-files:",
  },
  "nemotron-ja": {
    url:
      customNemotronUrl ??
      "https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese/resolve/dffdb11fba3b2c2431e67a2e9fcbf743861d841b/onnx/v0_1/",
    bytes: customNemotronUrl
      ? configuredBytes(
          import.meta.env.VITE_PARAPPER_NEMOTRON_JA_BYTES,
          669_361_408,
        )
      : 669_358_815,
    files: customNemotronUrl
      ? modelContracts.nemotron.exports.japaneseFineTuned.files
      : releaseFiles,
    cachePrefix: "nemotron-ja-fp32:",
  },
} as const;

export type BrowserModelId = keyof typeof modelCatalog;

export const browserModes = [
  { id: "ja-simple", final: "kanaria", interim: undefined },
  { id: "ja-streaming", final: "kanaria", interim: "nemotron-ja" },
] as const satisfies readonly {
  id: BrowserModeId;
  final: BrowserModelId;
  interim?: BrowserModelId;
}[];

export type BrowserMode = (typeof browserModes)[number];

export function downloadsForMode(mode: BrowserMode): BrowserModelId[] {
  return mode.interim ? [mode.final, mode.interim] : [mode.final];
}

export function downloadSize(
  ids: BrowserModelId[],
  installed: ReadonlySet<BrowserModelId>,
) {
  return ids.reduce(
    (bytes, id) => bytes + (installed.has(id) ? 0 : modelCatalog[id].bytes),
    0,
  );
}
