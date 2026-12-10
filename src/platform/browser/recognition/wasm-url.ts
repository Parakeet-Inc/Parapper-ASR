import { spaceAssetUrl } from "../space-asset-url";

declare const __PARAPPER_BROWSER_RUNTIME_FILES__: {
  readonly wasm: string;
  readonly worklet: string;
  readonly sizes: Record<string, number>;
  readonly revision: string;
};

export const browserRuntimeManifest = () => __PARAPPER_BROWSER_RUNTIME_FILES__;

export const browserWasmUrl = (runtimeBase: string) =>
  spaceAssetUrl(__PARAPPER_BROWSER_RUNTIME_FILES__.wasm, runtimeBase).href;

export const browserWasmBinaryUrl = (runtimeBase: string) =>
  spaceAssetUrl(
    __PARAPPER_BROWSER_RUNTIME_FILES__.wasm.replace(/\.js$/, "_bg.wasm"),
    runtimeBase,
  ).href;

export const browserWorkletUrl = (runtimeBase: URL) =>
  spaceAssetUrl(__PARAPPER_BROWSER_RUNTIME_FILES__.worklet, runtimeBase);
