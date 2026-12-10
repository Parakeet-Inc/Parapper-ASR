import type * as Ort from "onnxruntime-web";

import { spaceAssetUrl } from "../space-asset-url";

// ORT applies this deadline to WASM initialization, including its pthread
// startup. Model loading and inference are outside this deadline.
const wasmInitializationTimeoutMs = 45_000;
export const browserAsrThreadLimit = 4;

export type WasmPaths = { mjs: string; wasm: string };
export type PreparedOrtRuntime = { paths: WasmPaths; wasm: Blob };

const availableThreads = (maxThreads: number) =>
  globalThis.crossOriginIsolated
    ? Math.max(1, Math.min(maxThreads, navigator.hardwareConcurrency || 1))
    : 1;

const wasmStartupTimeout = () =>
  new Error(
    `WebAssembly backend initializing failed due to timeout: ${wasmInitializationTimeoutMs}ms`,
  );

async function importRuntimeModule(url: URL): Promise<unknown> {
  let timeout: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      import(/* @vite-ignore */ url.href),
      new Promise<never>((_, reject) => {
        timeout = setTimeout(
          () => reject(wasmStartupTimeout()),
          wasmInitializationTimeoutMs,
        );
      }),
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

const standardWasmPaths = (runtimeBase: string): WasmPaths => ({
  mjs: spaceAssetUrl("ort-wasm-simd-threaded.mjs", runtimeBase).href,
  wasm: spaceAssetUrl("ort-wasm-simd-threaded.wasm", runtimeBase).href,
});

export async function selectOrtRuntime(
  runtimeBase: string,
): Promise<WasmPaths> {
  const standard = standardWasmPaths(runtimeBase);
  const loader = (await importRuntimeModule(new URL(standard.mjs))) as {
    selectRelaxedWasm?: (threads: number) => WasmPaths | undefined;
  };
  return (
    loader.selectRelaxedWasm?.(availableThreads(browserAsrThreadLimit)) ??
    standard
  );
}

export const loadOrt = async (
  runtimeBase: string,
  maxThreads: number,
  { paths, wasm }: PreparedOrtRuntime,
) => {
  const ortUrl = spaceAssetUrl("ort.wasm.min.mjs", runtimeBase);
  // ORT starts its initialization deadline after importing the WASM glue.
  // Apply a deadline to that import as well.
  const [runtime, , bytes] = await Promise.all([
    importRuntimeModule(ortUrl),
    importRuntimeModule(new URL(paths.mjs)),
    wasm.arrayBuffer(),
  ]);
  const ort = runtime as typeof Ort;
  ort.env.wasm.wasmPaths = paths;
  ort.env.wasm.wasmBinary = bytes;
  ort.env.wasm.numThreads = availableThreads(maxThreads);
  ort.env.wasm.initTimeout = wasmInitializationTimeoutMs;
  return ort;
};
