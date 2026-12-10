// This module is staged at the standard ORT glue URL by the browser build.
const relaxedDirectory = "__PARAPPER_RELAXED_ORT_DIRECTORY__";

// Relaxed integer dot product validation module from ONNX Runtime 1.27.0.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
const relaxedDotProbe = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1,
  17, 0, 65, 1, 253, 15, 65, 2, 253, 15, 65, 3, 253, 15, 253, 147, 2, 11,
]);

function runtimeUrl(path) {
  const moduleUrl = new URL(import.meta.url);
  const url = new URL(path, moduleUrl);
  url.search = moduleUrl.search;
  return url.href;
}

export function selectRelaxedWasm(threads) {
  if (!(threads > 1 && WebAssembly.validate(relaxedDotProbe))) return;
  const stem = relaxedDirectory + "/ort-wasm-relaxedsimd-threaded";
  return { mjs: runtimeUrl(stem + ".mjs"), wasm: runtimeUrl(stem + ".wasm") };
}

export default async function createOrt(options = {}) {
  const relaxed = options.wasmBinary
    ? undefined
    : selectRelaxedWasm(options.numThreads);
  if (relaxed) {
    const { default: createRelaxedOrt } = await import(relaxed.mjs);
    return createRelaxedOrt({
      ...options,
      locateFile: () => relaxed.wasm,
    });
  }

  const { default: createStandardOrt } = await import(
    runtimeUrl("ort-wasm-simd-threaded.stock.mjs")
  );
  return createStandardOrt(options);
}
