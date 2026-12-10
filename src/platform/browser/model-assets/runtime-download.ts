import { modelContracts } from "../../../lib/model-contracts.generated";
import { selectOrtRuntime } from "../recognition/load-ort";
import type { WasmPaths } from "../recognition/load-ort";
import {
  browserRuntimeManifest,
  browserWasmBinaryUrl,
} from "../recognition/wasm-url";
import { spaceAssetUrl } from "../space-asset-url";

export type RuntimeBundle = {
  wasm: Blob;
  core: Blob;
  vad: Blob;
  noise: Blob;
  dictionary: Blob;
};

export type RecognitionRuntime = {
  paths: WasmPaths;
  files: RuntimeBundle;
};

export async function runtimeDownload(runtimeBase: string) {
  const paths = await selectOrtRuntime(runtimeBase);
  const base = new URL(runtimeBase);
  const { revision, sizes } = browserRuntimeManifest();
  const file = (url: URL) => {
    const name = decodeURIComponent(url.pathname.slice(base.pathname.length));
    const bytes = sizes[name];
    if (!bytes)
      throw new Error(`Runtime asset is missing from the build: ${name}`);
    return { url, name, bytes };
  };
  const files = {
    wasm: file(new URL(paths.wasm)),
    core: file(new URL(browserWasmBinaryUrl(runtimeBase))),
    vad: file(spaceAssetUrl(modelContracts.silero.filename, base)),
    noise: file(spaceAssetUrl(modelContracts.ulUnas.contract.filename, base)),
    dictionary: file(spaceAssetUrl("system.wasm.dic.gz", base)),
  };
  return {
    key: `${revision}:${files.wasm.name}`,
    paths,
    files,
    bytes: Object.values(files).reduce((total, item) => total + item.bytes, 0),
  };
}

export async function downloadRuntimeBundle(
  { files }: Awaited<ReturnType<typeof runtimeDownload>>,
  signal: AbortSignal,
  onBytes: (bytes: number) => void,
): Promise<RuntimeBundle> {
  const batch = new AbortController();
  const downloadSignal = AbortSignal.any([signal, batch.signal]);
  const download = async ({
    url,
    bytes,
    name,
  }: (typeof files)[keyof RuntimeBundle]) => {
    const response = await fetch(url, {
      signal: downloadSignal,
      cache: "no-store",
    });
    if (!response.ok || !response.body)
      throw new Error(`Could not download ${name} (HTTP ${response.status})`);
    const stream = response.body.pipeThrough(
      new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, controller) {
          onBytes(chunk.byteLength);
          controller.enqueue(chunk);
        },
      }),
      { signal: downloadSignal },
    );
    const blob = await new Response(stream).blob();
    signal.throwIfAborted();
    if (blob.size !== bytes)
      throw new Error(`Unexpected download size for ${name}`);
    return blob;
  };
  try {
    const [wasm, core, vad, noise, dictionary] = await Promise.all([
      download(files.wasm),
      download(files.core),
      download(files.vad),
      download(files.noise),
      download(files.dictionary),
    ]);
    return { wasm, core, vad, noise, dictionary };
  } finally {
    batch.abort();
  }
}
