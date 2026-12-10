import { afterEach, expect, it, vi } from "vitest";

import { downloadRuntimeBundle, runtimeDownload } from "./runtime-download";

vi.mock("../recognition/load-ort", () => ({
  selectOrtRuntime: async (base: string) => ({
    wasm: new URL("ort.wasm", base).href,
    mjs: new URL("ort.mjs", base).href,
  }),
}));

afterEach(() => vi.unstubAllGlobals());

it("counts decoded bytes of all five runtime assets against the combined download size", async () => {
  const sizes = {
    "ort.wasm": 16,
    "core_bg.wasm": 4,
    "silero_vad.onnx": 4,
    "ulunas_stream_simple.onnx": 4,
    "system.wasm.dic.gz": 12,
  };
  vi.stubGlobal("__PARAPPER_BROWSER_RUNTIME_FILES__", {
    wasm: "core.js",
    sizes,
    revision: "test",
  });
  const streams = new Map<
    string,
    ReadableStreamDefaultController<Uint8Array>
  >();
  vi.stubGlobal(
    "fetch",
    vi.fn(
      async (url: URL) =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              streams.set(url.pathname.split("/").at(-1)!, controller);
            },
          }),
          // Fetch delivers decoded bytes, which match the original build sizes.
          { headers: { "Content-Length": "1", "Content-Encoding": "gzip" } },
        ),
    ),
  );
  const plan = await runtimeDownload("https://demo.example/runtime/");
  expect(plan.bytes).toBe(40);
  let received = 0;
  const signal = new AbortController().signal;
  const downloading = downloadRuntimeBundle(plan, signal, (bytes) => {
    received += bytes;
  });
  await vi.waitFor(() => expect(streams.size).toBe(5));
  streams.get("ort.wasm")!.enqueue(new Uint8Array(4));
  streams.get("system.wasm.dic.gz")!.enqueue(new Uint8Array(6));
  await vi.waitFor(() => expect(received).toBe(10));

  const remaining = [
    ["ort.wasm", 12],
    ["system.wasm.dic.gz", 6],
    ["core_bg.wasm", 4],
    ["silero_vad.onnx", 4],
    ["ulunas_stream_simple.onnx", 4],
  ] as const;
  for (const [file, bytes] of remaining) {
    streams.get(file)!.enqueue(new Uint8Array(bytes));
    streams.get(file)!.close();
  }
  const bundle = await downloading;
  expect(Object.values(bundle).map((blob) => blob.size)).toEqual([
    16, 4, 4, 4, 12,
  ]);
  expect(received).toBe(plan.bytes);
});
