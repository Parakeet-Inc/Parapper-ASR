import { afterEach, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.resetModules();
});

it("downloads public Kanaria as the four official model files", async () => {
  const directory = "https://models.example/kanaria/resolve/pinned-revision";
  vi.stubEnv("VITE_PARAPPER_KANARIA_URL", directory);
  const fetchFile = vi.fn(
    async (url: string, _options: RequestInit) =>
      new Response(url.split("/").at(-1)),
  );
  vi.stubGlobal("fetch", fetchFile);
  const { downloadBrowserModel } = await import("./model-download");
  const signal = new AbortController().signal;

  const bundle = await downloadBrowserModel("kanaria", signal);

  expect(fetchFile.mock.calls).toEqual(
    [
      "tokens.txt",
      "onnx/encoder.q8.onnx",
      "onnx/decoder.onnx",
      "onnx/joiner.onnx",
    ].map((file) => [
      directory + "/" + file,
      { signal, credentials: "omit", cache: "no-store" },
    ]),
  );
  expect(await bundle.encoder.text()).toBe("encoder.q8.onnx");
});

it("downloads FP32 Japanese RNNT heads without an authentication header", async () => {
  vi.stubEnv(
    "VITE_PARAPPER_NEMOTRON_JA_URL",
    "https://models.example/ja/revision/",
  );
  const fetchFile = vi.fn(
    async (_url: string, _options?: RequestInit) => new Response("model file"),
  );
  vi.stubGlobal("fetch", fetchFile);
  const { downloadBrowserModel } = await import("./model-download");
  const signal = new AbortController().signal;

  await downloadBrowserModel("nemotron-ja", signal);
  expect(fetchFile.mock.calls.map(([url]) => url)).toEqual([
    "https://models.example/ja/revision/tokens.txt",
    "https://models.example/ja/revision/encoder.int8.onnx",
    "https://models.example/ja/revision/decoder.onnx",
    "https://models.example/ja/revision/joiner.onnx",
  ]);

  expect(fetchFile.mock.calls.every(([, options]) => !options?.headers)).toBe(
    true,
  );
});

it("resolves a Space-relative model URL without credentials", async () => {
  vi.stubEnv("VITE_PARAPPER_NEMOTRON_JA_URL", "./models/nemotron/");
  vi.stubGlobal("document", { baseURI: "https://demo.example/site/" });
  const fetchFile = vi.fn(
    async (_url: string, _options: RequestInit) => new Response("model file"),
  );
  vi.stubGlobal("fetch", fetchFile);
  const { downloadBrowserModel } = await import("./model-download");
  const signal = new AbortController().signal;

  await downloadBrowserModel("nemotron-ja", signal);

  expect(fetchFile.mock.calls).toEqual(
    ["tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.onnx"].map(
      (file) => [
        "https://demo.example/site/models/nemotron/" + file,
        { signal, credentials: "omit", cache: "no-store" },
      ],
    ),
  );
});

it.each([403, 404])(
  "reports HTTP %s without retrying against another model URL",
  async (status) => {
    const fetchFile = vi.fn(async () => new Response(null, { status }));
    vi.stubGlobal("fetch", fetchFile);
    const { downloadBrowserModel } = await import("./model-download");

    await expect(
      downloadBrowserModel("kanaria", new AbortController().signal),
    ).rejects.toThrow(`HTTP ${status}`);
    expect(fetchFile).toHaveBeenCalledTimes(1);
  },
);

it("reports received bytes while the model is still downloading without Content-Length", async () => {
  vi.stubEnv(
    "VITE_PARAPPER_NEMOTRON_JA_URL",
    "https://models.example/ja/revision/",
  );
  let stream: ReadableStreamDefaultController<Uint8Array> | undefined;
  const received: number[] = [];
  const download = vi.fn(async (url: string) => {
    if (!url.endsWith("encoder.int8.onnx")) return new Response("abc");
    return new Response(
      new ReadableStream<Uint8Array>({
        start: (controller) => {
          stream = controller;
        },
      }),
      { headers: { "Content-Type": "application/octet-stream" } },
    );
  });
  vi.stubGlobal("fetch", download);
  const { downloadBrowserModel } = await import("./model-download");
  const bundle = downloadBrowserModel(
    "nemotron-ja",
    new AbortController().signal,
    (bytes) => received.push(bytes),
  );

  const encoderBody = await vi.waitFor(() => {
    if (!stream) throw new Error("Encoder download did not start");
    return stream;
  });
  encoderBody.enqueue(Uint8Array.of(1, 2, 3, 4));
  // Observe the encoder's first bytes before releasing the rest of its body.
  try {
    await vi.waitFor(() => expect(received).toEqual([3, 4]), { timeout: 500 });
    expect(download).toHaveBeenCalledTimes(2);
  } finally {
    encoderBody.enqueue(Uint8Array.of(5, 6));
    encoderBody.close();
  }
  const { encoder } = await bundle;
  expect(received).toEqual([3, 4, 2, 3, 3]);
  expect(encoder.type).toBe("application/octet-stream");
  expect(new Uint8Array(await encoder.arrayBuffer())).toEqual(
    Uint8Array.of(1, 2, 3, 4, 5, 6),
  );
});

it("cancels the response body without downloading more files", async () => {
  vi.stubEnv(
    "VITE_PARAPPER_NEMOTRON_JA_URL",
    "https://models.example/ja/revision/",
  );
  const chunkReceived = vi.fn();
  const cancelBody = vi.fn();
  const download = vi.fn(
    async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          start: (controller) => controller.enqueue(Uint8Array.of(1, 2, 3)),
          cancel: cancelBody,
        }),
      ),
  );
  vi.stubGlobal("fetch", download);
  const { downloadBrowserModel } = await import("./model-download");
  const controller = new AbortController();
  const bundle = downloadBrowserModel(
    "nemotron-ja",
    controller.signal,
    chunkReceived,
  );

  try {
    await vi.waitFor(() => expect(chunkReceived).toHaveBeenCalledWith(3));
  } finally {
    controller.abort();
    await expect(bundle).rejects.toMatchObject({ name: "AbortError" });
  }

  expect(cancelBody).toHaveBeenCalledTimes(1);
  expect(download).toHaveBeenCalledTimes(1);
});
