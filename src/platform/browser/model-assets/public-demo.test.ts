import { afterEach, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.resetModules();
});

it.each([
  ["test", "", ""],
  ["public-space", "./private-kanaria/", "./private-nemotron/"],
])(
  "downloads only Kanaria and Japanese Nemotron without credentials in %s mode",
  async (mode, kanariaUrl, nemotronUrl) => {
    vi.stubEnv("MODE", mode);
    vi.stubEnv("VITE_PARAPPER_KANARIA_URL", kanariaUrl);
    vi.stubEnv("VITE_PARAPPER_NEMOTRON_JA_URL", nemotronUrl);
    vi.stubEnv("VITE_PARAPPER_HF_MODEL_REVISION", "invalid-legacy-revision");
    const fetchFile = vi.fn(
      async (_url: string, _options: RequestInit) => new Response("model file"),
    );
    vi.stubGlobal("fetch", fetchFile);
    const { downloadBrowserModel } = await import("./model-download");
    const { browserModes, downloadsForMode, downloadSize, modelCatalog } =
      await import("./model-catalog");
    const signal = new AbortController().signal;
    const releases = [
      "https://huggingface.co/Parakeet-Inc/kanaria/resolve/ead5e7489283b69b7d3ee5657c41695cadeacaa4/onnx/v1_0/",
      "https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese/resolve/dffdb11fba3b2c2431e67a2e9fcbf743861d841b/onnx/v0_1/",
    ];

    expect(browserModes.map(downloadsForMode)).toEqual([
      ["kanaria"],
      ["kanaria", "nemotron-ja"],
    ]);
    expect(Object.keys(modelCatalog)).toEqual(["kanaria", "nemotron-ja"]);
    const models = downloadsForMode(browserModes[1]);
    expect(downloadSize(models, new Set())).toBe(956_366_210);
    for (const id of models) {
      await downloadBrowserModel(id, signal);
    }
    expect(fetchFile.mock.calls).toEqual(
      releases.flatMap((directory) =>
        ["tokens.txt", "encoder.q8.onnx", "decoder.onnx", "joiner.onnx"].map(
          (file) => [
            directory + file,
            { signal, credentials: "omit", cache: "no-store" },
          ],
        ),
      ),
    );
  },
);
