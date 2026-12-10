import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { gunzipSync } from "node:zlib";
import { Tensor } from "onnxruntime-web";
import { createServer } from "vite";

const runtime = fileURLToPath(
  new URL("../dist-browser/runtime/", import.meta.url),
);
const { wasm: binding, worklet } = JSON.parse(
  await readFile(join(runtime, "build-assets.json"), "utf8"),
);
assert.match(binding, /^parapper_web_[0-9a-f]{20}\.js$/);
assert.match(worklet, /^pcm-worklet-[0-9a-f]{20}\.js$/);
await readFile(join(runtime, worklet));
const {
  default: initialize,
  BrowserCore,
  KanariaDecoder,
} = await import(pathToFileURL(join(runtime, binding)));
await initialize({
  module_or_path: await readFile(
    join(runtime, binding.replace(/\.js$/, "_bg.wasm")),
  ),
});
const dictionary = gunzipSync(
  await readFile(join(runtime, "system.wasm.dic.gz")),
);

const sourceLoader = await createServer({
  root: fileURLToPath(new URL("../", import.meta.url)),
  configFile: false,
  optimizeDeps: { noDiscovery: true, include: [] },
  server: { middlewareMode: true, hmr: false, watch: null },
  appType: "custom",
});
const { loadKanaria } = await sourceLoader
  .ssrLoadModule("/src/platform/browser/asr/kanaria.ts")
  .finally(() => sourceLoader.close());

function tensorSession(inputs, outputs, run) {
  const metadata = (ports) =>
    ports.map(([name, type, shape]) => ({ name, type, shape, isTensor: true }));
  return {
    inputNames: inputs.map(([name]) => name),
    outputNames: outputs.map(([name]) => name),
    inputMetadata: metadata(inputs),
    outputMetadata: metadata(outputs),
    run,
    release: async () => {},
  };
}

function transducerWithFailingJoiner(initialContext) {
  let selectedToken;
  let frame;
  const encoder = tensorSession(
    [
      ["x", "float32", [1, "T", 80]],
      ["x_lens", "int64", [1]],
    ],
    [
      ["encoder_out", "float32", [1, "T", 512]],
      ["encoder_out_lens", "int64", [1]],
    ],
    async ({ x }) => {
      selectedToken = x.data[0];
      frame = 0;
      return {
        encoder_out: new Tensor(
          "float32",
          new Float32Array(2 * 512),
          [1, 2, 512],
        ),
        encoder_out_lens: new Tensor("int64", BigInt64Array.of(2n), [1]),
      };
    },
  );
  const decoder = tensorSession(
    [["y", "int64", ["N", 2]]],
    [["decoder_out", "float32", ["N", 512]]],
    async ({ y }) => {
      if (frame === 0) assert.deepEqual([...y.data], initialContext);
      return {
        decoder_out: new Tensor("float32", new Float32Array(y.dims[0] * 512), [
          y.dims[0],
          512,
        ]),
      };
    },
  );
  const joiner = tensorSession(
    [
      ["encoder_out", "float32", ["N", 512]],
      ["decoder_out", "float32", ["N", 512]],
    ],
    [["logit", "float32", ["N", 3]]],
    async ({ encoder_out }) => {
      const second = frame++ === 1;
      if (second && selectedToken === 1)
        throw new Error("Injected ONNX joiner allocation failure");
      const rows = encoder_out.dims[0];
      const scores = new Float32Array(rows * 3).fill(-20);
      for (let row = 0; row < rows; row++)
        scores[row * 3 + (second ? 0 : selectedToken)] = 20;
      return { logit: new Tensor("float32", scores, [rows, 3]) };
    },
  );
  const sessions = [encoder, decoder, joiner];
  return { Tensor, InferenceSession: { create: async () => sessions.shift() } };
}

for (const accurate of [false, true]) {
  test(`Kanaria drops failed-utterance tokens and timestamps (accurate ${accurate})`, async () => {
    const ort = transducerWithFailingJoiner([-1n, 0n]);
    const model = {
      tokens: new Blob(["<blk> 0\n旧 1\n新 2\n"]),
      encoder: new Blob(),
      decoder: new Blob(),
      joiner: new Blob(),
    };
    const recognize = await loadKanaria(ort, model, KanariaDecoder, {
      accurate,
    });
    const features = new Float32Array(2 * 80);
    features[0] = 1;
    await assert.rejects(
      recognize(features, 2),
      /Injected ONNX joiner allocation failure/,
    );
    features[0] = 2;
    const recovered = await recognize(features, 2);
    const clean = await recognize(features, 2);
    assert.deepEqual(clean.pieces, ["新"]);
    assert.deepEqual(clean.timestamps, [0]);
    assert.deepEqual(recovered, clean);
  });
}

function coreFor(showInterim, latency = 0) {
  return new BrowserCore(
    1,
    true,
    showInterim,
    latency,
    Uint32Array.of(96, 96, 320),
    dictionary,
  );
}

test("a failed inference leaves the next utterance able to finalize", () => {
  const core = coreFor(false);
  try {
    pushSpeech(core);
    const silence = new Float32Array(512);
    for (let index = 0; index < 12; index++) core.pushVadFrame(silence, 0.01);
    const first = core.takeRequest();
    assert.ok(first !== undefined);
    assert.equal(core.nextInference(first).command.type, "transcribe");
    assert.equal(core.failRequest(first, "test ONNX failure"), true);
    assert.equal(core.takeRequest(), undefined);
    assert.deepEqual(takeResults(core), []);

    pushSpeech(core);
    core.flush();
    const second = core.takeRequest();
    assert.ok(second !== undefined && second !== first);
    answer(core, second, "次の発話");
    const confirmation = core.takeRequest();
    if (confirmation !== undefined) answer(core, confirmation, "次の発話");
    assert.equal(core.takeRequest(), undefined);
    const finals = takeResults(core).filter((result) => result.is_final);
    assert.equal(finals.length, 1);
    assert.match(finals[0].text, /次の発話/);
  } finally {
    core.free();
  }
});

for (const completion of ["result", "error"])
  test(`shutdown discards a late Nemotron interim ${completion} and delivers the Kanaria final`, () => {
    const core = coreFor(true, 160);
    try {
      pushSpeech(core);
      const interim = core.takeRequest();
      assert.ok(
        interim !== undefined,
        "the active segment schedules a Nemotron interim",
      );
      assert.equal(core.nextInference(interim).command.type, "stream");

      core.flush();
      if (completion === "error") {
        assert.equal(
          core.failRequest(interim, "late interim inference error"),
          false,
        );
      } else {
        core.finish(
          interim,
          ["取消対象"],
          Float32Array.of(0.05),
          Float32Array.of(0.12),
          1,
        );
      }
      let requests = 0;
      for (
        let id = core.takeRequest();
        id !== undefined;
        id = core.takeRequest()
      ) {
        assert.ok(++requests <= 2);
        answer(core, id, "私たちの");
      }
      const outputs = takeResults(core);
      assert.ok(outputs.every((result) => !result.text.includes("取消対象")));
      const finals = outputs.filter((result) => result.is_final);
      assert.equal(finals.length, 1);
      assert.match(finals[0].text, /私たちの/);
      assert.equal(finals[0].source_asr_model, "kanaria_ja_local");
      assert.equal(finals[0].source_language, "japanese");
      assert.equal(finals[0].detected_language, "ja");
    } finally {
      core.free();
    }
  });

test("reports Japanese Nemotron interims at 320 ms and Kanaria finals", () => {
  const core = coreFor(true, 320);
  try {
    let windowFrames;
    for (let frame = 0; frame < 32 && windowFrames === undefined; frame++) {
      pushSpeech(core, 1);
      const interim = core.takeRequest();
      if (interim === undefined) continue;
      for (
        let step = core.nextInference(interim);
        step;
        step = core.nextInference(interim)
      ) {
        assert.equal(step.command.type, "stream");
        windowFrames ??= step.command.window?.frames;
      }
      if (windowFrames === undefined) {
        core.finish(interim, [], new Float32Array(), new Float32Array(), 1);
      } else {
        core.finish(
          interim,
          ["途中"],
          Float32Array.of(0.05),
          Float32Array.of(0.12),
          1,
        );
      }
    }
    assert.equal(windowFrames, 41);
    const previews = takeResults(core);
    assert.equal(previews.length, 1);
    assert.equal(previews[0].is_final, false);
    assert.equal(previews[0].source_asr_model_export, "japaneseFineTuned");
    assert.equal(previews[0].source_asr_latency_ms, 320);

    core.flush();
    for (
      let id = core.takeRequest();
      id !== undefined;
      id = core.takeRequest()
    ) {
      answer(core, id, "確定した発話");
    }
    const finals = takeResults(core).filter((result) => result.is_final);
    assert.equal(finals.length, 1);
    assert.equal(finals[0].source_asr_model, "kanaria_ja_local");
    assert.equal(finals[0].detected_language, "ja");
    assert.match(finals[0].text, /確定した発話/);
  } finally {
    core.free();
  }
});

for (const rerecognize of [false, true]) {
  test(`simple browser completion respects full-turn re-recognition (enabled=${rerecognize})`, () => {
    const core = new BrowserCore(
      1,
      false,
      false,
      0,
      Uint32Array.of(96, 96, 320),
      new Uint8Array(),
      rerecognize,
    );
    try {
      pushSpeech(core);
      const silence = new Float32Array(512);
      for (let index = 0; index < 12; index++) core.pushVadFrame(silence, 0.01);

      const initial = core.takeRequest();
      assert.ok(initial !== undefined, "end-of-turn silence dispatches ASR");
      answer(core, initial, "区切りの認識");

      const next = core.takeRequest();
      if (rerecognize) {
        assert.ok(
          next !== undefined,
          "enabled setting dispatches a full-turn ASR request",
        );
        assert.deepEqual(
          takeResults(core).filter((result) => result.is_final),
          [],
        );
        answer(core, next, "全文の再認識");
      } else {
        assert.equal(
          next,
          undefined,
          "disabled setting uses the initial recognition",
        );
      }

      assert.equal(core.takeRequest(), undefined);
      const finals = takeResults(core).filter((result) => result.is_final);
      assert.equal(finals.length, 1);
      assert.equal(finals[0].source_asr_model, "kanaria_ja_local");
      assert.match(
        finals[0].text,
        rerecognize ? /全文の再認識/ : /区切りの認識/,
      );
    } finally {
      core.free();
    }
  });
}

function pushSpeech(core, frameCount = 8) {
  const frame = Float32Array.from(
    { length: 512 },
    (_, sample) => 0.01 * Math.sin(sample / 8),
  );
  for (let index = 0; index < frameCount; index++)
    core.pushVadFrame(frame, 0.95);
}

function takeResults(core) {
  const outputs = [];
  for (
    let item = core.takeResult();
    item !== undefined;
    item = core.takeResult()
  )
    outputs.push(JSON.parse(item));
  return outputs;
}

function answer(core, id, phrase) {
  const first = core.nextInference(id);
  assert.ok(first, "the actual browser core scheduled inference");
  for (
    let next = core.nextInference(id);
    next !== null;
    next = core.nextInference(id)
  ) {
    assert.equal(next.command.type, "stream");
  }
  core.finish(id, [phrase], Float32Array.of(0.05), Float32Array.of(0.12), 1);
}

for (const showInterim of [false, true]) {
  test(`stopping during speech emits exactly one final (interim ${showInterim})`, () => {
    const core = coreFor(showInterim);
    try {
      pushSpeech(core);
      assert.equal(core.takeRequest(), undefined, "speech is still active");
      core.flush();
      let requests = 0;
      for (
        let id = core.takeRequest();
        id !== undefined;
        id = core.takeRequest()
      ) {
        assert.ok(++requests <= 2, "shutdown has finitely many requests");
        answer(core, id, "私たちの");
      }
      assert.ok(requests >= 1, "flush closes the actual active segment");
      const finals = takeResults(core).filter((output) => output.is_final);
      assert.equal(finals.length, 1);
      assert.match(finals[0].text, /私たちの/);
      core.flush();
      assert.equal(core.takeRequest(), undefined);
      assert.deepEqual(takeResults(core), []);
    } finally {
      core.free();
    }
  });
}
