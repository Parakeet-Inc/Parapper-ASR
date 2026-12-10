import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  copyFile,
  mkdir,
  readFile,
  realpath,
  rm,
  writeFile,
} from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";

import { stageBrowserOrt } from "./browser-ort.mjs";

const root = await realpath(fileURLToPath(new URL("../", import.meta.url)));
const publicSpace = process.argv.includes("--public-space");
const target = path.join(root, "target");
const publicDir = path.join(target, "browser-public");
const runtime = path.join(publicDir, "runtime");
const licenses = path.join(publicDir, "licenses");
const downloads = path.join(target, "browser-downloads");
const wasmTarget = path.join(target, "browser-core");
const ort = path.join(root, "node_modules", "onnxruntime-web");
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");

await mkdir(target, { recursive: true });
if ((await realpath(target)) !== target)
  throw new Error("Browser build target must be inside the project directory");

execFileSync(
  "cargo",
  [
    "run",
    "--quiet",
    "--locked",
    "-p",
    "parapper-models",
    "--example",
    "export_model_contracts",
    "--",
    "--check",
  ],
  { cwd: root, stdio: "inherit" },
);

// Vite copies all public assets, so remove stale files from the staging directory.
try {
  const staged = await realpath(publicDir);
  if (staged !== publicDir)
    throw new Error("Browser public assets must be inside the build target");
  await rm(staged, { recursive: true });
} catch (error) {
  if (error.code !== "ENOENT") throw error;
}

for (const dir of [runtime, licenses, downloads])
  await mkdir(dir, { recursive: true });
execFileSync(
  "cargo",
  [
    "build",
    "--locked",
    "--release",
    "-p",
    "parapper-web",
    "--target",
    "wasm32-unknown-unknown",
    "--target-dir",
    wasmTarget,
  ],
  { cwd: root, stdio: "inherit" },
);
const compiledWasm = path.join(
  wasmTarget,
  "wasm32-unknown-unknown",
  "release",
  "parapper_web.wasm",
);
const bindingVersion = execFileSync("wasm-bindgen", ["--version"]);
const bindingName =
  "parapper_web_" +
  digest(Buffer.concat([bindingVersion, await readFile(compiledWasm)])).slice(
    0,
    20,
  );
execFileSync(
  "wasm-bindgen",
  [
    compiledWasm,
    "--target",
    "web",
    "--out-name",
    bindingName,
    "--out-dir",
    runtime,
    "--no-typescript",
  ],
  { cwd: root, stdio: "inherit" },
);

const ortVersion = await stageBrowserOrt(
  ort,
  runtime,
  path.join(root, "browser"),
);
const worklet = await readFile(path.join(root, "browser", "pcm-worklet.js"));
const workletName = "pcm-worklet-" + digest(worklet).slice(0, 20) + ".js";
await writeFile(path.join(runtime, workletName), worklet);
await writeFile(
  path.join(runtime, "build-assets.json"),
  JSON.stringify({
    wasm: bindingName + ".js",
    worklet: workletName,
  }),
);
await copyFile(
  path.join(root, "src-tauri", "icons", "32x32.png"),
  path.join(publicDir, "favicon.png"),
);

async function copyDownload(name, url, destination, sha256) {
  const cached = path.join(downloads, name);
  const valid = (data) => digest(data) === sha256;
  let bytes;
  try {
    bytes = await readFile(cached);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  if (!bytes || !valid(bytes)) {
    const response = await fetch(url, { signal: AbortSignal.timeout(60_000) });
    if (!response.ok)
      throw new Error(`Download failed for ${name} (HTTP ${response.status})`);
    bytes = Buffer.from(await response.arrayBuffer());
    if (!valid(bytes)) throw new Error(`SHA-256 mismatch for ${name}`);
    await writeFile(cached, bytes);
  }
  await copyFile(cached, path.join(destination, name));
}

await copyDownload(
  "silero_vad.onnx",
  "https://raw.githubusercontent.com/snakers4/silero-vad/v6.0/src/silero_vad/data/silero_vad.onnx",
  runtime,
  "597d30b3ec076608d059477bb14cfeffdf951bf5cae370d38f65d33bbfe82004",
);
await copyDownload(
  "ulunas_stream_simple.onnx",
  "https://raw.githubusercontent.com/Xiaobin-Rong/ul-unas/00f7c700da43d38347f30a6ccebd86fcbc798e07/ulunas_onnx/onnx_models/ulunas_stream_simple.onnx",
  runtime,
  "f2e804d54d6a88f4f82f44d86c9f1cf646db2509bfca935cfbfc5fcd8cbfac3b",
);
await copyDownload(
  "ul-unas-license.txt",
  "https://raw.githubusercontent.com/Xiaobin-Rong/ul-unas/00f7c700da43d38347f30a6ccebd86fcbc798e07/LICENSE",
  licenses,
  "94daad6ad643a2f79d4a111015c3415fe20c6f630b908e884edf466923724184",
);
await copyFile(
  path.join(root, "browser", "system.wasm.dic.gz"),
  path.join(runtime, "system.wasm.dic.gz"),
);
for (const name of ["AUTHORS", "BSD", "NOTICE"]) {
  await copyFile(
    path.join(root, "src-tauri", "resources", "morph", name),
    path.join(licenses, "morph-" + name + ".txt"),
  );
}
await copyFile(
  path.join(root, "browser", "runtime-licenses.txt"),
  path.join(licenses, "runtime.txt"),
);
await copyFile(path.join(root, "LICENSE"), path.join(licenses, "parapper.txt"));
const ortNotice = `onnxruntime-web-${ortVersion}-ThirdPartyNotices.txt`;
await writeFile(
  path.join(licenses, ortNotice),
  gunzipSync(await readFile(path.join(root, "browser", ortNotice + ".gz"))),
);
const rustLicenseReport = path.join(target, "browser-rust-licenses.json");
execFileSync(
  "cargo",
  [
    "about",
    "generate",
    "--locked",
    "--fail",
    "--manifest-path",
    "crates/parapper-web/Cargo.toml",
    "--config",
    "src-tauri/about.toml",
    "--target",
    "wasm32-unknown-unknown",
    "--format",
    "json",
    "--output-file",
    rustLicenseReport,
  ],
  { cwd: root, stdio: "inherit" },
);
const rustNotices = JSON.parse(await readFile(rustLicenseReport, "utf8"));
await writeFile(
  path.join(licenses, "wasm-dependencies.txt"),
  rustNotices.licenses
    .map(({ name, text, used_by: crates }) =>
      [
        name,
        ...crates.map(({ crate }) => `${crate.name} ${crate.version}`),
        text,
      ].join("\n"),
    )
    .join("\n\n"),
);
const spaceReadme = await readFile(
  path.join(
    root,
    "browser",
    publicSpace ? "space-public-readme.md" : "space-readme.md",
  ),
  "utf8",
);
await writeFile(path.join(publicDir, "README.md"), spaceReadme);
if (publicSpace) {
  for (const file of [
    "THIRD_PARTY_NOTICES.md",
    "hotword-reading/LICENSE-APACHE-2.0.txt",
    "hotword-reading/NOTICE.md",
    "morph/AUTHORS",
    "morph/BSD",
    "morph/NOTICE",
    "asr/MIT-ModernBERT-Ja-70M.txt",
    "asr/OpenMDW-1.1.txt",
  ]) {
    const destination = path.join(licenses, file);
    await mkdir(path.dirname(destination), { recursive: true });
    await copyFile(path.join(root, "public", "licenses", file), destination);
  }
}
await writeFile(
  path.join(licenses, "index.html"),
  `<!doctype html>
<meta charset="utf-8"><title>Parapper licenses</title>
<h1>Parapper licenses</h1>
<ul>
  <li><a href="parapper.txt">Parapper</a></li>
  <li><a href="runtime.txt">ONNX Runtime Web and Silero VAD</a></li>
  <li><a href="${ortNotice}">ONNX Runtime Web third-party notices</a></li>
  <li><a href="wasm-dependencies.txt">Rust WASM dependencies</a></li>
  <li><a href="javascript-dependencies.txt">JavaScript bundle dependencies</a></li>
  <li><a href="ul-unas-license.txt">UL-UNAS</a></li>
  <li>UniDic CWJ 3.1.1 (<a href="morph-AUTHORS.txt">authors</a>, <a href="morph-BSD.txt">license</a>, <a href="morph-NOTICE.txt">notice</a>)</li>
</ul>
`,
);
