import { createHash } from "node:crypto";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";

const standardModule = "ort-wasm-simd-threaded.mjs";
const relaxedStem = "ort-wasm-relaxedsimd-threaded";
const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");

export async function stageBrowserOrt(ort, runtime, browser) {
  const dist = join(ort, "dist");
  const { version } = JSON.parse(
    await readFile(join(ort, "package.json"), "utf8"),
  );
  const vendor = join(browser, "ort");
  const build = JSON.parse(await readFile(join(vendor, "build.json"), "utf8"));

  for (const name of [
    "ort.wasm.min.mjs",
    standardModule,
    "ort-wasm-simd-threaded.wasm",
  ]) {
    await copyFile(join(dist, name), join(runtime, name));
  }
  // Keep the JS API and compiled module at matching ORT versions.
  if (build.version !== version) return version;

  const assets = await Promise.all(
    ["mjs", "wasm"].map(async (extension) => {
      const name = relaxedStem + "." + extension;
      const bytes = gunzipSync(await readFile(join(vendor, name + ".gz")));
      if (digest(bytes) !== build.sha256[name]) {
        throw new Error(`Browser ORT artifact checksum mismatch for ${name}`);
      }
      return { name, bytes };
    }),
  );
  const revision = digest(Buffer.concat(assets.map(({ bytes }) => bytes)));
  const relaxedDirectory = "ort-no-fma-" + revision.slice(0, 20);
  const destination = join(runtime, relaxedDirectory);
  const template = await readFile(join(vendor, "ort-wasm-loader.mjs"), "utf8");
  await mkdir(destination, { recursive: true });
  await Promise.all([
    copyFile(
      join(dist, standardModule),
      join(runtime, "ort-wasm-simd-threaded.stock.mjs"),
    ),
    ...assets.map(({ name, bytes }) =>
      writeFile(join(destination, name), bytes),
    ),
  ]);
  await writeFile(
    join(runtime, standardModule),
    template.replace("__PARAPPER_RELAXED_ORT_DIRECTORY__", relaxedDirectory),
  );
  return version;
}
