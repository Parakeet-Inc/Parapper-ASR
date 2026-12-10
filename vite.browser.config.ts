import react from "@vitejs/plugin-react";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import Icons from "unplugin-icons/vite";
import { defineConfig } from "vite";

import { browserJavascriptLicenses } from "./scripts/browser-js-licenses";

const runtimeDir = resolve(__dirname, "target/browser-public/runtime");
const runtimeFiles = JSON.parse(
  readFileSync(resolve(runtimeDir, "build-assets.json"), "utf8"),
);
const runtimeSizes: Record<string, number> = {};
const runtimeHash = createHash("sha256");
const binaries = readdirSync(runtimeDir, { recursive: true })
  .filter((name) => /\.(?:wasm|onnx|dic\.gz)$/.test(name))
  .sort();
for (const name of binaries) {
  const bytes = readFileSync(resolve(runtimeDir, name));
  const path = name.replaceAll("\\", "/");
  runtimeSizes[path] = bytes.length;
  runtimeHash
    .update(path + "\0")
    .update(createHash("sha256").update(bytes).digest());
}

export default defineConfig({
  root: resolve(__dirname, "browser"),
  base: "./",
  publicDir: resolve(__dirname, "target/browser-public"),
  define: {
    __PARAPPER_BROWSER_RUNTIME_FILES__: JSON.stringify({
      ...runtimeFiles,
      sizes: runtimeSizes,
      revision: runtimeHash.digest("hex"),
    }),
  },
  build: {
    target: "esnext",
    outDir: resolve(__dirname, "dist-browser"),
    emptyOutDir: true,
  },
  server: { fs: { allow: [__dirname] } },
  plugins: [
    react(),
    Icons({ compiler: "jsx", jsx: "react" }),
    browserJavascriptLicenses(resolve(__dirname, "browser/dependency-notices")),
  ],
});
