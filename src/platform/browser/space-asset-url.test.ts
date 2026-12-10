import { expect, it } from "vitest";

import { spaceAssetUrl } from "./space-asset-url";

const page = "https://demo.static.hf.space/site/index.html?__sign=fixture";

it("carries the Space ticket from the page through the runtime base to an asset", () => {
  const runtime = spaceAssetUrl("./runtime/", page);
  const asset = spaceAssetUrl("worklet.js?v=2", runtime);

  expect(asset.href).toBe(
    "https://demo.static.hf.space/site/runtime/worklet.js?v=2&__sign=fixture",
  );
});

it.each([
  ["https://huggingface.co/model", page],
  ["https://other.static.hf.space/worker.js", page],
  ["https://demo.static.hf.space:8443/worker.js", page],
  ["/worker.js", "https://demo.example/?__sign=fixture"],
  ["/worker.js", "http://demo.static.hf.space/?__sign=fixture"],
  ["/worker.js", "https://demo.static.hf.space/"],
])(
  "leaves the asset URL %s unsigned when the ticket does not apply",
  (asset, base) => {
    expect(spaceAssetUrl(asset, base).href).toBe(new URL(asset, base).href);
  },
);
