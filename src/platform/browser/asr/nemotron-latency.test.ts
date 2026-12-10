import { afterEach, expect, it, vi } from "vitest";

import { requireNemotronSessionEncoder } from "./nemotron-latency";

afterEach(() => vi.unstubAllGlobals());

function encoderWithLatencies(latencies: string) {
  // ModelProto.graph (field 7) is a length-delimited block, followed by
  // metadata_props (field 14) containing a StringStringEntryProto.
  const graph = new Uint8Array(65536);
  const key = new TextEncoder().encode("supported_chunk_sizes_ms");
  const value = new TextEncoder().encode(latencies);
  const metadata = new Uint8Array([
    0x0a,
    key.length,
    ...key,
    0x12,
    value.length,
    ...value,
  ]);
  return new Blob([
    new Uint8Array([0x3a, 0x80, 0x80, 0x04]),
    graph,
    new Uint8Array([0x72, metadata.length]),
    metadata,
  ]);
}

it("requires all five session latencies and never fetches a graph patch", async () => {
  const fetch = vi.fn();
  vi.stubGlobal("fetch", fetch);
  const fixedWindowEncoder = new Blob([new Uint8Array([0x3a, 0])]);
  for (const encoder of [fixedWindowEncoder, encoderWithLatencies("160")]) {
    await expect(requireNemotronSessionEncoder(encoder)).rejects.toThrow(
      "Download the current Nemotron model",
    );
  }
  await expect(
    requireNemotronSessionEncoder(encoderWithLatencies("80,160,320,560,1120")),
  ).resolves.toBeUndefined();
  expect(fetch).not.toHaveBeenCalled();
});
