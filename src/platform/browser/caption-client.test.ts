import { afterEach, expect, it, vi } from "vitest";

import { CaptionClient, initialCaptionClientState } from "./caption-client";
import type { RecognizedTextEvent } from "../../application/types";

const profile = { name: "", color: "green" } as const;
const caption = {
  id: "speech",
  text: "",
  source: {
    identity: {
      source_id: "mic",
      speaker_label: "",
      capture_endpoint_id: "mic",
      channel_index: null,
    },
    turn_session_id: 1,
    turn_id: 1,
    turn_revision: 1,
    output_sequence: 1,
    segment_id: 1,
    previous_segment_id: null,
  },
  is_final: false,
  update_mode: "replace",
  source_asr_model: "kanaria_ja_local",
  source_language: "japanese",
  detected_language: "ja",
  recognized_at_millis: 0,
  elapsed_millis: 0,
  audio_seconds: 0,
  audio_frames: 0,
  debug_asr_audio_sample_rate: null,
  debug_asr_audio_samples: null,
} satisfies RecognizedTextEvent;

const qr = (port: number) =>
  `#parapper-lan=1&pc=127.0.0.1:${port}&pin=${Array(32).fill("ab").join(":")}&token=${"a".repeat(32)}`;

function peer() {
  let accept!: () => void;
  const ready = new Promise<void>((resolve) => {
    accept = resolve;
  });
  let closed!: () => void;
  const closedPromise = new Promise<void>((resolve) => {
    closed = resolve;
  });
  return {
    accept,
    ready,
    closed: closedPromise,
    close: vi.fn(closed),
    frames: [] as string[],
    profiles: [] as object[],
  };
}

let dispose: (() => void) | undefined;
afterEach(() => {
  dispose?.();
  dispose = undefined;
  vi.unstubAllGlobals();
});

function start(fragment: string, openSettings = true) {
  const events = new EventTarget();
  const url = { hash: fragment, pathname: "/", search: "" };
  const state = {
    state: null as object | null,
    replaceState(next: object, _title: string, nextUrl?: string) {
      this.state = next;
      if (nextUrl === "/") url.hash = "";
    },
  };
  const previousPc = peer();
  const nextPc = peer();
  vi.stubGlobal("window", Object.assign(events, { setTimeout, clearTimeout }));
  vi.stubGlobal("location", url);
  vi.stubGlobal("history", state);
  vi.stubGlobal(
    "WebTransport",
    class {
      private readonly pc: ReturnType<typeof peer>;
      readonly ready: Promise<void>;
      readonly closed: Promise<void>;

      constructor(address: string) {
        this.pc = new URL(address).port === "1234" ? previousPc : nextPc;
        this.ready = this.pc.ready;
        this.closed = this.pc.closed;
      }
      async createUnidirectionalStream() {
        return new WritableStream<Uint8Array>({
          write: (bytes) => {
            const frame = JSON.parse(new TextDecoder().decode(bytes));
            if (frame.profile) this.pc.profiles.push(frame.profile);
            if (typeof frame.text === "string") this.pc.frames.push(frame.text);
          },
        });
      }
      close() {
        this.pc.close();
      }
    },
  );
  let current = initialCaptionClientState;
  const client = new CaptionClient((next) => {
    current = next;
  }, profile);
  dispose = client.start(openSettings);
  return {
    client,
    previousPc,
    nextPc,
    url,
    history: state,
    fireHashChange: () => events.dispatchEvent(new Event("hashchange")),
    firePopState: () => events.dispatchEvent(new Event("popstate")),
    state: () => current,
  };
}

it.each(["connected", "connecting"])(
  "stops forwarding to PC A when opening the QR from PC B while %s",
  async (firstConnection) => {
    const { client, previousPc, nextPc, url, fireHashChange, state } = start(
      `${qr(1234)}&child-profile=1&live-child-profile=1`,
    );
    if (firstConnection === "connected") {
      previousPc.accept();
      await vi.waitFor(() => expect(state().connection).toBe("connected"));
      client.send({ ...caption, text: "A only" });
      await vi.waitFor(() => expect(previousPc.frames).toEqual(["A only"]));
    }
    expect(state().connection).toBe(firstConnection);

    url.hash = qr(2345);
    client.send({ ...caption, text: "after QR before hashchange" });
    client.updateProfile({ name: "B only", color: "yellow" });
    fireHashChange();
    client.send({ ...caption, text: "before pairing B" });
    expect(previousPc.close).toHaveBeenCalledOnce();

    nextPc.accept();
    previousPc.accept();
    await vi.waitFor(() => expect(state().connection).toBe("connected"));

    client.send({ ...caption, text: "B only" });
    await vi.waitFor(() => expect(nextPc.frames).toEqual(["B only"]));
    expect(previousPc.frames).toEqual(
      firstConnection === "connected" ? ["A only"] : [],
    );
    expect(previousPc.profiles).toEqual(
      firstConnection === "connected" ? [profile] : [],
    );
  },
);

it("does not keep sending to the current PC when browser history restores a different QR", async () => {
  const { client, previousPc, nextPc, history, state, firePopState } = start(
    qr(1234),
  );
  previousPc.accept();
  await vi.waitFor(() => expect(state().connection).toBe("connected"));

  history.state = {
    parapperCaptionOffer: {
      fragment: qr(2345),
      expiresAt: Date.now() + 60_000,
    },
  };
  client.send({ ...caption, text: "after browser navigation" });
  firePopState();
  expect(previousPc.close).toHaveBeenCalledOnce();
  expect(state().offer?.address).toBe("127.0.0.1:2345");
  expect(state().connection).toBe("disconnected");
  const second = client.connect();
  nextPc.accept();
  await second;
  client.send({ ...caption, text: "B after history" });
  await vi.waitFor(() => expect(nextPc.frames).toEqual(["B after history"]));
  expect(previousPc.frames).toEqual([]);
});

it("updates the name and color on the same connection even without a caption", async () => {
  const { previousPc, client, state } = start(
    `${qr(1234)}&child-profile=1&live-child-profile=1`,
  );
  client.updateProfile({ name: "会場", color: "blue" });
  previousPc.accept();
  await vi.waitFor(() =>
    expect(previousPc.profiles).toEqual([{ name: "会場", color: "blue" }]),
  );
  client.send({ ...caption, text: "東京" });
  client.updateProfile({ name: "  司会  ", color: "red" });
  await vi.waitFor(() =>
    expect(previousPc.profiles).toEqual([
      { name: "会場", color: "blue" },
      { name: "司会", color: "red" },
    ]),
  );
  client.send({ ...caption, text: "東京です", is_final: true });
  await vi.waitFor(() =>
    expect(previousPc.frames).toEqual(["東京", "東京です"]),
  );
  expect(state()).toMatchObject({
    connection: "connected",
    supportsProfileUpdates: true,
  });
  expect(previousPc.close).not.toHaveBeenCalled();
});

it("uses the first caption to send the profile to a PC without live updates", async () => {
  const { previousPc, client, state } = start(`${qr(1234)}&child-profile=1`);
  previousPc.accept();
  await vi.waitFor(() => expect(state().connection).toBe("connected"));
  expect(previousPc.profiles).toEqual([]);
  client.send({ ...caption, text: "東京" });
  client.send({ ...caption, text: "東京です", is_final: true });
  await vi.waitFor(() =>
    expect(previousPc.frames).toEqual(["東京", "東京です"]),
  );
  expect(previousPc.profiles).toEqual([profile]);
});

it("clears the QR credentials and closes the peer when returning to a page without a QR", async () => {
  const { previousPc, history, state, firePopState } = start(qr(1234));
  previousPc.accept();
  await vi.waitFor(() => expect(state().connection).toBe("connected"));

  history.state = null;
  firePopState();

  expect(state()).toMatchObject({
    offer: null,
    connection: "disconnected",
    error: null,
  });
  expect(previousPc.close).toHaveBeenCalledOnce();
});

it.each([
  ["expiredQr", `${qr(1234)}&expires=1`],
  ["invalidQr", "#parapper-lan=1&pc=incomplete"],
] as const)(
  "reports %s without storing the rejected QR credentials",
  (error, fragment) => {
    const { url, fireHashChange, state } = start(fragment);
    expect(state()).toMatchObject({ offer: null, openConnection: 1, error });
    url.hash = qr(2345);
    fireHashChange();
    expect(state()).toMatchObject({
      offer: { address: "127.0.0.1:2345" },
      openConnection: 2,
      error: null,
    });
    url.hash = "#about";
    fireHashChange();
    expect(state().openConnection).toBe(2);
  },
);
