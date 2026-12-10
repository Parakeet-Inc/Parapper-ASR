import { afterEach, expect, it, vi } from "vitest";

import { CaptionConnection, parseCaptionOffer } from "./lan-captions";
import type { RecognizedTextEvent } from "../../application/types";

afterEach(() => vi.unstubAllGlobals());

it.each([false, true])(
  "sends the current result's model and language only when the PC advertises metadata (%s)",
  async (supportsMetadata) => {
    const writes: unknown[] = [];
    const stream = new WritableStream<Uint8Array>({
      write(data) {
        writes.push(JSON.parse(new TextDecoder().decode(data)));
      },
    });
    vi.stubGlobal(
      "WebTransport",
      class {
        readonly ready = Promise.resolve();
        readonly closed = new Promise<void>(() => undefined);
        async createUnidirectionalStream() {
          return stream;
        }
        close = vi.fn();
      },
    );
    const pin = Array.from({ length: 32 }, () => "ab").join(":");
    const offer = parseCaptionOffer(
      `#parapper-lan=1&pc=127.0.0.1:1234&pin=${pin}&token=${"a".repeat(32)}` +
        (supportsMetadata ? "&recognition-metadata=1" : ""),
    );
    if (!offer) throw new Error("Expected a caption offer");
    const connection = await CaptionConnection.connect(offer, () => {});
    const text = {
      id: "test",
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
      text: "Hello",
      source_asr_model: "nemotron_3_5_asr_streaming_0_6b_int8",
      source_asr_latency_ms: 160,
      source_language: "multilingual",
      detected_language: "en",
      recognized_at_millis: 0,
      audio_seconds: 0,
      elapsed_millis: 0,
      audio_frames: 0,
      debug_asr_audio_sample_rate: null,
      debug_asr_audio_samples: null,
    } satisfies RecognizedTextEvent;
    connection.send(text);
    connection.send({
      ...text,
      is_final: true,
      text: "こんにちは",
      source_asr_model: "kanaria_ja_local",
      source_asr_latency_ms: null,
      source_language: "japanese",
      detected_language: "ja",
    });
    await vi.waitFor(() =>
      expect(writes).toEqual([
        {
          turn_id: 1,
          sequence: 1,
          is_final: false,
          text: "Hello",
          ...(supportsMetadata && {
            recognition: {
              model_config: {
                model: "nemotron_3_5_asr_streaming_0_6b_int8",
                params: { latency_ms: 160 },
              },
              source_language: "multilingual",
              detected_language: "en",
            },
          }),
        },
        {
          turn_id: 1,
          sequence: 2,
          is_final: true,
          text: "こんにちは",
          ...(supportsMetadata && {
            recognition: {
              model_config: { model: "kanaria_ja_local" },
              source_language: "japanese",
              detected_language: "ja",
            },
          }),
        },
      ]),
    );
    connection.close();
  },
);
