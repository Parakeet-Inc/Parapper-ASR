import { MantineProvider } from "@mantine/core";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import { RecognitionTextList } from "./recognition-text-list";
import { resolveRecognitionLogSourceColor } from "../../../application/app-state/recognition-log-source";
import type { RecognizedTextEvent } from "../../../application/types";

it("uses the receiving profile's color for the edge and the child's color for its name badge", () => {
  const entry: RecognizedTextEvent = {
    id: "caption-1",
    source: {
      identity: {
        source_id: "japanese-devices",
        capture_endpoint_id: "lan-caption",
        speaker_label: "子機A",
        display_color: "orange",
        channel_index: 0,
      },
      turn_session_id: 1,
      turn_id: 1,
      turn_revision: 0,
      output_sequence: 1,
      segment_id: 1,
      previous_segment_id: null,
    },
    is_final: true,
    update_mode: "replace",
    text: "こんにちは",
    source_asr_model: "nemo_parakeet_tdt_ctc_0_6b_ja_35000_int8",
    source_language: "japanese",
    detected_language: "ja",
    recognized_at_millis: 1,
    audio_seconds: 1,
    elapsed_millis: 1,
    audio_frames: 16_000,
    debug_asr_audio_sample_rate: null,
    debug_asr_audio_samples: null,
  };
  const markup = renderToStaticMarkup(
    createElement(
      MantineProvider,
      null,
      createElement(RecognitionTextList, {
        entries: [entry],
        dateTimeLocale: "ja-JP",
        emptyLabel: "",
        partialLabel: "途中",
        sourceColor: (caption) =>
          resolveRecognitionLogSourceColor(
            [{ id: "japanese-devices", display_color: "blue" }],
            caption.source.identity.source_id,
          ),
      }),
    ),
  );

  expect(
    markup.match(/<div[^>]*data-recognition-source-color[^>]*>/)?.[0],
  ).toContain("background-color:var(--mantine-color-blue-6)");
  expect(markup.match(/<div[^>]*title="子機A"[^>]*>/)?.[0]).toContain(
    "--badge-bg:var(--mantine-color-orange-light)",
  );
});
