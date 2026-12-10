import { describe, expect, it } from "vitest";

import {
  nemotronExportForModel,
  nemotronLatencies,
  nemotronLatencyForConfig,
  nemotronModelConfig,
  nemotronModelConfigForExport,
  type NemotronExportId,
} from "./nemotron";
import { en } from "../../i18n/locales/en";
import { ja } from "../../i18n/locales/ja";
import type { AsrModel } from "../types";

describe("Nemotron interim model modelConfig", () => {
  it("selects each latency without changing the model ID", () => {
    const models: Array<[NemotronExportId, AsrModel]> = [
      ["officialEnglish", "nemotron_speech_streaming_en_0_6b_int8"],
      ["officialMultilingual", "nemotron_3_5_asr_streaming_0_6b_int8"],
      ["japaneseFineTuned", "nemotron_ja_local"],
    ];

    expect(nemotronLatencies).toEqual(["80", "160", "320", "560", "1120"]);
    for (const [id, model] of models) {
      for (const latency of nemotronLatencies) {
        const modelConfig = nemotronModelConfig(id, latency);
        expect(modelConfig).toEqual({
          model,
          params: { latency_ms: Number(latency) },
        });
        expect(nemotronExportForModel(modelConfig.model)).toBe(id);
        expect(nemotronLatencyForConfig(modelConfig)).toBe(latency);
      }
    }
  });

  it("sets the initial latency by export and preserves an explicit latency when switching", () => {
    expect(nemotronModelConfigForExport("officialEnglish", null)).toEqual({
      model: "nemotron_speech_streaming_en_0_6b_int8",
      params: { latency_ms: 320 },
    });
    expect(nemotronModelConfigForExport("japaneseFineTuned", null)).toEqual({
      model: "nemotron_ja_local",
      params: { latency_ms: 320 },
    });
    expect(
      nemotronModelConfigForExport(
        "japaneseFineTuned",
        nemotronModelConfig("officialMultilingual", "560"),
      ),
    ).toEqual({ model: "nemotron_ja_local", params: { latency_ms: 560 } });
  });

  it("shows every latency choice as only its duration in each locale", () => {
    for (const locale of [ja, en]) {
      expect([
        locale.settings.interimAsrModel.latency80,
        locale.settings.interimAsrModel.latency160,
        locale.settings.interimAsrModel.latency320,
        locale.settings.interimAsrModel.latency560,
        locale.settings.interimAsrModel.latency1120,
      ]).toEqual(["80 ms", "160 ms", "320 ms", "560 ms", "1120 ms"]);
    }
  });
});
