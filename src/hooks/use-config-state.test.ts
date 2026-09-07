import { notifications } from "@mantine/notifications";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";

import { useConfigState } from "./use-config-state";
import type { ConfigService } from "../application/frontend-services";
import { notificationColor } from "../lib/theme";
import type { ParapperConfig } from "../lib/types";

vi.mock("@mantine/notifications", () => ({ notifications: { show: vi.fn() } }));

it.each([
  {
    error: {
      errorType: "CONFIG",
      severity: "fatal",
      detail: "recognition must be stopped before changing session settings",
    },
    message: "recognition must be stopped before changing session settings",
  },
  {
    error: { errorType: "CONFIG", severity: "fatal", detail: null },
    message: "設定の読み書きに失敗しました。",
  },
  { error: "disk full", message: "disk full" },
  { error: new Error("save failed"), message: "Error: save failed" },
])(
  "shows the reason for a rejected config save: $message",
  async ({ error, message }) => {
    vi.mocked(notifications.show).mockClear();
    const config = { stt_profiles: [] } as unknown as ParapperConfig;
    const service: ConfigService = {
      load: async () => config,
      reset: async () => config,
      save: vi.fn().mockRejectedValue(error),
    };
    let actions!: ReturnType<typeof useConfigState>;
    function Probe() {
      actions = useConfigState(service, (key) => key);
      return null;
    }
    renderToStaticMarkup(createElement(Probe));
    actions.replaceConfig(config);
    await vi.waitFor(() =>
      expect(vi.mocked(notifications.show).mock.calls).toEqual([
        [
          {
            title: "notifications.configSaveFailed.title",
            message,
            color: notificationColor.error,
          },
        ],
      ]),
    );
  },
);

it("queues simultaneous profile volume updates using the latest unsaved config", async () => {
  const initial = {
    stt_profiles: [
      { id: "a", input: { volume_percent: 100 } },
      { id: "b", input: { volume_percent: 100 } },
    ],
  } as ParapperConfig;
  const save = vi.fn(async (config: ParapperConfig) => config);
  const service: ConfigService = {
    load: async () => initial,
    reset: async () => initial,
    save,
  };
  let actions!: ReturnType<typeof useConfigState>;
  function Probe() {
    actions = useConfigState(service, (key) => key);
    return null;
  }
  renderToStaticMarkup(createElement(Probe));
  actions.setConfig(initial);
  // Both callbacks run before a React render, as two 10 fps timers can do.
  for (const [id, volume] of [
    ["a", 50],
    ["b", 25],
  ] as const) {
    actions.replaceConfig((current) => ({
      ...current,
      stt_profiles: current.stt_profiles!.map((profile) =>
        profile.id === id
          ? { ...profile, input: { ...profile.input, volume_percent: volume } }
          : profile,
      ),
    }));
  }
  await vi.waitFor(() => expect(save).toHaveBeenCalledTimes(2));
  expect(save.mock.calls.map(([config]) => config.stt_profiles)).toEqual([
    [
      { id: "a", input: { volume_percent: 50 } },
      { id: "b", input: { volume_percent: 100 } },
    ],
    [
      { id: "a", input: { volume_percent: 50 } },
      { id: "b", input: { volume_percent: 25 } },
    ],
  ]);
});
