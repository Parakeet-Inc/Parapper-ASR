import { MantineProvider } from "@mantine/core";
import { createInstance } from "i18next";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { I18nextProvider } from "react-i18next";
import { expect, it } from "vitest";

import { LanCaptionReceiver } from "./lan-caption-receiver";
import { LanChildProfileFields } from "./lan-child-profile-fields";
import { en } from "../../i18n/locales/en";
import { ja } from "../../i18n/locales/ja";
import { parseCaptionOffer } from "../../platform/browser/lan-captions";

it.each([
  ["ja", "子機の接続設定", "子機名", "表示色", "緑"],
  ["en", "Child device pairing", "Child device name", "Display color", "Green"],
] as const)(
  "renders LAN caption controls in the app language (%s)",
  async (lng, pairing, name, color, green) => {
    const i18n = createInstance();
    await i18n.init({
      lng,
      resources: { ja: { translation: ja }, en: { translation: en } },
    });
    const receiver = createElement(LanCaptionReceiver, {
      receiver: {
        start: () => Promise.reject(new Error("not used during render")),
        stop: async () => {},
        status: async () => ({
          profile_id: "lan",
          running: false,
          connected: false,
        }),
        subscribe: async () => () => {},
      },
      profileId: "lan",
      enabled: true,
      waitForConfigSave: async () => {},
    });
    const fields = createElement(LanChildProfileFields, {
      profile: { name: "", color: "green" },
      onChange: () => {},
      disabled: false,
    });
    const html = renderToStaticMarkup(
      createElement(I18nextProvider, {
        i18n,
        children: createElement(MantineProvider, null, receiver, fields),
      }),
    );
    for (const label of [pairing, name, color, green]) {
      expect(html).toContain(label);
    }
  },
);

it("reports an invalid browser pairing QR code with a translation key", () => {
  expect(() => parseCaptionOffer("#parapper-lan=1&pc=invalid")).toThrow(
    "invalidQr",
  );
});
