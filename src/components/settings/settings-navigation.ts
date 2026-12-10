export type SettingsNavigationGroup = "stt" | "output" | "other";

export type SettingsNavigationItem = {
  group: SettingsNavigationGroup;
  tab: SettingsNavigationTab;
  labelKey: string;
};

export type SettingsNavigationTab =
  | "connection"
  | "noise-cancellation"
  | "vad"
  | "asr"
  | "external-apps"
  | "lan-connection"
  | "translation"
  | "speech"
  | "other"
  | "downloads"
  | "licenses";

export const settingsNavigation: readonly SettingsNavigationItem[] = [
  { group: "stt", tab: "connection", labelKey: "tabs.connection" },
  {
    group: "stt",
    tab: "noise-cancellation",
    labelKey: "tabs.noiseCancellation",
  },
  { group: "stt", tab: "vad", labelKey: "tabs.vad" },
  { group: "stt", tab: "asr", labelKey: "tabs.asr" },
  { group: "output", tab: "external-apps", labelKey: "tabs.externalApps" },
  { group: "output", tab: "translation", labelKey: "tabs.translation" },
  { group: "output", tab: "speech", labelKey: "tabs.speech" },
  { group: "other", tab: "other", labelKey: "tabs.other" },
  { group: "other", tab: "downloads", labelKey: "tabs.downloads" },
  { group: "other", tab: "licenses", labelKey: "tabs.licenses" },
];

export const settingsNavigationForDevice = (lanChild = false) =>
  settingsNavigation.map(
    (item): SettingsNavigationItem =>
      lanChild && item.tab === "external-apps"
        ? {
            group: "output",
            tab: "lan-connection",
            labelKey: "tabs.lanConnection",
          }
        : item,
  );

export const settingsNavigationForGroup = (
  group: SettingsNavigationGroup,
  lanChild = false,
) =>
  settingsNavigationForDevice(lanChild).filter((item) => item.group === group);

export const browserSttNavigation: readonly SettingsNavigationItem[] = [
  {
    group: "stt",
    tab: "noise-cancellation",
    labelKey: "tabs.noiseCancellation",
  },
  { group: "stt", tab: "vad", labelKey: "tabs.vad" },
  { group: "stt", tab: "asr", labelKey: "tabs.asr" },
];
export const browserModelNavigation: SettingsNavigationItem = {
  group: "other",
  tab: "downloads",
  labelKey: "mobile.browserModelTab",
};
export const lanConnectionNavigation: SettingsNavigationItem = {
  group: "output",
  tab: "lan-connection",
  labelKey: "tabs.lanConnection",
};
