import type { ReactNode } from "react";

import type { SettingsNavigationTab } from "./settings-navigation";

import IconContentCut from "~icons/material-symbols/content-cut";
import IconDescription from "~icons/material-symbols/description";
import IconDownload from "~icons/material-symbols/download";
import IconMic from "~icons/material-symbols/mic";
import IconMicNoiseCancelHigh from "~icons/material-symbols/mic-noise-cancel-high";
import IconSettingsEthernet from "~icons/material-symbols/settings-ethernet";
import IconSpeechToText from "~icons/material-symbols/speech-to-text";
import IconTranslate from "~icons/material-symbols/translate";
import IconTune from "~icons/material-symbols/tune";
import IconVoiceSelection from "~icons/material-symbols/voice-selection";

const tabIconStyle = { width: 18, height: 18 } as const;

export const tabIconByTab: Record<SettingsNavigationTab, ReactNode> = {
  connection: <IconMic style={tabIconStyle} />,
  "noise-cancellation": <IconMicNoiseCancelHigh style={tabIconStyle} />,
  vad: <IconContentCut style={tabIconStyle} />,
  asr: <IconSpeechToText style={tabIconStyle} />,
  "external-apps": <IconSettingsEthernet style={tabIconStyle} />,
  "lan-connection": <IconSettingsEthernet style={tabIconStyle} />,
  translation: <IconTranslate style={tabIconStyle} />,
  speech: <IconVoiceSelection style={tabIconStyle} />,
  other: <IconTune style={tabIconStyle} />,
  downloads: <IconDownload style={tabIconStyle} />,
  licenses: <IconDescription style={tabIconStyle} />,
};
