import { common } from "./common/en";
import { connections } from "./connections/en";
import { messages } from "./messages/en";
import { output } from "./output/en";
import { recognition } from "./recognition/en";
import { settings } from "./settings/en";

export const en = {
  ...common,
  ...recognition,
  ...connections,
  ...settings,
  ...output,
  ...messages,
} as const;
