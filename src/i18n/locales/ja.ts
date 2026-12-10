import { common } from "./common/ja";
import { connections } from "./connections/ja";
import { messages } from "./messages/ja";
import { output } from "./output/ja";
import { recognition } from "./recognition/ja";
import { settings } from "./settings/ja";

export const ja = {
  ...common,
  ...recognition,
  ...connections,
  ...settings,
  ...output,
  ...messages,
} as const;
