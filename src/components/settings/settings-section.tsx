import { Stack, Tabs } from "@mantine/core";
import type { ReactNode } from "react";

import { zeroMinSize } from "../ui/layout-styles";

const panelStyle = {
  flex: 1,
  ...zeroMinSize,
  overflowY: "auto",
  paddingRight: 8,
} as const;

export const SettingsSection: React.FC<{
  mobile?: boolean;
  active: string | null;
  value: string;
  children?: ReactNode;
}> = ({ mobile, active, value, children }) =>
  mobile ? (
    active === value ? (
      <Stack gap="md">{children}</Stack>
    ) : null
  ) : (
    <Tabs.Panel value={value} pt="md" pl="md" style={panelStyle}>
      {children}
    </Tabs.Panel>
  );
