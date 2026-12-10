import { Button, Group, Paper, Stack, Tabs, Text, Title } from "@mantine/core";
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

import {
  browserModelNavigation,
  browserSttNavigation,
  lanConnectionNavigation,
  settingsNavigationForGroup,
} from "./settings-navigation";
import { tabIconByTab } from "./settings-navigation-icons";
import { zeroMinHeight } from "../ui/layout-styles";

export const DesktopSettingsShell: React.FC<{
  browser: boolean;
  hasLanConnection: boolean;
  settingsOpen: boolean;
  settingsTab: string | null;
  onSettingsOpenChange: (open: boolean) => void;
  onSettingsTabChange: (tab: string | null) => void;
  children: ReactNode;
}> = ({
  browser,
  hasLanConnection,
  settingsOpen,
  settingsTab,
  onSettingsOpenChange,
  onSettingsTabChange,
  children,
}) => {
  const { t } = useTranslation();
  const settingsWidth = settingsOpen ? 620 : 204;
  const settingsBasis = browser
    ? `min(${settingsWidth}px, 65%)`
    : `${settingsWidth}px`;
  const navigationWidth = browser
    ? settingsOpen
      ? "min(170px, 40%)"
      : "100%"
    : "170px";
  return (
    <Paper
      withBorder
      radius="sm"
      p="md"
      style={{
        flex: `0 0 ${settingsBasis}`,
        minWidth: browser ? 0 : settingsWidth,
        overflow: "hidden",
        transition: "flex-basis 160ms ease, min-width 160ms ease",
      }}
    >
      <Stack h="100%" gap="md" style={{ overflow: "hidden" }}>
        <Group justify="space-between">
          <Title order={4}>{t("tabs.settings")}</Title>
          <Button
            variant={settingsOpen ? "subtle" : "light"}
            px="xs"
            aria-label={
              settingsOpen
                ? t("tabs.collapseSettings")
                : t("tabs.expandSettings")
            }
            onClick={() => onSettingsOpenChange(!settingsOpen)}
          >
            {settingsOpen ? "<" : ">"}
          </Button>
        </Group>

        <Tabs
          value={settingsTab}
          onChange={(value) => {
            onSettingsTabChange(value);
            if (value) {
              onSettingsOpenChange(true);
            }
          }}
          orientation="vertical"
          keepMounted={false}
          styles={{
            tab: { flexShrink: 0 },
            tabLabel: { whiteSpace: "normal", overflowWrap: "anywhere" },
          }}
          style={{ flex: 1, gap: 16, ...zeroMinHeight, overflow: "hidden" }}
        >
          <Tabs.List
            style={{
              flex: `0 0 ${navigationWidth}`,
              width: navigationWidth,
              minHeight: 0,
              flexWrap: "nowrap",
              overflowX: "hidden",
              overflowY: "auto",
            }}
          >
            {browser && (
              <Tabs.Tab
                value={browserModelNavigation.tab}
                leftSection={tabIconByTab[browserModelNavigation.tab]}
                mb="xs"
              >
                {t(browserModelNavigation.labelKey)}
              </Tabs.Tab>
            )}
            {settingsOpen ? (
              <Stack gap={4} px="xs" pb="xs">
                <Text size="xs" fw={700} c="dimmed">
                  {t("settingsGroups.stt")}
                </Text>
              </Stack>
            ) : (
              <Text size="xs" fw={700} c="dimmed" px="xs" pb="xs">
                {t("settingsGroups.stt")}
              </Text>
            )}
            {(browser
              ? browserSttNavigation
              : settingsNavigationForGroup("stt")
            ).map((item) => (
              <Tabs.Tab
                key={item.tab}
                value={item.tab}
                leftSection={tabIconByTab[item.tab]}
              >
                {t(item.labelKey)}
              </Tabs.Tab>
            ))}
            {(!browser || hasLanConnection) && (
              <>
                <Text size="xs" fw={700} c="dimmed" px="xs" pt="md" pb={4}>
                  {t("settingsGroups.output")}
                </Text>
                {(browser
                  ? [lanConnectionNavigation]
                  : settingsNavigationForGroup("output", hasLanConnection)
                ).map((item) => (
                  <Tabs.Tab
                    key={item.tab}
                    value={item.tab}
                    leftSection={tabIconByTab[item.tab]}
                  >
                    {t(item.labelKey)}
                  </Tabs.Tab>
                ))}
              </>
            )}
            {!browser && (
              <>
                <Text size="xs" fw={700} c="dimmed" px="xs" pt="md" pb={4}>
                  {t("settingsGroups.other")}
                </Text>
                {settingsNavigationForGroup("other").map((item) => (
                  <Tabs.Tab
                    key={item.tab}
                    value={item.tab}
                    leftSection={tabIconByTab[item.tab]}
                  >
                    {t(item.labelKey)}
                  </Tabs.Tab>
                ))}
              </>
            )}
          </Tabs.List>

          {settingsOpen ? children : null}
        </Tabs>
      </Stack>
    </Paper>
  );
};
