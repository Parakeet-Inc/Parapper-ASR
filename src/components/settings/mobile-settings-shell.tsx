import {
  ActionIcon,
  Box,
  Breadcrumbs,
  Button,
  Group,
  Paper,
  Select,
  Stack,
  Text,
  Title,
  UnstyledButton,
  type SelectProps,
} from "@mantine/core";
import { useWindowEvent } from "@mantine/hooks";
import { useRef, useState, type ReactNode, type Ref } from "react";
import { useTranslation } from "react-i18next";

import {
  settingsNavigation,
  type SettingsNavigationItem,
  type SettingsNavigationTab,
} from "./settings-navigation";
import { availableLanguages, normalizeLanguage } from "../../i18n/languages";

// Match android-trial's edge-to-edge screen, including older WebViews which
// report zero safe-area insets despite the system status/navigation bars.
export const mobileScreenStyle = {
  width: "100%",
  height: "100dvh",
  minHeight: 0,
  overflow: "hidden",
  paddingTop:
    "calc(max(env(safe-area-inset-top, 0px), 24px) + var(--mantine-spacing-xs))",
  paddingBottom:
    "calc(max(env(safe-area-inset-bottom, 0px), 32px) + var(--mantine-spacing-xs))",
  paddingLeft: "var(--mantine-spacing-sm)",
  paddingRight: "var(--mantine-spacing-sm)",
} as const;

export const useMobileDeviceDropdown = (
  maxHeight: number,
  enabled = true,
): Partial<SelectProps> & { ref?: Ref<HTMLInputElement> } => {
  const ref = useRef<HTMLInputElement>(null);
  const [padding, setPadding] = useState({ top: 0, bottom: 0 });
  const updatePadding = () => {
    const screen = ref.current?.closest(
      "[data-mobile-runtime], [data-mobile-settings]",
    );
    if (!screen) return;
    const style = getComputedStyle(screen);
    setPadding({
      top: parseFloat(style.paddingTop),
      bottom: parseFloat(style.paddingBottom),
    });
  };
  useWindowEvent("resize", updatePadding);

  return enabled
    ? {
        ref,
        onDropdownOpen: updatePadding,
        withScrollArea: false,
        styles: { dropdown: { overflowY: "auto" } },
        // The portaled dropdown must respect the same insets as its screen.
        comboboxProps: {
          middlewares: {
            flip: { padding },
            size: {
              padding,
              apply({ availableHeight, elements }) {
                elements.floating.style.maxHeight = `${Math.max(0, Math.min(maxHeight, availableHeight))}px`;
              },
            },
          },
        },
      }
    : {};
};

export const MobileSettingsShell: React.FC<{
  active: string | null;
  navigation?: readonly SettingsNavigationItem[];
  leadingItem?: SettingsNavigationItem;
  icons: Record<SettingsNavigationTab, ReactNode>;
  onNavigate: (value: string | null) => void;
  onClose: () => void;
  children: ReactNode;
}> = ({
  active,
  navigation = settingsNavigation,
  leadingItem,
  icons,
  onNavigate,
  onClose,
  children,
}) => {
  const { t, i18n } = useTranslation();
  const selected =
    leadingItem?.tab === active
      ? leadingItem
      : navigation.find((item) => item.tab === active);

  const navigationButton = (item: SettingsNavigationItem) => (
    <Paper withBorder radius="sm">
      <UnstyledButton w="100%" p="md" onClick={() => onNavigate(item.tab)}>
        <Group wrap="nowrap">
          <Box>{icons[item.tab]}</Box>
          <Text style={{ flex: 1 }}>{t(item.labelKey)}</Text>
          <Text aria-hidden>›</Text>
        </Group>
      </UnstyledButton>
    </Paper>
  );
  return (
    <Stack
      gap="sm"
      style={mobileScreenStyle}
      data-mobile-settings={selected?.tab ?? "index"}
    >
      <Group wrap="nowrap">
        <ActionIcon
          variant="subtle"
          size="lg"
          aria-label={t("common.back")}
          onClick={() => (selected ? onNavigate(null) : onClose())}
        >
          ←
        </ActionIcon>
        <Title order={3}>{t("tabs.settings")}</Title>
      </Group>
      {selected && (
        <Breadcrumbs>
          <Button
            variant="subtle"
            size="compact-sm"
            onClick={() => onNavigate(null)}
          >
            {t("tabs.settings")}
          </Button>
          <Text size="sm">{t(selected.labelKey)}</Text>
        </Breadcrumbs>
      )}
      <Box style={{ flex: 1, minHeight: 0, overflowY: "auto" }}>
        {selected ? (
          children
        ) : (
          <Stack gap="xs">
            <Select
              label="language"
              aria-label="language"
              allowDeselect={false}
              value={normalizeLanguage(
                i18n?.resolvedLanguage ?? i18n?.language ?? "ja",
              )}
              data={availableLanguages.map((language) => ({
                value: language.code,
                label: t(language.labelKey),
              }))}
              onChange={(value) => {
                if (value) void i18n.changeLanguage(normalizeLanguage(value));
              }}
              mb="sm"
            />
            {leadingItem && navigationButton(leadingItem)}
            {navigation.map((item, index) => (
              <Stack key={item.tab} gap="xs">
                {navigation[index - 1]?.group !== item.group && (
                  <Text size="xs" fw={700} c="dimmed">
                    {t(`settingsGroups.${item.group}`)}
                  </Text>
                )}
                {navigationButton(item)}
              </Stack>
            ))}
          </Stack>
        )}
      </Box>
    </Stack>
  );
};
