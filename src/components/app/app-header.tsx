import { Group, Select, Text, Title } from "@mantine/core";

import type { RuntimeState } from "../../application/app-state/reducer";
import type { SupportedLanguage } from "../../i18n/languages";
import { StatusBadges } from "../runtime/status-badges";

export function AppHeader({
  languageOptions,
  currentLanguage,
  onLanguageChange,
  runtime,
  nativeConnectionsAvailable,
}: {
  languageOptions: { label: string; value: SupportedLanguage }[];
  currentLanguage: SupportedLanguage;
  onLanguageChange: (language: string) => void;
  runtime: RuntimeState;
  nativeConnectionsAvailable: boolean;
}) {
  return (
    <Group
      align="center"
      wrap="nowrap"
      style={{
        display: "grid",
        gridTemplateColumns: "1fr auto 1fr",
        alignItems: "center",
      }}
    >
      <Title order={2}>Parapper</Title>
      <Group gap="xs" wrap="nowrap">
        <Text size="sm" fw={500}>
          language
        </Text>
        <Select
          aria-label="language"
          data={languageOptions}
          value={currentLanguage}
          allowDeselect={false}
          size="xs"
          w={120}
          onChange={(value) => {
            if (value) onLanguageChange(value);
          }}
        />
      </Group>
      <StatusBadges
        runtime={runtime}
        nativeConnectionsAvailable={nativeConnectionsAvailable}
      />
    </Group>
  );
}
