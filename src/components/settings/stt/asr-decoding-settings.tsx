import { Button, Checkbox, Group, Select, Stack, Text } from "@mantine/core";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { AsrHotwordModal } from "./asr-hotword-modal";
import {
  asrModeOptionsForModel,
  canToggleAsrHotwords,
  effectiveAsrMode,
} from "../../../application/asr/asr-mode";
import type { ParapperConfig } from "../../../application/types";
import { DisabledReasonTooltip, settingLabel } from "../../ui/display";

type Props = {
  config: ParapperConfig;
  runtimeLocked: boolean;
  onUpdateConfig: <K extends keyof ParapperConfig>(
    key: K,
    value: ParapperConfig[K],
  ) => void;
};

export function AsrModeSetting({
  config,
  runtimeLocked,
  onUpdateConfig,
}: Props) {
  const { t } = useTranslation();
  const runtimeLockedTooltip = t("tooltip.runtimeLocked");
  const asrModeOptions = asrModeOptionsForModel(config.asr_model).map(
    (mode) => ({
      value: mode,
      label: t(`settings.asrMode.options.${mode}`),
    }),
  );
  const selectedAsrMode = effectiveAsrMode(config.asr_model, config.asr_mode);
  return (
    <DisabledReasonTooltip
      disabled={runtimeLocked}
      label={runtimeLockedTooltip}
    >
      <Select
        label={settingLabel(
          t("settings.asrMode.label"),
          t("settings.asrMode.description"),
        )}
        data={asrModeOptions}
        value={selectedAsrMode}
        allowDeselect={false}
        disabled={runtimeLocked}
        onChange={(value) => {
          if (value === "fast" || value === "accurate")
            onUpdateConfig("asr_mode", value);
        }}
      />
    </DisabledReasonTooltip>
  );
}

export function AsrHotwordSettings({
  config,
  runtimeLocked,
  onUpdateConfig,
  onSuggestReadings,
}: Props & {
  onSuggestReadings?: (surface: string) => Promise<string[]>;
}) {
  const { t } = useTranslation();
  const [hotwordsOpened, setHotwordsOpened] = useState(false);
  const runtimeLockedTooltip = t("tooltip.runtimeLocked");
  const canToggleHotwords = canToggleAsrHotwords(
    effectiveAsrMode(config.asr_model, config.asr_mode),
    runtimeLocked,
  );
  return (
    <>
      <DisabledReasonTooltip
        disabled={!canToggleHotwords}
        label={
          runtimeLocked
            ? runtimeLockedTooltip
            : t("settings.hotwords.accurateOnly")
        }
      >
        <Checkbox
          label={settingLabel(
            t("settings.hotwords.enable"),
            t("settings.hotwords.enableDescription"),
          )}
          checked={config.asr_hotwords_enabled}
          disabled={!canToggleHotwords}
          onChange={(event) =>
            onUpdateConfig("asr_hotwords_enabled", event.currentTarget.checked)
          }
        />
      </DisabledReasonTooltip>
      <DisabledReasonTooltip
        disabled={runtimeLocked}
        label={runtimeLockedTooltip}
      >
        <Group justify="space-between" align="center" wrap="nowrap">
          <Stack gap={2}>
            <Text size="sm" fw={500}>
              {t("settings.hotwords.label")}
            </Text>
            <Text size="xs" c="dimmed">
              {t("settings.hotwords.count", {
                count: config.asr_hotwords.length,
              })}
            </Text>
          </Stack>
          <Button
            variant="light"
            disabled={runtimeLocked}
            onClick={() => setHotwordsOpened(true)}
          >
            {t("settings.hotwords.manage")}
          </Button>
        </Group>
      </DisabledReasonTooltip>
      <AsrHotwordModal
        opened={hotwordsOpened}
        hotwords={config.asr_hotwords}
        disabled={runtimeLocked}
        onSuggestReadings={onSuggestReadings}
        onClose={() => setHotwordsOpened(false)}
        onSave={(hotwords) => {
          if (runtimeLocked) return;
          onUpdateConfig("asr_hotwords", hotwords);
          setHotwordsOpened(false);
        }}
      />
    </>
  );
}
