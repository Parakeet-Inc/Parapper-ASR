import { Select } from "@mantine/core";
import { useTranslation } from "react-i18next";

import {
  nemotronExportForModel,
  nemotronLatencies,
  nemotronLatencyForConfig,
  nemotronModelConfig,
} from "../../../application/asr/nemotron";
import type { AsrModelConfig } from "../../../application/types";
import { DisabledReasonTooltip, settingLabel } from "../../ui/display";

export function NemotronLatencySetting({
  modelConfig,
  disabled,
  onChange,
}: {
  modelConfig: AsrModelConfig | null;
  disabled: boolean;
  onChange: (modelConfig: AsrModelConfig) => void;
}) {
  const { t } = useTranslation();
  const exportId = nemotronExportForModel(modelConfig?.model);
  const latency = nemotronLatencyForConfig(modelConfig);
  if (!exportId || !latency) return null;
  return (
    <DisabledReasonTooltip
      disabled={disabled}
      label={t("tooltip.runtimeLocked")}
    >
      <Select
        label={settingLabel(
          t("settings.interimAsrModel.latencyLabel"),
          t("settings.interimAsrModel.latencyDescription"),
        )}
        data={nemotronLatencies.map((value) => ({
          value,
          label: t(`settings.interimAsrModel.latency${value}`),
        }))}
        value={latency}
        allowDeselect={false}
        disabled={disabled}
        onChange={(value) => {
          const selected = nemotronLatencies.find((item) => item === value);
          if (selected) onChange(nemotronModelConfig(exportId, selected));
        }}
      />
    </DisabledReasonTooltip>
  );
}
