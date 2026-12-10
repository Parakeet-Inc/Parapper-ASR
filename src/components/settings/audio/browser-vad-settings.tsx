import {
  NumberInput,
  Select,
  Stack,
  Switch,
  Text,
  Tooltip,
} from "@mantine/core";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { buildTurnDetectorOptions } from "../../../application/config-state/settings-options";
import type { ParapperConfig } from "../../../application/types";
import { settingLabel } from "../../ui/display";

const timingFields = [
  ["segment_start_speech_ms", "segmentStartSpeech"],
  ["interim_result_silence_ms", "interimResultSilence"],
  ["turn_check_silence_ms", "turnCheckSilence"],
] as const;
type TimingField = (typeof timingFields)[number][0];

function TimingInput({
  value,
  label,
  description,
  descriptionAsTooltip,
  disabled,
  onSave,
}: {
  value: number;
  label: string;
  description: string;
  descriptionAsTooltip: boolean;
  disabled: boolean;
  onSave: (value: number) => void;
}) {
  const [draft, setDraft] = useState<number | string>(value);
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <NumberInput
      label={
        descriptionAsTooltip ? (
          <Tooltip
            label={description}
            multiline
            w={280}
            events={{ hover: true, focus: true, touch: true }}
          >
            <Text
              span
              size="sm"
              fw={500}
              tabIndex={0}
              style={{ cursor: "help" }}
              onClick={(event) => event.preventDefault()}
            >
              {label}
            </Text>
          </Tooltip>
        ) : (
          label
        )
      }
      description={descriptionAsTooltip ? undefined : description}
      value={draft}
      min={32}
      max={30_000}
      step={32}
      allowDecimal={false}
      clampBehavior="none"
      disabled={disabled}
      ref={inputRef}
      onChange={(next) => {
        setDraft(next);
        // The step buttons can change the input without giving it focus.
        if (
          document.activeElement !== inputRef.current &&
          typeof next === "number" &&
          next >= 32 &&
          next <= 30_000 &&
          next !== value
        ) {
          onSave(next);
        }
      }}
      onKeyDown={(event) => {
        if (event.key === "Enter") event.currentTarget.blur();
      }}
      onBlur={() => {
        const parsed = Number(draft);
        const next =
          draft !== "" && Number.isInteger(parsed)
            ? Math.max(32, Math.min(30_000, parsed))
            : value;
        setDraft(next);
        if (next !== value) onSave(next);
      }}
    />
  );
}

export function BrowserVadSettings({
  config,
  locked,
  onUpdate,
}: {
  config: ParapperConfig;
  locked: boolean;
  onUpdate: <
    K extends
      | TimingField
      | "turn_detector"
      | "interim_result_enabled"
      | "turn_rerecognize_full_on_complete",
  >(
    key: K,
    value: ParapperConfig[K],
  ) => void;
}) {
  const { t } = useTranslation();
  const useMorph = config.turn_detector === "morph";
  return (
    <Stack gap="sm">
      <Select
        label={settingLabel(
          t("settings.turnDetector.label"),
          t("settings.turnDetector.description"),
        )}
        data={buildTurnDetectorOptions(t).filter(
          (option) => option.value !== "namo",
        )}
        value={config.turn_detector}
        allowDeselect={false}
        disabled={locked}
        onChange={(value) => {
          if (value === "simple" || value === "morph")
            onUpdate("turn_detector", value);
        }}
      />
      <Switch
        label={settingLabel(
          t("settings.interimResult.label"),
          t("settings.interimResult.description"),
        )}
        checked={config.interim_result_enabled}
        disabled={locked}
        onChange={(event) =>
          onUpdate("interim_result_enabled", event.currentTarget.checked)
        }
      />

      <Tooltip
        label={t("mobile.browserModes.morphRequiresRerecognition")}
        disabled={!useMorph}
        multiline
        w={280}
        events={{ hover: true, focus: true, touch: true }}
      >
        <div tabIndex={useMorph ? 0 : undefined}>
          <Switch
            label={t("settings.turnRerecognizeFull.label")}
            checked={useMorph || config.turn_rerecognize_full_on_complete}
            disabled={locked || useMorph}
            onChange={(event) =>
              onUpdate(
                "turn_rerecognize_full_on_complete",
                event.currentTarget.checked,
              )
            }
          />
        </div>
      </Tooltip>

      {timingFields.map(([field, translation]) => {
        if (
          field === "interim_result_silence_ms" &&
          !config.interim_result_enabled
        )
          return null;
        const streamingInterim =
          field === "interim_result_silence_ms" && !!config.interim_asr_model;
        return (
          <TimingInput
            key={field + config[field]}
            label={t(`settings.${translation}.label`)}
            descriptionAsTooltip={field === "segment_start_speech_ms"}
            description={
              streamingInterim
                ? t("mobile.browserModes.interimTimingSimpleOnly")
                : field === "turn_check_silence_ms"
                  ? t("mobile.browserModes.vadCompletionSilence")
                  : t(`settings.${translation}.description`)
            }
            value={config[field]}
            disabled={locked || streamingInterim}
            onSave={(value) => onUpdate(field, value)}
          />
        );
      })}
    </Stack>
  );
}
