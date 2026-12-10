import { ActionIcon, Box, Flex, Progress, Text, Tooltip } from "@mantine/core";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { InputGainSlider } from "./input-gain-slider";
import { STT_PROFILE_DISPLAY_COLOR_CSS } from "./stt-profile-colors";
import { createVolumeUpdates } from "./volume-updates";
import { formatInputGainDb } from "../../application/config-state/input-gain";
import type { SttProfileConfig } from "../../application/types";
import { notificationColor } from "../ui/theme";

import IconVolumeOff from "~icons/material-symbols/volume-off";
import IconVolumeUp from "~icons/material-symbols/volume-up";

type SttProfileVolumeRowProps = {
  profile: SttProfileConfig;
  displayName: string;
  level: {
    inputLevel: number;
    inputLevelBeforeGain: number;
  };
  onSetVolume: (id: string, value: number) => void;
  onToggleMute: (id: string) => void;
};

export const SttProfileVolumeRow: React.FC<SttProfileVolumeRowProps> = ({
  profile,
  displayName,
  level,
  onSetVolume,
  onToggleMute,
}) => {
  const { t } = useTranslation();
  const [volumeDraft, setVolumeDraft] = useState(profile.input.volume_db);
  const sendVolume = useRef(onSetVolume);
  sendVolume.current = onSetVolume;
  const [volumeUpdates] = useState(() =>
    createVolumeUpdates(profile.input.volume_db, (value) =>
      sendVolume.current(profile.id, value),
    ),
  );
  useEffect(() => () => volumeUpdates.cancel(), [volumeUpdates]);
  useEffect(() => {
    if (volumeUpdates.sync(profile.input.volume_db)) {
      setVolumeDraft(profile.input.volume_db);
    }
  }, [profile.input.volume_db, volumeUpdates]);

  const inputLevelColor = getInputLevelColor(
    level.inputLevel,
    level.inputLevelBeforeGain,
  );
  const muteLabel = profile.input.muted
    ? t("sttProfiles.unmute")
    : t("sttProfiles.mute");

  return (
    <Flex align="center" gap="xs" wrap="nowrap" style={{ minWidth: 0 }}>
      <Box
        aria-hidden
        data-stt-profile-color={profile.display_color}
        w={10}
        h={10}
        style={{
          flex: "0 0 auto",
          borderRadius: "50%",
          backgroundColor: STT_PROFILE_DISPLAY_COLOR_CSS[profile.display_color],
        }}
      />
      <Text
        size="sm"
        fw={500}
        title={displayName}
        style={{
          flex: "0 1 9rem",
          minWidth: 0,
          overflow: "hidden",
          textOverflow: "ellipsis",
          whiteSpace: "nowrap",
        }}
      >
        {displayName}
      </Text>
      <Tooltip label={muteLabel} withArrow openDelay={300}>
        <ActionIcon
          aria-label={`${displayName}: ${muteLabel}`}
          variant={profile.input.muted ? "filled" : "default"}
          color={profile.input.muted ? "red" : "gray"}
          onClick={() => onToggleMute(profile.id)}
        >
          {profile.input.muted ? <IconVolumeOff /> : <IconVolumeUp />}
        </ActionIcon>
      </Tooltip>
      <InputGainSlider
        aria-label={`${displayName}: ${t("sttProfiles.volumeLabel")}`}
        value={volumeDraft}
        style={{ flex: "1 1 10rem", minWidth: 96 }}
        onChange={(value) => {
          setVolumeDraft(value);
          volumeUpdates.push(value);
        }}
      />
      <Box
        role="img"
        aria-label={`${displayName}: ${t("sttProfiles.inputLevel")}`}
        style={{ flex: "1 1 9rem", minWidth: 64 }}
      >
        <MeterWithThresholds
          linear={level.inputLevel}
          color={inputLevelColor}
          thresholds={inputMeterThresholds}
        />
      </Box>
      <Text
        size="xs"
        c="dimmed"
        ta="right"
        style={{ width: 64, fontVariantNumeric: "tabular-nums" }}
      >
        {formatInputGainDb(volumeDraft, t("sttProfiles.volumeMuted"))}
      </Text>
    </Flex>
  );
};

const INPUT_PRE_GAIN_ERROR_DB = -1;
const INPUT_LEVEL_WARN_DB = 0;
const LEVEL_METER_MIN_DB = -50;
const METER_MAX_DB = 5;
const METER_THRESHOLD_COLOR = "#868e96";

const inputMeterThresholds = [
  { db: INPUT_LEVEL_WARN_DB, color: METER_THRESHOLD_COLOR },
];

const linearToDb = (linear: number, minDb = LEVEL_METER_MIN_DB) => {
  if (!Number.isFinite(linear) || linear <= 0) {
    return minDb;
  }
  return Math.max(20 * Math.log10(linear), minDb);
};

const meterDbToProgress = (db: number) => {
  const clampedDb = Math.max(LEVEL_METER_MIN_DB, Math.min(METER_MAX_DB, db));
  return (
    ((clampedDb - LEVEL_METER_MIN_DB) / (METER_MAX_DB - LEVEL_METER_MIN_DB)) *
    100
  );
};

const getInputLevelColor = (postGainLinear: number, preGainLinear: number) => {
  const preGainDb = linearToDb(preGainLinear, LEVEL_METER_MIN_DB);
  if (preGainDb > INPUT_PRE_GAIN_ERROR_DB) {
    return notificationColor.error;
  }
  const postGainDb = linearToDb(postGainLinear, LEVEL_METER_MIN_DB);
  if (postGainDb > INPUT_LEVEL_WARN_DB) {
    return notificationColor.warn;
  }
  return notificationColor.primary;
};

const MeterWithThresholds: React.FC<{
  linear: number;
  color: string;
  thresholds: Array<{ db: number; color: string }>;
}> = ({ linear, color, thresholds }) => (
  <Box pos="relative">
    <Progress
      value={meterDbToProgress(linearToDb(linear, LEVEL_METER_MIN_DB))}
      color={color}
      size="sm"
    />
    {thresholds.map((threshold, idx) => (
      <Box
        key={`${threshold.db}-${idx}`}
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          left: `calc(${meterDbToProgress(threshold.db)}% - 1px)`,
          width: "2px",
          backgroundColor: threshold.color,
          opacity: 0.95,
          pointerEvents: "none",
        }}
      />
    ))}
  </Box>
);
