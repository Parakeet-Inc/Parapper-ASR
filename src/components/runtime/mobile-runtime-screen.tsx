import {
  ActionIcon,
  Alert,
  Badge,
  Box,
  Button,
  Divider,
  Group,
  Loader,
  Paper,
  Progress,
  Select,
  Stack,
  Text,
  Title,
} from "@mantine/core";
import { Fragment, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { InputGainSlider } from "./input-gain-slider";
import type { RuntimePanelProps } from "./runtime-panel";
import { StatusBadges } from "./status-badges";
import { recognitionSourceRowId } from "../../application/app-state/recognition-source";
import { buildTranslationLogRows } from "../../application/app-state/translation-log-rows";
import {
  buildAndroidMicrophoneOptions,
  SYSTEM_DEFAULT_INPUT_VALUE,
} from "../../application/config-state/audio-devices";
import { formatInputGainDb } from "../../application/config-state/input-gain";
import type { RecognizedTextEvent } from "../../application/types";
import {
  mobileScreenStyle,
  useMobileDeviceDropdown,
} from "../settings/mobile-settings-shell";

export const MobileRecognitionCard: React.FC<{
  event: RecognizedTextEvent;
  dateTimeLocale: string;
  translations?: ReturnType<typeof buildTranslationLogRows>[number]["entries"];
}> = ({ event, dateTimeLocale, translations = [] }) => {
  const { t } = useTranslation();
  return (
    <Paper
      withBorder
      radius="sm"
      p="sm"
      data-recognition-final={event.is_final}
      data-mobile-turn={recognitionSourceRowId(event.source)}
    >
      <Stack gap="xs">
        <Group gap="xs" wrap="wrap">
          <Badge variant="light" size="sm">
            ASR
          </Badge>
          {event.detected_language && (
            <Badge variant="light" size="sm">
              {event.detected_language.toUpperCase()}
            </Badge>
          )}
          <Text size="xs" c="dimmed">
            {new Date(event.recognized_at_millis).toLocaleTimeString(
              dateTimeLocale,
            )}
          </Text>
          <Text size="xs" c="dimmed">
            {event.elapsed_millis} ms
          </Text>
        </Group>
        <Text
          data-mobile-recognition-text
          style={{
            whiteSpace: "pre-wrap",
            overflowWrap: "anywhere",
            lineHeight: 1.6,
          }}
        >
          {event.text}
        </Text>
        {translations.map((entry) =>
          entry.kind === "placeholder" ? null : (
            <Fragment key={entry.kind === "ready" ? entry.event.id : entry.id}>
              <Divider />
              <Group gap="xs">
                <Badge size="sm" variant="light">
                  {entry.kind === "ready"
                    ? entry.event.target_lang
                    : entry.target_lang}
                </Badge>
                {entry.kind === "ready" && (
                  <Text size="xs" c="dimmed">
                    {entry.event.elapsed_millis} ms
                  </Text>
                )}
              </Group>
              <Text
                style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}
                c={
                  entry.kind === "ready" && entry.event.status === "failure"
                    ? "red"
                    : undefined
                }
              >
                {entry.kind === "pending"
                  ? t("translationLog.pending")
                  : entry.event.translated_text ||
                    entry.event.error ||
                    t("translationLog.errorBadge")}
              </Text>
            </Fragment>
          ),
        )}
      </Stack>
    </Paper>
  );
};

export const MobileRuntimeScreen: React.FC<RuntimePanelProps> = (props) => {
  const { t } = useTranslation();
  const {
    config,
    profiles,
    runtime,
    recognizedTexts,
    translatedTexts = [],
    inputAudioDevices = [],
    localAudioDevicesAvailable = true,
  } = props;
  const profile = profiles[0];
  const microphoneDropdown = useMobileDeviceDropdown(220);
  const [volume, setVolume] = useState(profile?.input.volume_db ?? 0);
  useEffect(
    () => setVolume(profile?.input.volume_db ?? 0),
    [profile?.input.volume_db],
  );
  const scrollRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (scrollRef.current)
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [recognizedTexts, translatedTexts]);
  const translations = config.translation_enabled
    ? buildTranslationLogRows(config, recognizedTexts, translatedTexts)
    : [];
  const locked = runtime.running || runtime.starting;
  const canCancelStartup = runtime.starting && props.canCancelRecognitionStart;
  const permissionError = runtime.lastError?.errorType;
  const level = profile
    ? (runtime.inputLevelsBySource[profile.id] ?? runtime)
    : runtime;
  return (
    <Stack
      gap="sm"
      style={{ ...mobileScreenStyle, overflowY: "auto" }}
      data-mobile-runtime
    >
      <Group justify="space-between" wrap="nowrap">
        <Title order={3}>Parapper</Title>
        <Box style={{ minWidth: 0, overflowX: "auto" }}>
          <StatusBadges runtime={runtime} nativeConnectionsAvailable={false} />
        </Box>
        <ActionIcon
          size="lg"
          variant="subtle"
          aria-label={t("tabs.settings")}
          onClick={props.onOpenSettings}
        >
          ⚙
        </ActionIcon>
      </Group>
      <Group justify="space-between">
        <Text size="sm" fw={600}>
          {t("recognitionLog.title")}
        </Text>
        <Button
          size="compact-xs"
          variant="subtle"
          disabled={!props.canClearLogs}
          onClick={props.onClearRecognizedTexts}
        >
          {t("common.resetLogs")}
        </Button>
      </Group>
      {runtime.asrWarning && (
        <Text size="xs" c="orange">
          {runtime.asrWarning}
        </Text>
      )}
      <Box ref={scrollRef} style={{ flex: 1, minHeight: 0, overflowY: "auto" }}>
        <Stack gap="xs">
          {recognizedTexts.length ? (
            recognizedTexts.map((event) => (
              <MobileRecognitionCard
                key={recognitionSourceRowId(event.source)}
                event={event}
                dateTimeLocale={props.dateTimeLocale}
                translations={
                  translations.find(
                    (row) => row.rowId === recognitionSourceRowId(event.source),
                  )?.entries
                }
              />
            ))
          ) : (
            <Text size="sm" c="dimmed">
              {t("recognitionLog.empty")}
            </Text>
          )}
        </Stack>
      </Box>
      <Paper withBorder p="sm" radius="sm">
        <Stack gap="sm">
          {profile && (
            <>
              {localAudioDevicesAvailable && (
                <Group align="end" gap="xs" wrap="nowrap">
                  <Select
                    {...microphoneDropdown}
                    style={{ flex: 1, minWidth: 0 }}
                    size="sm"
                    aria-label={t("mobile.microphone")}
                    placeholder={t("mobile.microphone")}
                    disabled={locked}
                    allowDeselect={false}
                    data={buildAndroidMicrophoneOptions(
                      inputAudioDevices,
                      t("mobile.systemDefaultMicrophone"),
                      (kind) => t(`audioInputKind.${kind}`),
                    )}
                    value={
                      profile.input.device_host && profile.input.device_id
                        ? `${profile.input.device_host}\u0000${profile.input.device_id}`
                        : SYSTEM_DEFAULT_INPUT_VALUE
                    }
                    onChange={(value) =>
                      props.onSelectMicrophone?.(
                        value === SYSTEM_DEFAULT_INPUT_VALUE ? null : value,
                      )
                    }
                  />
                  <ActionIcon
                    size="lg"
                    variant="default"
                    disabled={locked}
                    loading={props.refreshingAudioDevices}
                    aria-label={t("mobile.refreshDevices")}
                    onClick={props.onRefreshAudioDevices}
                  >
                    ⟳
                  </ActionIcon>
                </Group>
              )}
              <Progress
                aria-label={t("sttProfiles.inputLevel")}
                value={Math.max(
                  0,
                  Math.min(
                    100,
                    (20 * Math.log10(Math.max(level.inputLevel, 0.00001)) +
                      50) *
                      2,
                  ),
                )}
                color={level.inputLevelBeforeGain > 0.89 ? "red" : "blue"}
                size="sm"
              />
              <Group gap="sm" wrap="nowrap">
                <ActionIcon
                  size="lg"
                  variant={profile.input.muted ? "filled" : "default"}
                  color={profile.input.muted ? "red" : undefined}
                  aria-label={t(
                    profile.input.muted
                      ? "sttProfiles.unmute"
                      : "sttProfiles.mute",
                  )}
                  onClick={() => props.onToggleProfileMute(profile.id)}
                >
                  {profile.input.muted ? "🔇" : "🎙"}
                </ActionIcon>
                <InputGainSlider
                  style={{ flex: 1 }}
                  aria-label={t("sttProfiles.volumeLabel")}
                  value={volume}
                  onChange={setVolume}
                  onChangeEnd={(value) =>
                    props.onSetProfileVolume(profile.id, value)
                  }
                />
                <Text size="xs" c="dimmed" w={64} ta="right">
                  {formatInputGainDb(volume, t("sttProfiles.volumeMuted"))}
                </Text>
              </Group>
            </>
          )}
          {permissionError === "MICROPHONE_UNAVAILABLE" && (
            <Alert color="red" role="alert">
              {t("mobile.microphoneUnavailable")}
            </Alert>
          )}
          {permissionError === "MICROPHONE_PERMISSION_DENIED" && (
            <Alert color="yellow" role="status">
              {t("mobile.microphonePermissionDenied")}
            </Alert>
          )}
          {permissionError === "MICROPHONE_PERMISSION_SETTINGS" && (
            <Alert color="yellow" role="status">
              <Stack gap="xs">
                <Text size="sm">
                  {t("mobile.microphonePermissionSettings")}
                </Text>
                <Button
                  onClick={() =>
                    void props.onOpenMicrophonePermissionSettings?.()
                  }
                  size="compact-md"
                  variant="light"
                >
                  {t("mobile.openMicrophonePermissionSettings")}
                </Button>
              </Stack>
            </Alert>
          )}
          <Button
            fullWidth
            size="md"
            loading={
              (runtime.starting && !canCancelStartup) ||
              (!runtime.running &&
                !canCancelStartup &&
                !props.canStartRecognition &&
                props.downloadingModels)
            }
            disabled={!props.recognitionControlAvailable}
            variant={runtime.running || canCancelStartup ? "outline" : "filled"}
            leftSection={
              canCancelStartup ? (
                <Loader
                  size="xs"
                  color="currentColor"
                  role="status"
                  aria-label={t("common.startingRecognition")}
                />
              ) : undefined
            }
            onClick={() => {
              if (runtime.running || canCancelStartup)
                void props.onStopRecognition();
              else if (!props.canStartRecognition) props.onOpenModelDownload();
              else void props.onStartRecognition();
            }}
          >
            {t(
              canCancelStartup
                ? "common.cancel"
                : runtime.running
                  ? "common.stop"
                  : "common.start",
            )}
          </Button>
          {config.speech_mappings.some(
            (mapping) =>
              mapping.input_source.kind !== "unassigned" && !mapping.muted,
          ) &&
            props.speechControlAvailable && (
              <Button
                variant="light"
                fullWidth
                onClick={() => void props.onStopSpeech()}
              >
                {t("mobile.stopSpeech")}
              </Button>
            )}
        </Stack>
      </Paper>
    </Stack>
  );
};
