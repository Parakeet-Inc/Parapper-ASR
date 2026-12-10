import { Box, Button, Flex, Loader, Paper, Stack } from "@mantine/core";
import type { ReactNode } from "react";
import { useRef } from "react";
import { useTranslation } from "react-i18next";

import { MobileRuntimeScreen } from "./mobile-runtime-screen";
import { RecognitionLog } from "./recognition-log";
import { SttProfileVolumeRow } from "./stt-profile-volume-row";
import { useSyncedLogRowHeights } from "./use-synced-log-row-heights";
import type { RuntimeState } from "../../application/app-state/use-app-state";
import { sttProfileDisplayName } from "../../application/stt-profiles/stt-profiles";
import type {
  AudioDeviceInfo,
  TranslationTextEvent,
  ParapperConfig,
  RecognizedTextEvent,
  SttProfileConfig,
} from "../../application/types";
import { zeroMinSize, zeroMinWidth } from "../ui/layout-styles";

export type RuntimePanelProps = {
  translatedTexts?: TranslationTextEvent[];
  inputAudioDevices?: AudioDeviceInfo[];
  refreshingAudioDevices?: boolean;
  onRefreshAudioDevices?: () => void;
  onOpenSettings?: () => void;
  onSelectMicrophone?: (value: string | null) => void;
  mobile?: boolean;
  localAudioDevicesAvailable?: boolean;
  config: ParapperConfig;
  profiles: SttProfileConfig[];
  recognizedTexts: RecognizedTextEvent[];
  runtime: RuntimeState;
  translationPanel?: ReactNode;
  dateTimeLocale: string;
  canStartRecognition: boolean;
  canCancelRecognitionStart?: boolean;
  canClearLogs: boolean;
  downloadingModels: boolean;
  fileExportAvailable: boolean;
  recognitionControlAvailable: boolean;
  speechControlAvailable: boolean;
  onClearRecognizedTexts: () => void;
  onSetProfileVolume: (id: string, value: number) => void;
  onToggleProfileMute: (id: string) => void;
  onOpenModelDownload: () => void;
  onStartRecognition: () => Promise<void>;
  onStopRecognition: () => Promise<void>;
  onOpenMicrophonePermissionSettings?: () => Promise<void>;
  onStopSpeech: () => Promise<void>;
  onSaveRecognitionCsv: (
    defaultFileName: string,
    content: string,
  ) => Promise<string | null>;
  onSaveAsrInputWav: (
    defaultFileName: string,
    content: number[],
  ) => Promise<string | null>;
  onPlayAudio: (samples: number[], sampleRate: number) => Promise<void>;
};

export const activeSttProfiles = (profiles: readonly SttProfileConfig[]) =>
  profiles.filter((profile) => profile.enabled);

export const RuntimePanel: React.FC<RuntimePanelProps> = (props) =>
  props.mobile ? (
    <MobileRuntimeScreen {...props} />
  ) : (
    <DesktopRuntimePanel {...props} />
  );

const DesktopRuntimePanel: React.FC<RuntimePanelProps> = ({
  mobile = false,
  config,
  profiles,
  recognizedTexts,
  runtime,
  translationPanel,
  dateTimeLocale,
  canStartRecognition,
  canCancelRecognitionStart = false,
  canClearLogs,
  downloadingModels,
  fileExportAvailable,
  recognitionControlAvailable,
  speechControlAvailable,
  onClearRecognizedTexts,
  onSetProfileVolume,
  onToggleProfileMute,
  onOpenModelDownload,
  onStartRecognition,
  onStopRecognition,
  onStopSpeech,
  onSaveRecognitionCsv,
  onSaveAsrInputWav,
  onPlayAudio,
}) => {
  const { t } = useTranslation();
  const canCancelStartup = runtime.starting && canCancelRecognitionStart;
  const panelRef = useRef<HTMLDivElement | null>(null);
  const hasTranslationPanel = Boolean(translationPanel);
  const hasYncSpeech =
    config.neo_http_enabled &&
    config.speech_mappings.some(
      (mapping) =>
        mapping.input_source.kind !== "unassigned" &&
        !mapping.muted &&
        mapping.backend === "ync" &&
        mapping.talker.trim() !== "",
    );
  const persistedProfileMode = (config.stt_profiles?.length ?? 0) > 0;
  const activeProfiles = activeSttProfiles(profiles);
  const activeAudioProfiles = activeProfiles.filter(
    (profile) => profile.input.kind !== "lan_caption",
  );
  useSyncedLogRowHeights(panelRef, hasTranslationPanel);

  return (
    <Box
      ref={panelRef}
      style={{
        flex: "1 1 0",
        ...zeroMinSize,
        display: "grid",
        gridTemplateColumns:
          hasTranslationPanel && !mobile
            ? "minmax(0, 1fr) minmax(0, 1fr)"
            : "minmax(0, 1fr)",
        gridTemplateRows:
          hasTranslationPanel && mobile
            ? "minmax(0, 1fr) minmax(0, 1fr) auto"
            : "minmax(0, 1fr) auto",
        gap: "var(--mantine-spacing-md)",
      }}
    >
      <Box style={zeroMinSize}>
        <RecognitionLog
          asrWarning={runtime.asrWarning}
          recognizedTexts={recognizedTexts}
          profiles={profiles}
          reserveLanguageBadge={profiles.some(
            (profile) => profile.asr.multilingual_enabled,
          )}
          dateTimeLocale={dateTimeLocale}
          canClearLogs={canClearLogs}
          fileExportAvailable={fileExportAvailable}
          onClear={onClearRecognizedTexts}
          onSaveRecognitionCsv={onSaveRecognitionCsv}
          onSaveAsrInputWav={onSaveAsrInputWav}
          onPlayAudio={onPlayAudio}
        />
      </Box>

      {hasTranslationPanel ? (
        <Box style={zeroMinSize}>{translationPanel}</Box>
      ) : null}

      <Paper
        withBorder
        radius="sm"
        p="md"
        style={{
          gridColumn: hasTranslationPanel && !mobile ? "1 / span 2" : "1",
          ...zeroMinWidth,
        }}
      >
        <Stack gap="md">
          <Flex align="end" gap="xs" wrap="wrap">
            {activeProfiles.length > 0 && (
              <Button
                color="primary"
                variant={
                  runtime.running || canCancelStartup ? "outline" : "filled"
                }
                miw={96}
                style={{ flexShrink: 0, whiteSpace: "nowrap" }}
                loading={
                  (runtime.starting && !canCancelStartup) ||
                  (!runtime.running &&
                    !canCancelStartup &&
                    !canStartRecognition &&
                    downloadingModels)
                }
                disabled={!recognitionControlAvailable}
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
                  if (runtime.running || canCancelStartup) {
                    void onStopRecognition();
                    return;
                  }
                  if (runtime.starting) return;
                  if (!canStartRecognition) {
                    onOpenModelDownload();
                    return;
                  }
                  void onStartRecognition();
                }}
              >
                {canCancelStartup
                  ? t("common.cancel")
                  : runtime.running
                    ? t("common.stop")
                    : canStartRecognition
                      ? t("common.start")
                      : t("settings.downloadModels.openButton")}
              </Button>
            )}
            {hasYncSpeech && speechControlAvailable ? (
              <Button
                variant="default"
                miw={128}
                style={{ flexShrink: 0, whiteSpace: "nowrap" }}
                onClick={() => void onStopSpeech()}
              >
                {t("speechSettings.stopButton")}
              </Button>
            ) : null}
          </Flex>
          <Stack gap="xs">
            {activeAudioProfiles.map((profile) => (
              <SttProfileVolumeRow
                key={profile.id}
                profile={profile}
                level={
                  runtime.inputLevelsBySource[profile.id] ??
                  (!persistedProfileMode
                    ? {
                        inputLevel: runtime.inputLevel,
                        inputLevelBeforeGain: runtime.inputLevelBeforeGain,
                      }
                    : { inputLevel: 0, inputLevelBeforeGain: 0 })
                }
                displayName={sttProfileDisplayName(profile, (number) =>
                  t("sttProfiles.defaultName", { number }),
                )}
                onSetVolume={onSetProfileVolume}
                onToggleMute={onToggleProfileMute}
              />
            ))}
          </Stack>
        </Stack>
      </Paper>
    </Box>
  );
};
