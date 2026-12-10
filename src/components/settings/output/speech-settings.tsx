import { Alert, Stack } from "@mantine/core";
import { useTranslation } from "react-i18next";

import { SpeechMappingRows } from "./speech-mapping-rows";
import { useVoiceList } from "./use-voice-list";
import type {
  AudioDeviceInfo,
  ParapperConfig,
} from "../../../application/types";

type SpeechSettingsProps = {
  config: ParapperConfig;
  outputAudioDevices: AudioDeviceInfo[];
  runtimeLocked: boolean;
  neoReadAloudDelaySuspected: boolean;
  yncPluginAvailable: boolean;
  android: boolean;
  onFetchNeoVoices: (port: number) => Promise<string[]>;
  onUpdateConfig: <K extends keyof ParapperConfig>(
    key: K,
    value: ParapperConfig[K],
  ) => void;
};

export const SpeechSettings: React.FC<SpeechSettingsProps> = ({
  config,
  outputAudioDevices,
  runtimeLocked,
  neoReadAloudDelaySuspected,
  yncPluginAvailable,
  android,
  onFetchNeoVoices,
  onUpdateConfig,
}) => {
  const { t } = useTranslation();
  const { voiceList, refreshingVoiceList, refreshVoiceList } = useVoiceList(
    config.ync_plugin_port,
    onFetchNeoVoices,
  );
  const shouldShowNeoReadAloudWarning =
    neoReadAloudDelaySuspected &&
    config.neo_http_enabled &&
    config.translation_enabled &&
    config.translation_mappings.some(
      (mapping) => mapping.input_source.kind !== "unassigned",
    ) &&
    config.speech_mappings.some(
      (mapping) =>
        mapping.input_source.kind !== "unassigned" &&
        !mapping.muted &&
        mapping.source_kind === "translation" &&
        mapping.backend === "ync" &&
        mapping.talker.trim() !== "",
    );

  return (
    <Stack gap="sm">
      {shouldShowNeoReadAloudWarning ? (
        <Alert color="yellow" variant="light">
          {t("speechSettings.neoReadAloudWarning")}
        </Alert>
      ) : null}
      <SpeechMappingRows
        mappings={config.speech_mappings}
        config={config}
        outputAudioDevices={outputAudioDevices}
        voiceList={voiceList}
        refreshingVoiceList={refreshingVoiceList}
        yncPluginAvailable={yncPluginAvailable}
        android={android}
        modelLocked={runtimeLocked}
        onRefreshVoiceList={() => void refreshVoiceList()}
        onChange={(speechMappings) =>
          onUpdateConfig("speech_mappings", speechMappings)
        }
      />
    </Stack>
  );
};
