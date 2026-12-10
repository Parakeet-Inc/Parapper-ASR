import { Stack } from "@mantine/core";

import type { SettingsPanelProps } from "../settings-panel";
import { SettingsSection } from "../settings-section";
import { ExternalAppSettings } from "./external-app-settings";
import { SpeechSettings } from "./speech-settings";
import { TranslationSettings } from "./translation-settings";

type OutputSettings = Pick<
  SettingsPanelProps,
  | "capabilities"
  | "config"
  | "settingsTab"
  | "running"
  | "onUpdateConfig"
  | "sttProfiles"
  | "lanConnection"
  | "outputAudioDevices"
  | "translationSpeechDelaySuspected"
  | "onFindNeoPort"
  | "onFindYncPluginPort"
  | "onSetDeveloperConnectionEnabled"
  | "onUpdateSttProfile"
  | "onDownloadLocalTranslationModel"
  | "onGetTranslationServerStatus"
  | "onGetLocalTranslationInstalled"
  | "onStartTranslationServer"
  | "onStopTranslationServer"
  | "onFetchNeoVoices"
>;

export const OutputSettingsSections: React.FC<{ settings: OutputSettings }> = ({
  settings,
}) => {
  const {
    capabilities,
    config,
    settingsTab,
    running,
    onUpdateConfig,
    sttProfiles,
    lanConnection,
    outputAudioDevices,
    translationSpeechDelaySuspected,
    onFindNeoPort,
    onFindYncPluginPort,
    onSetDeveloperConnectionEnabled,
    onUpdateSttProfile,
    onDownloadLocalTranslationModel,
    onGetTranslationServerStatus,
    onGetLocalTranslationInstalled,
    onStartTranslationServer,
    onStopTranslationServer,
    onFetchNeoVoices,
  } = settings;
  const android = !!capabilities.mobile && !capabilities.browser;
  return (
    <>
      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="external-apps"
      >
        {!lanConnection && (
          <ExternalAppSettings
            config={config}
            sttProfiles={sttProfiles}
            runtimeLocked={running}
            nativeConnectionsAvailable={capabilities.externalConnectionProbe}
            onFindNeoPort={onFindNeoPort}
            onFindYncPluginPort={onFindYncPluginPort}
            onSetDeveloperConnectionEnabled={onSetDeveloperConnectionEnabled}
            onSetSttProfileNeoHttpEnabled={(profileId, enabled) => {
              if (running) return;
              onUpdateSttProfile(profileId, (profile) => ({
                ...profile,
                neo_http_enabled: enabled,
              }));
            }}
            onSetSttProfileDeveloperHttpEnabled={(profileId, enabled) => {
              if (running) return;
              onUpdateSttProfile(profileId, (profile) => ({
                ...profile,
                developer_http_enabled: enabled,
              }));
            }}
            onUpdateConfig={onUpdateConfig}
          />
        )}
      </SettingsSection>
      {lanConnection && (
        <SettingsSection
          mobile={capabilities.mobile}
          active={settingsTab}
          value="lan-connection"
        >
          <Stack gap="sm">{lanConnection}</Stack>
        </SettingsSection>
      )}

      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="translation"
      >
        <TranslationSettings
          config={config}
          runtimeLocked={running}
          yncPluginAvailable={capabilities.externalConnectionProbe}
          android={android}
          localTranslationServerAvailable={capabilities.localTranslationServer}
          onUpdateConfig={onUpdateConfig}
          onDownloadServerModel={onDownloadLocalTranslationModel}
          onGetTranslationServerStatus={onGetTranslationServerStatus}
          onGetLocalTranslationInstalled={onGetLocalTranslationInstalled}
          onStartTranslationServer={onStartTranslationServer}
          onStopTranslationServer={onStopTranslationServer}
        />
      </SettingsSection>

      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="speech"
      >
        <SpeechSettings
          config={config}
          outputAudioDevices={outputAudioDevices}
          runtimeLocked={running}
          neoReadAloudDelaySuspected={translationSpeechDelaySuspected}
          yncPluginAvailable={capabilities.externalConnectionProbe}
          android={android}
          onFetchNeoVoices={onFetchNeoVoices}
          onUpdateConfig={onUpdateConfig}
        />
      </SettingsSection>
    </>
  );
};
