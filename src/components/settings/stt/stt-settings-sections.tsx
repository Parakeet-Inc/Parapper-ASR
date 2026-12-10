import { Stack } from "@mantine/core";
import { useTranslation } from "react-i18next";

import {
  sttProfileEditorConfig,
  sttProfileListPresentation,
  sttProfileWithAsrModel,
  updateSttProfileFromEditorField,
} from "../../../application/stt-profiles/stt-profiles";
import type {
  ParapperConfig,
  SttProfileConfig,
} from "../../../application/types";
import { BrowserVadSettings } from "../audio/browser-vad-settings";
import { NoiseCancellationSettings } from "../audio/noise-cancellation-settings";
import { VadSettings } from "../audio/vad-settings";
import type { SettingsPanelProps } from "../settings-panel";
import { SettingsSection } from "../settings-section";
import { AsrHotwordSettings, AsrModeSetting } from "./asr-decoding-settings";
import { AsrSettings } from "./asr-settings";
import { ConnectionSettings } from "./connection-settings";
import { NemotronLatencySetting } from "./nemotron-latency-setting";
import {
  SttProfileDeleteConfirmationModal,
  SttProfileList,
  SttProfileSelector,
} from "./profile-list";

type SttSettings = Pick<
  SettingsPanelProps,
  | "capabilities"
  | "config"
  | "settingsTab"
  | "running"
  | "onUpdateConfig"
  | "downloadingModels"
  | "sttProfiles"
  | "inputAudioDevices"
  | "refreshingAudioDevices"
  | "lanInput"
  | "onSelectSttProfile"
  | "onAddSttProfile"
  | "onAddLanSttProfile"
  | "onDeleteSttProfile"
  | "onUpdateSttProfile"
  | "onSetSttProfileEnabled"
  | "onRefreshAudioDevices"
  | "onRequestLoopbackPermission"
  | "onSuggestHotwordReadings"
>;

export const SttSettingsSections: React.FC<{
  settings: SttSettings;
  selectedSttProfile: SttProfileConfig;
  profilePendingDeletion: SttProfileConfig | null;
  setProfilePendingDeletion: (profile: SttProfileConfig | null) => void;
}> = ({
  settings,
  selectedSttProfile,
  profilePendingDeletion,
  setProfilePendingDeletion,
}) => {
  const {
    capabilities,
    config,
    settingsTab,
    running,
    onUpdateConfig,
    downloadingModels,
    sttProfiles,
    inputAudioDevices,
    refreshingAudioDevices,
    lanInput,
    onSelectSttProfile,
    onAddSttProfile,
    onAddLanSttProfile,
    onDeleteSttProfile,
    onUpdateSttProfile,
    onSetSttProfileEnabled,
    onRefreshAudioDevices,
    onRequestLoopbackPermission,
    onSuggestHotwordReadings,
  } = settings;
  const { t } = useTranslation();
  const android = !!capabilities.mobile && !capabilities.browser;
  const audioProfiles = sttProfiles.filter(
    (profile) => profile.input.kind !== "lan_caption",
  );
  const selectedAudioProfile =
    audioProfiles.find((profile) => profile.id === selectedSttProfile.id) ??
    audioProfiles[0];
  const sttProfileList = sttProfileListPresentation(
    sttProfiles,
    selectedSttProfile.id,
    (number) => t("sttProfiles.defaultName", { number }),
  );
  const audioProfileList = sttProfileListPresentation(
    audioProfiles,
    selectedAudioProfile?.id ?? "",
    (number) => t("sttProfiles.defaultName", { number }),
  );
  const sttEditorConfig = selectedAudioProfile
    ? sttProfileEditorConfig(config, selectedAudioProfile)
    : config;
  const updateSttEditorConfig = <K extends keyof ParapperConfig>(
    key: K,
    value: ParapperConfig[K],
  ) => {
    if (!selectedAudioProfile) return;
    onUpdateSttProfile(selectedAudioProfile.id, (profile) =>
      updateSttProfileFromEditorField(profile, key, value),
    );
  };
  return (
    <>
      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="connection"
      >
        <Stack gap="md">
          {!capabilities.mobile && (
            <SttProfileList
              profiles={sttProfileList}
              runtimeLocked={running}
              onChange={onSelectSttProfile}
              onEnabledChange={(profileId, enabled) => {
                if (running) return;
                onSetSttProfileEnabled(profileId, enabled);
              }}
              onDelete={(profileId) => {
                const profile = sttProfiles.find(
                  (candidate) => candidate.id === profileId,
                );
                if (profile) setProfilePendingDeletion(profile);
              }}
              onAdd={onAddSttProfile}
              onAddLan={onAddLanSttProfile}
            />
          )}
          <ConnectionSettings
            key={selectedSttProfile.id}
            input={selectedSttProfile.input}
            profiles={sttProfiles}
            selectedProfileId={selectedSttProfile.id}
            profile={selectedSttProfile}
            lanInput={lanInput}
            onUpdateProfile={onUpdateSttProfile}
            inputAudioDevices={inputAudioDevices}
            runtimeLocked={running}
            mobile={capabilities.mobile}
            android={android}
            localAudioDevicesAvailable={capabilities.localAudioDevices}
            neoHttpAvailable={capabilities.externalConnectionProbe}
            refreshingAudioDevices={refreshingAudioDevices}
            onRefreshAudioDevices={onRefreshAudioDevices}
            onRequestLoopbackPermission={onRequestLoopbackPermission}
            onChange={(input) => {
              if (!selectedSttProfile || running) return;
              onUpdateSttProfile(selectedSttProfile.id, (profile) => ({
                ...profile,
                input,
              }));
            }}
          />
        </Stack>
        <SttProfileDeleteConfirmationModal
          profile={profilePendingDeletion}
          disabled={running}
          onCancel={() => setProfilePendingDeletion(null)}
          onConfirm={() => {
            if (!profilePendingDeletion || running) return;
            onDeleteSttProfile(profilePendingDeletion.id);
            setProfilePendingDeletion(null);
          }}
        />
      </SettingsSection>

      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="noise-cancellation"
      >
        {(capabilities.browser || selectedAudioProfile) && (
          <Stack gap="md">
            {!capabilities.mobile &&
              !capabilities.browser &&
              selectedAudioProfile && (
                <SttProfileSelector
                  profiles={audioProfileList}
                  value={selectedAudioProfile.id}
                  onChange={onSelectSttProfile}
                />
              )}
            <NoiseCancellationSettings
              config={capabilities.browser ? config : sttEditorConfig}
              runtimeLocked={
                running || (!!capabilities.browser && downloadingModels)
              }
              browser={capabilities.browser}
              onUpdateConfig={
                capabilities.browser ? onUpdateConfig : updateSttEditorConfig
              }
            />
          </Stack>
        )}
      </SettingsSection>

      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="vad"
      >
        {capabilities.browser ? (
          <BrowserVadSettings
            config={config}
            locked={running || downloadingModels}
            onUpdate={onUpdateConfig}
          />
        ) : (
          selectedAudioProfile && (
            <Stack gap="md">
              {!capabilities.mobile && (
                <SttProfileSelector
                  profiles={audioProfileList}
                  value={selectedAudioProfile.id}
                  onChange={onSelectSttProfile}
                />
              )}
              <VadSettings
                config={sttEditorConfig}
                runtimeLocked={running}
                onUpdateConfig={updateSttEditorConfig}
              />
            </Stack>
          )
        )}
      </SettingsSection>

      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="asr"
      >
        {capabilities.browser ? (
          <Stack gap="sm">
            <AsrModeSetting
              config={config}
              runtimeLocked={running || downloadingModels}
              onUpdateConfig={onUpdateConfig}
            />
            <NemotronLatencySetting
              modelConfig={config.interim_asr_model}
              disabled={running || downloadingModels}
              onChange={(value) => onUpdateConfig("interim_asr_model", value)}
            />
            <AsrHotwordSettings
              config={config}
              runtimeLocked={running || downloadingModels}
              onUpdateConfig={onUpdateConfig}
            />
          </Stack>
        ) : (
          selectedAudioProfile && (
            <Stack gap="md">
              {!capabilities.mobile && (
                <SttProfileSelector
                  profiles={audioProfileList}
                  value={selectedAudioProfile.id}
                  onChange={onSelectSttProfile}
                />
              )}
              <AsrSettings
                config={sttEditorConfig}
                runtimeLocked={running}
                onUpdateConfig={updateSttEditorConfig}
                onApplyAsrModel={(model) => {
                  if (running) return;
                  onUpdateSttProfile(selectedAudioProfile.id, (profile) =>
                    sttProfileWithAsrModel(profile, model),
                  );
                }}
                onSuggestHotwordReadings={onSuggestHotwordReadings}
              />
            </Stack>
          )
        )}
      </SettingsSection>
    </>
  );
};
