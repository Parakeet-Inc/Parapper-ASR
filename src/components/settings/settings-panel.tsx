import { Anchor, Stack, Title } from "@mantine/core";
import { type ReactNode, useState } from "react";
import { useTranslation } from "react-i18next";

import { DesktopSettingsShell } from "./desktop-settings-shell";
import { MobileSettingsShell } from "./mobile-settings-shell";
import { BrowserModeSettings } from "./model-assets/browser-mode-settings";
import { ModelAssetsSettings } from "./model-assets/model-assets-settings";
import { OtherSettings } from "./other-settings";
import { OutputSettingsSections } from "./output/output-settings-sections";
import {
  browserModelNavigation,
  browserSttNavigation,
  lanConnectionNavigation,
  settingsNavigationForDevice,
} from "./settings-navigation";
import { tabIconByTab } from "./settings-navigation-icons";
import { SettingsSection } from "./settings-section";
import { SttSettingsSections } from "./stt/stt-settings-sections";
import type { BrowserDownloadState } from "../../application/app-state/use-model-downloads";
import type {
  BrowserModeId,
  BrowserModelService,
  FrontendCapabilities,
  RustLicensesDocument,
} from "../../application/frontend-services";
import type {
  AudioDeviceInfo,
  ConfigPreset,
  LocalTranslationModel,
  ModelDownloadProgress,
  ModelStatus,
  ParapperConfig,
  SttProfileConfig,
  TranslationHttpListenerStatus,
} from "../../application/types";
import { Licenses } from "../ui/licenses";

export type SettingsPanelProps = {
  config: ParapperConfig;
  capabilities: FrontendCapabilities;
  outputAudioDevices: AudioDeviceInfo[];
  settingsOpen: boolean;
  settingsTab: string | null;
  running: boolean;
  translationSpeechDelaySuspected: boolean;
  modelStatus: ModelStatus | null;
  downloadingModels: boolean;
  modelDownloadProgress: ModelDownloadProgress | null;
  configPresets: ConfigPreset[];
  sttProfiles: SttProfileConfig[];
  selectedSttProfileId: string;
  inputAudioDevices: AudioDeviceInfo[];
  refreshingAudioDevices: boolean;
  onSettingsOpenChange: (open: boolean) => void;
  onSettingsTabChange: (tab: string | null) => void;
  onUpdateConfig: <K extends keyof ParapperConfig>(
    key: K,
    value: ParapperConfig[K],
  ) => void;
  browserModels?: BrowserModelService;
  lanCaptionConnected?: boolean;
  browserDownload?: BrowserDownloadState | null;
  onSelectBrowserMode: (mode: BrowserModeId) => Promise<void>;
  onDeleteStoredBrowserModels: () => Promise<void>;
  onSuggestHotwordReadings: (surface: string) => Promise<string[]>;
  onDownloadSelectedModels: () => void;
  onDownloadLocalTranslationModel: (
    model: LocalTranslationModel,
  ) => Promise<boolean>;
  onResetConfig: () => Promise<unknown>;
  onSaveConfigPreset: (name: string) => Promise<ConfigPreset[]>;
  onDeleteConfigPreset: (name: string) => Promise<ConfigPreset[]>;
  onApplyConfigPreset: (config: ParapperConfig) => void;
  onSelectSttProfile: (profileId: string) => void;
  onAddSttProfile: () => void;
  onAddLanSttProfile?: () => void;
  lanInput?: ReactNode;
  lanConnection?: ReactNode;
  onDeleteSttProfile: (profileId: string) => void;
  onUpdateSttProfile: (
    profileId: string,
    update: (profile: SttProfileConfig) => SttProfileConfig,
  ) => void;
  onSetSttProfileEnabled: (profileId: string, enabled: boolean) => void;
  onSetDeveloperConnectionEnabled: (enabled: boolean) => void;
  onRefreshAudioDevices: () => void;
  onRequestLoopbackPermission: () => Promise<void>;
  onFindNeoPort: () => Promise<number | null>;
  onFindYncPluginPort: () => Promise<number | null>;
  onFetchNeoVoices: (port: number) => Promise<string[]>;
  onGetTranslationServerStatus: () => Promise<TranslationHttpListenerStatus>;
  onGetLocalTranslationInstalled: (
    model: LocalTranslationModel,
  ) => Promise<boolean>;
  onStartTranslationServer: (
    port: number,
    model: LocalTranslationModel,
  ) => Promise<TranslationHttpListenerStatus>;
  onStopTranslationServer: () => Promise<TranslationHttpListenerStatus>;
  onOpenExternalUrl: (url: string) => Promise<void>;
  onLoadRustLicenses: () => Promise<RustLicensesDocument>;
};

export const SettingsPanel: React.FC<SettingsPanelProps> = (props) => {
  const {
    capabilities,
    config,
    settingsTab: requestedTab,
    running,
    onUpdateConfig,
    settingsOpen,
    modelStatus,
    downloadingModels,
    modelDownloadProgress,
    configPresets,
    sttProfiles,
    selectedSttProfileId,
    onSettingsOpenChange,
    onSettingsTabChange,
    browserModels,
    lanCaptionConnected,
    browserDownload,
    onSelectBrowserMode,
    onDeleteStoredBrowserModels,
    lanConnection,
    onDownloadSelectedModels,
    onResetConfig,
    onSaveConfigPreset,
    onDeleteConfigPreset,
    onApplyConfigPreset,
    onOpenExternalUrl,
    onLoadRustLicenses,
  } = props;
  const { t } = useTranslation();
  const [saving, setSaving] = useState(false);
  const [profilePendingDeletion, setProfilePendingDeletion] =
    useState<SttProfileConfig | null>(null);
  const selectedSttProfile =
    sttProfiles.find((profile) => profile.id === selectedSttProfileId) ??
    sttProfiles[0];
  if (!selectedSttProfile) return null;
  const settingsTab =
    requestedTab === "lan-connection" && !lanConnection ? null : requestedTab;

  const resetConfig = async () => {
    setSaving(true);
    try {
      await onResetConfig();
    } finally {
      setSaving(false);
    }
  };

  const sections = (
    <>
      <SttSettingsSections
        settings={props}
        selectedSttProfile={selectedSttProfile}
        profilePendingDeletion={profilePendingDeletion}
        setProfilePendingDeletion={setProfilePendingDeletion}
      />
      <OutputSettingsSections settings={{ ...props, settingsTab }} />
      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="other"
      >
        <OtherSettings
          config={config}
          saving={saving}
          running={running}
          presets={configPresets}
          onUpdateConfig={onUpdateConfig}
          onResetConfig={() => void resetConfig()}
          onSavePreset={onSaveConfigPreset}
          onDeletePreset={onDeleteConfigPreset}
          onApplyPreset={onApplyConfigPreset}
        />
      </SettingsSection>

      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="downloads"
      >
        {capabilities.browser ? (
          <Stack gap="sm">
            <Title order={4}>{t("mobile.browserModelTab")}</Title>
            {browserModels && (
              <BrowserModeSettings
                service={browserModels}
                lanCaptionConnected={lanCaptionConnected}
                locked={running || downloadingModels}
                modelStatus={modelStatus}
                download={browserDownload}
                onSelect={onSelectBrowserMode}
                onDelete={onDeleteStoredBrowserModels}
              />
            )}
            <Anchor
              size="sm"
              c="blue"
              underline="always"
              w="fit-content"
              href={import.meta.env.BASE_URL + "licenses/index.html"}
              target="_blank"
              rel="noreferrer"
            >
              {t("tabs.licenses")}
            </Anchor>
          </Stack>
        ) : capabilities.modelManagement ? (
          <ModelAssetsSettings
            modelStatus={modelStatus}
            downloading={downloadingModels}
            progress={modelDownloadProgress}
            runtimeLocked={running}
            onDownload={onDownloadSelectedModels}
          />
        ) : null}
      </SettingsSection>
      <SettingsSection
        mobile={capabilities.mobile}
        active={settingsTab}
        value="licenses"
      >
        <Licenses
          onOpenExternalUrl={onOpenExternalUrl}
          onLoadRustLicenses={onLoadRustLicenses}
        />
      </SettingsSection>
    </>
  );

  if (capabilities.mobile) {
    return settingsOpen ? (
      <MobileSettingsShell
        active={settingsTab}
        navigation={
          capabilities.browser
            ? [
                ...browserSttNavigation,
                ...(lanConnection ? [lanConnectionNavigation] : []),
              ]
            : settingsNavigationForDevice(Boolean(lanConnection))
        }
        leadingItem={capabilities.browser ? browserModelNavigation : undefined}
        icons={tabIconByTab}
        onNavigate={onSettingsTabChange}
        onClose={() => onSettingsOpenChange(false)}
      >
        {sections}
      </MobileSettingsShell>
    ) : null;
  }
  return (
    <DesktopSettingsShell
      browser={!!capabilities.browser}
      hasLanConnection={Boolean(lanConnection)}
      settingsOpen={settingsOpen}
      settingsTab={settingsTab}
      onSettingsOpenChange={onSettingsOpenChange}
      onSettingsTabChange={onSettingsTabChange}
    >
      {sections}
    </DesktopSettingsShell>
  );
};
