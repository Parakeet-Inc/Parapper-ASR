import { Group, Stack, Text } from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useEffect, useMemo } from "react";
import { useTranslation } from "react-i18next";

import { useAppState } from "./application/app-state/use-app-state";
import { configWithDeveloperConnectionEnabled } from "./application/config-state/developer-connection";
import { useConfigPresets } from "./application/config-state/use-config-presets";
import { useConfigState } from "./application/config-state/use-config-state";
import type {
  FrontendCapabilities,
  FrontendServices,
} from "./application/frontend-services";
import {
  addLanSttProfile,
  addSttProfile,
  deleteSttProfile,
  effectiveSttProfiles,
  setSttProfileEnabled,
  updateSttProfile,
} from "./application/stt-profiles/stt-profiles";
import { useSttProfileSelection } from "./application/stt-profiles/use-stt-profile-selection";
import type { ParapperConfig } from "./application/types";
import { AppHeader } from "./components/app/app-header";
import { LanCaptionReceiver } from "./components/lan-caption/lan-caption-receiver";
import { LanCaptionSender } from "./components/lan-caption/lan-caption-sender";
import {
  LanConnectionPanel,
  type LanCaptionClient,
} from "./components/lan-caption/lan-connection-panel";
import { RuntimePanel } from "./components/runtime/runtime-panel";
import { TranslationSidePanel } from "./components/runtime/translation-side-panel";
import { OnboardingModal } from "./components/settings/model-assets/onboarding-modal";
import { SettingsPanel } from "./components/settings/settings-panel";
import { zeroMinHeight } from "./components/ui/layout-styles";
import { notificationColor } from "./components/ui/theme";
import { availableLanguages, normalizeLanguage } from "./i18n";

export const App: React.FC<{
  services: FrontendServices;
  capabilities: FrontendCapabilities;
  captionClient?: LanCaptionClient;
}> = ({ services, capabilities, captionClient }) => {
  const { i18n, t } = useTranslation();
  const {
    config,
    setConfig,
    setAppliedConfig,
    configRef,
    updateConfig,
    replaceConfig,
    waitForConfigSave,
    resetConfig: resetConfigInner,
  } = useConfigState(services.config, t);
  const {
    runtime,
    model,
    ui,
    setUi,
    onboarding,
    setOnboarding,
    inputAudioDevices,
    outputAudioDevices,
    refreshingAudioDevices,
    recognizedTexts,
    setRecognizedTexts,
    translatedTexts,
    setTranslatedTexts,
    refreshAudioDevices,
    downloadSelectedModels,
    downloadLocalTranslationModel,
    deleteStoredBrowserModels,
    selectBrowserMode,
    browserDownload,
    startRecognition,
    stopRecognition,
    openMicrophonePermissionSettings,
    stopSpeech,
    ensureLoopbackPermission,
  } = useAppState({
    services,
    capabilities,
    config,
    configRef,
    setConfig,
    setAppliedConfig,
    t,
  });
  const sttProfiles = config ? effectiveSttProfiles(config) : [];
  const { selectedProfileId, selectProfile } =
    useSttProfileSelection(sttProfiles);
  const openCaptionConnection = captionClient?.openConnection;
  useEffect(() => {
    if (openCaptionConnection) {
      setUi((current) => ({
        ...current,
        settingsOpen: true,
        settingsTab: "lan-connection",
      }));
    }
  }, [openCaptionConnection, setUi]);

  const languageOptions = useMemo(
    () =>
      availableLanguages.map((language) => ({
        label: t(language.labelKey),
        value: language.code,
      })),
    [t],
  );

  const currentLanguage = normalizeLanguage(
    i18n.resolvedLanguage ?? i18n.language,
  );
  const changeLanguage = (language: string) => {
    void i18n.changeLanguage(normalizeLanguage(language));
  };
  const dateTimeLocale = currentLanguage === "en" ? "en-US" : "ja-JP";
  const { configPresets, saveConfigPreset, deleteConfigPreset } =
    useConfigPresets(services.presets, t);

  if (!config) {
    return (
      <Stack w="100vw" h="100vh" align="center" justify="center">
        <Text>{t("app.loading")}</Text>
      </Stack>
    );
  }

  const applyPresetAndDownloadModels = async (presetConfig: ParapperConfig) => {
    replaceConfig(presetConfig);
    return downloadSelectedModels(presetConfig);
  };

  const modelsMissing =
    capabilities.modelManagement &&
    (model.status?.vad.installed === false ||
      model.status?.asr.installed === false ||
      model.status?.japanese_morph?.installed === false ||
      model.status?.language_id?.installed === false ||
      model.status?.turn_detectors.some((status) => !status.installed) ===
        true ||
      model.status?.tts.some((status) => !status.installed) === true ||
      model.status?.local_translation?.installed === false ||
      model.status?.noise_cancellation?.installed === false);
  const canStartRecognition =
    !modelsMissing && (!capabilities.browser || model.status !== null);
  const runtimeLocked = runtime.running || runtime.starting;
  const lanReceiver =
    !capabilities.mobile && capabilities.externalConnectionProbe
      ? services.lanCaptionReceiver
      : undefined;
  const selectedProfile = sttProfiles.find(
    ({ id }) => id === selectedProfileId,
  );
  const addLanProfile = () => {
    if (!lanReceiver || runtimeLocked) return;
    const nextConfig = addLanSttProfile(config);
    const added = effectiveSttProfiles(nextConfig).at(-1);
    replaceConfig(nextConfig);
    if (added) selectProfile(added.id);
  };
  const updateProfile = (
    profileId: string,
    update: (
      profile: (typeof sttProfiles)[number],
    ) => (typeof sttProfiles)[number],
  ) => replaceConfig((current) => updateSttProfile(current, profileId, update));
  const addProfile = () => {
    if (capabilities.mobile || runtimeLocked || !selectedProfileId) return;
    const nextConfig = addSttProfile(
      config,
      selectedProfileId,
      inputAudioDevices,
    );
    if (!nextConfig) {
      notifications.show({
        title: t("notifications.sttProfileAddFailed.title"),
        message: t("notifications.sttProfileAddFailed.message"),
        color: notificationColor.warn,
      });
      return;
    }
    const added = effectiveSttProfiles(nextConfig).at(-1);
    replaceConfig(nextConfig);
    if (added) selectProfile(added.id);
  };
  const removeProfile = (profileId: string) => {
    if (runtimeLocked) return;
    const removed = deleteSttProfile(config, profileId);
    if (!removed) return;
    replaceConfig(removed.config);
    selectProfile(removed.selectedProfileId);
  };
  const setProfileEnabled = (profileId: string, enabled: boolean) => {
    if (runtimeLocked) return;
    replaceConfig(setSttProfileEnabled(config, profileId, enabled));
  };

  return (
    <Stack
      data-parapper-app={capabilities.mobile ? "mobile" : "desktop"}
      w="100%"
      h={capabilities.mobile ? "100dvh" : "100vh"}
      p={capabilities.mobile ? 0 : "lg"}
      gap="md"
      style={
        capabilities.mobile
          ? {
              overflow: "hidden",
            }
          : undefined
      }
    >
      {!capabilities.mobile && (
        <AppHeader
          languageOptions={languageOptions}
          currentLanguage={currentLanguage}
          onLanguageChange={changeLanguage}
          runtime={runtime}
          nativeConnectionsAvailable={capabilities.externalConnectionProbe}
        />
      )}

      <OnboardingModal
        onboarding={onboarding}
        languageOptions={languageOptions}
        currentLanguage={currentLanguage}
        configPresets={configPresets}
        downloadingModels={model.downloading}
        modelDownloadProgress={model.progress}
        onClose={() =>
          setOnboarding((current) => ({ ...current, open: false }))
        }
        onBack={() => setOnboarding((current) => ({ ...current, step: 0 }))}
        onNext={() => setOnboarding((current) => ({ ...current, step: 1 }))}
        onLanguageChange={changeLanguage}
        onApplyPresetAndDownload={applyPresetAndDownloadModels}
      />

      <Group
        align="stretch"
        wrap="nowrap"
        gap={capabilities.mobile ? 0 : "md"}
        style={{
          flex: 1,
          ...zeroMinHeight,
          overflow: "hidden",
          flexDirection: capabilities.mobile ? "column" : "row",
        }}
      >
        <SettingsPanel
          config={config}
          capabilities={capabilities}
          outputAudioDevices={outputAudioDevices}
          settingsOpen={ui.settingsOpen}
          settingsTab={ui.settingsTab}
          running={runtime.running || runtime.starting}
          translationSpeechDelaySuspected={
            runtime.translationSpeechDelaySuspected
          }
          modelStatus={model.status}
          downloadingModels={model.downloading}
          modelDownloadProgress={model.progress}
          configPresets={configPresets}
          sttProfiles={sttProfiles}
          selectedSttProfileId={selectedProfileId ?? ""}
          inputAudioDevices={inputAudioDevices}
          refreshingAudioDevices={refreshingAudioDevices}
          onSettingsOpenChange={(settingsOpen) =>
            setUi((current) => ({
              ...current,
              settingsOpen,
              settingsTab:
                capabilities.mobile && settingsOpen
                  ? null
                  : current.settingsTab,
            }))
          }
          onSettingsTabChange={(settingsTab) =>
            setUi((current) => ({ ...current, settingsTab }))
          }
          onUpdateConfig={updateConfig}
          browserModels={services.models.browser}
          lanCaptionConnected={Boolean(captionClient?.disconnect)}
          onSelectBrowserMode={selectBrowserMode}
          onDeleteStoredBrowserModels={deleteStoredBrowserModels}
          browserDownload={browserDownload}
          onSuggestHotwordReadings={services.hotwordReadings.suggest}
          onDownloadSelectedModels={() => void downloadSelectedModels()}
          onDownloadLocalTranslationModel={downloadLocalTranslationModel}
          onResetConfig={resetConfigInner}
          onSaveConfigPreset={(name) => saveConfigPreset(name, config)}
          onDeleteConfigPreset={deleteConfigPreset}
          onApplyConfigPreset={replaceConfig}
          onSelectSttProfile={selectProfile}
          onAddSttProfile={addProfile}
          onAddLanSttProfile={lanReceiver ? addLanProfile : undefined}
          lanInput={
            lanReceiver &&
            selectedProfile?.input.kind === "lan_caption" && (
              <LanCaptionReceiver
                key={selectedProfile.id}
                receiver={lanReceiver}
                profileId={selectedProfile.id}
                enabled={selectedProfile.enabled}
                waitForConfigSave={waitForConfigSave}
              />
            )
          }
          lanConnection={
            captionClient ? (
              <LanConnectionPanel client={captionClient} />
            ) : services.lanCaptionSender ? (
              <LanCaptionSender sender={services.lanCaptionSender} />
            ) : undefined
          }
          onDeleteSttProfile={removeProfile}
          onUpdateSttProfile={updateProfile}
          onSetSttProfileEnabled={setProfileEnabled}
          onSetDeveloperConnectionEnabled={(enabled) =>
            replaceConfig(configWithDeveloperConnectionEnabled(config, enabled))
          }
          onRefreshAudioDevices={() => void refreshAudioDevices()}
          onRequestLoopbackPermission={ensureLoopbackPermission}
          onFindNeoPort={services.connections.findNeoPort}
          onFindYncPluginPort={services.connections.findYncPluginPort}
          onFetchNeoVoices={services.connections.fetchNeoVoices}
          onGetTranslationServerStatus={services.translationServer.status}
          onGetLocalTranslationInstalled={
            services.models.isLocalTranslationInstalled
          }
          onStartTranslationServer={services.translationServer.start}
          onStopTranslationServer={services.translationServer.stop}
          onOpenExternalUrl={services.system.openExternalUrl}
          onLoadRustLicenses={services.system.loadRustLicenses}
        />

        {(!capabilities.mobile || !ui.settingsOpen) && (
          <RuntimePanel
            translatedTexts={translatedTexts}
            inputAudioDevices={inputAudioDevices}
            localAudioDevicesAvailable={capabilities.localAudioDevices}
            refreshingAudioDevices={refreshingAudioDevices}
            onRefreshAudioDevices={
              capabilities.localAudioDevices
                ? () => void refreshAudioDevices()
                : undefined
            }
            onOpenSettings={() =>
              setUi((current) => ({
                ...current,
                settingsOpen: true,
                settingsTab: null,
              }))
            }
            onSelectMicrophone={(value) => {
              if (runtimeLocked || !sttProfiles[0]) return;
              const device = inputAudioDevices.find(
                (candidate) =>
                  `${candidate.host}\u0000${candidate.id}` === value,
              );
              updateProfile(sttProfiles[0].id, (profile) => ({
                ...profile,
                input: {
                  ...profile.input,
                  device_host: device?.host ?? null,
                  device_id: device?.id ?? null,
                  device_name: device?.display_name ?? null,
                },
              }));
            }}
            mobile={capabilities.mobile}
            config={config}
            profiles={sttProfiles}
            recognizedTexts={recognizedTexts}
            runtime={runtime}
            translationPanel={
              config.translation_enabled ? (
                <TranslationSidePanel
                  config={config}
                  recognizedTexts={recognizedTexts}
                  translatedTexts={translatedTexts}
                  profiles={sttProfiles}
                />
              ) : null
            }
            dateTimeLocale={dateTimeLocale}
            canStartRecognition={canStartRecognition}
            canCancelRecognitionStart={capabilities.browser}
            downloadingModels={model.downloading}
            fileExportAvailable={capabilities.fileExport}
            recognitionControlAvailable={capabilities.recognitionControl}
            speechControlAvailable={capabilities.speechControl}
            canClearLogs={
              recognizedTexts.length > 0 || translatedTexts.length > 0
            }
            onClearRecognizedTexts={() => {
              setRecognizedTexts([]);
              setTranslatedTexts([]);
            }}
            onSetProfileVolume={(profileId, volumeDb) =>
              updateProfile(profileId, (profile) => ({
                ...profile,
                input: { ...profile.input, volume_db: volumeDb },
              }))
            }
            onToggleProfileMute={(profileId) => {
              const profile = sttProfiles.find(
                (candidate) => candidate.id === profileId,
              );
              if (profile) {
                updateProfile(profileId, (current) => ({
                  ...current,
                  input: { ...current.input, muted: !current.input.muted },
                }));
              }
            }}
            onOpenModelDownload={() => {
              setUi((current) => ({
                ...current,
                settingsOpen: true,
                settingsTab: "downloads",
              }));
              if (!capabilities.browser && !model.downloading) {
                void downloadSelectedModels();
              }
            }}
            onStartRecognition={
              capabilities.browser
                ? () => startRecognition(waitForConfigSave)
                : startRecognition
            }
            onStopRecognition={stopRecognition}
            onOpenMicrophonePermissionSettings={
              openMicrophonePermissionSettings
            }
            onStopSpeech={() => stopSpeech(config.ync_plugin_port)}
            onSaveRecognitionCsv={(defaultFileName, content) =>
              services.system.saveRecognitionCsv({ defaultFileName, content })
            }
            onSaveAsrInputWav={(defaultFileName, content) =>
              services.system.saveAsrInputWav({ defaultFileName, content })
            }
            onPlayAudio={(samples, sampleRate) =>
              services.system.playAudio(samples, sampleRate)
            }
          />
        )}
      </Group>
    </Stack>
  );
};
