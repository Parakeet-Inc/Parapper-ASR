import { notifications } from "@mantine/notifications";
import type { TFunction } from "i18next";
import { type MutableRefObject, useCallback, useEffect, useState } from "react";

import { trimRecognizedTextLog } from "../../components/ui/display";
import {
  normalizeParapperErrorPayload,
  notifyParapperIssue,
} from "../../components/ui/error";
import { notificationColor } from "../../components/ui/theme";
import type {
  FrontendCapabilities,
  FrontendServices,
} from "../frontend-services";
import type {
  AudioDeviceInfo,
  ParapperConfig,
  RecognizedTextEvent,
  TranslationTextEvent,
} from "../types";
import {
  applyModelStatus,
  applyRecognitionStatus,
  initialModelState,
  initialRuntimeState,
  type ModelState,
  type RuntimeState,
} from "./reducer";
import { useConnectionStatus } from "./use-connection-status";
import { useFrontendEvents } from "./use-frontend-events";
import { useModelDownloads } from "./use-model-downloads";
import { useRecognitionControls } from "./use-recognition-controls";

export type { RuntimeState } from "./reducer";

export type UiState = {
  settingsOpen: boolean;
  settingsTab: string | null;
};

export type OnboardingState = {
  open: boolean;
  step: number;
};

const initialUiState: UiState = {
  settingsOpen: false,
  settingsTab: "connection",
};

const initialOnboardingState: OnboardingState = {
  open: false,
  step: 0,
};

type UseAppStateParams = {
  services: FrontendServices;
  capabilities: FrontendCapabilities;
  config: ParapperConfig | null;
  configRef: MutableRefObject<ParapperConfig | null>;
  setConfig: (config: ParapperConfig | null) => void;
  setAppliedConfig: (config: ParapperConfig | null) => void;
  t: TFunction;
};

export const useAppState = ({
  services,
  capabilities,
  config,
  configRef,
  setConfig,
  setAppliedConfig,
  t,
}: UseAppStateParams) => {
  const [runtime, setRuntime] = useState<RuntimeState>(initialRuntimeState);
  const [model, setModel] = useState<ModelState>(initialModelState);
  const [ui, setUi] = useState<UiState>(initialUiState);
  const [onboarding, setOnboarding] = useState<OnboardingState>(
    initialOnboardingState,
  );
  const [inputAudioDevices, setInputAudioDevices] = useState<AudioDeviceInfo[]>(
    [],
  );
  const [outputAudioDevices, setOutputAudioDevices] = useState<
    AudioDeviceInfo[]
  >([]);
  const [refreshingAudioDevices, setRefreshingAudioDevices] = useState(false);
  const [recognizedTexts, setRecognizedTexts] = useState<RecognizedTextEvent[]>(
    [],
  );
  const [translatedTexts, setTranslatedTexts] = useState<
    TranslationTextEvent[]
  >([]);
  const loadAudioDevices = useCallback(async () => {
    if (!capabilities.localAudioDevices && !capabilities.outputAudioDevices) {
      setInputAudioDevices([]);
      setOutputAudioDevices([]);
      return;
    }
    setRefreshingAudioDevices(true);
    try {
      const [loadedInputAudioDevices, loadedOutputAudioDevices] =
        await Promise.all([
          capabilities.localAudioDevices
            ? services.audioDevices.inputDevices()
            : Promise.resolve([]),
          capabilities.outputAudioDevices
            ? services.audioDevices.outputDevices()
            : Promise.resolve([]),
        ]);
      setInputAudioDevices(loadedInputAudioDevices);
      setOutputAudioDevices(loadedOutputAudioDevices);
    } finally {
      setRefreshingAudioDevices(false);
    }
  }, [capabilities, services.audioDevices]);

  const refreshAudioDevices = useCallback(async () => {
    try {
      await loadAudioDevices();
    } catch (error) {
      notifications.show({
        title: t("notifications.audioDeviceRefreshFailed.title"),
        message: String(error),
        color: notificationColor.error,
      });
    }
  }, [loadAudioDevices, t]);

  useEffect(() => {
    void (async () => {
      try {
        const loadedConfig = await services.config.load();
        setConfig(loadedConfig);
        setAppliedConfig(loadedConfig);

        await loadAudioDevices().catch((error) => {
          notifications.show({
            title: t("notifications.audioDeviceRefreshFailed.title"),
            message: String(error),
            color: notificationColor.error,
          });
        });

        const loadedStatus = await services.recognition.status();
        setRuntime((current) => applyRecognitionStatus(current, loadedStatus));

        if (capabilities.modelManagement) {
          const loadedModelStatus = await services.models.status();
          setModel((current) => applyModelStatus(current, loadedModelStatus));
        }

        const hasAnyModelInstalled = capabilities.modelManagement
          ? await services.models.hasAnyInstalled()
          : true;
        setOnboarding((current) => ({
          ...current,
          open: !capabilities.browser && !hasAnyModelInstalled,
        }));
      } catch (error) {
        const payload = normalizeParapperErrorPayload(error);
        setRuntime((current) => ({ ...current, lastError: payload }));
        notifyParapperIssue(payload);
      }
    })();
  }, [
    capabilities.browser,
    capabilities.modelManagement,
    loadAudioDevices,
    services.config,
    services.models,
    services.recognition,
    setAppliedConfig,
    setConfig,
    t,
  ]);

  useEffect(() => {
    configRef.current = config;
  }, [config, configRef]);

  useEffect(() => {
    if (!config || !capabilities.modelManagement) return;
    void services.models
      .status()
      .then((status) =>
        setModel((current) => applyModelStatus(current, status)),
      );
  }, [capabilities.modelManagement, config, services.models]);

  useEffect(() => {
    if (!config) return;
    setRecognizedTexts((texts) =>
      trimRecognizedTextLog(
        texts,
        config.recognition_log_limit,
        config.debug_audio_log_limit,
      ),
    );
  }, [config]);

  const applyConnectionState = useConnectionStatus({
    services,
    capabilities,
    config,
    setRuntime,
    t,
  });
  useFrontendEvents({
    events: services.events,
    configRef,
    setRuntime,
    setModel,
    setRecognizedTexts,
    setTranslatedTexts,
    applyConnectionState,
    t,
  });

  const {
    browserDownload,
    downloadSelectedModels,
    downloadLocalTranslationModel,
    deleteStoredBrowserModels,
    selectBrowserMode,
  } = useModelDownloads({
    config,
    capabilities,
    services,
    setConfig,
    setAppliedConfig,
    setModel,
    setRuntime,
    t,
  });

  const {
    startRecognition,
    stopRecognition,
    openMicrophonePermissionSettings,
  } = useRecognitionControls({
    capabilities,
    services,
    setConfig,
    setAppliedConfig,
    setRuntime,
  });

  const stopSpeech = async (port: number) => {
    if (!capabilities.speechControl) return;
    try {
      await services.speech.stop(port);
    } catch (error) {
      notifications.show({
        title: t("notifications.speechStopFailed.title"),
        message: String(error),
        color: notificationColor.error,
      });
    }
  };

  const ensureLoopbackPermission = async () => {
    if (!capabilities.systemAudioPermission) return;
    try {
      const granted = await services.audioDevices.requestLoopbackPermission();
      if (!granted) {
        notifications.show({
          title: t("notifications.loopbackPermissionRequired.title"),
          message: t("notifications.loopbackPermissionRequired.message"),
          color: notificationColor.warn,
        });
        await services.audioDevices.openLoopbackPermissionSettings();
      }
    } catch (error) {
      notifications.show({
        title: t("notifications.loopbackPermissionRequired.title"),
        message: String(error),
        color: notificationColor.error,
      });
    }
  };

  return {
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
  };
};
