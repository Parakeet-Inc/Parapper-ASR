import { type Dispatch, type SetStateAction, useEffect, useRef } from "react";

import {
  normalizeParapperErrorPayload,
  notifyParapperIssue,
} from "../../components/ui/error";
import type {
  FrontendCapabilities,
  FrontendServices,
} from "../frontend-services";
import type { ParapperConfig } from "../types";
import { applyRecognitionStatus, type RuntimeState } from "./reducer";

export const useRecognitionControls = ({
  capabilities,
  services,
  setConfig,
  setAppliedConfig,
  setRuntime,
}: {
  capabilities: Pick<
    FrontendCapabilities,
    "browser" | "mobile" | "recognitionControl"
  >;
  services: Pick<FrontendServices, "config" | "recognition">;
  setConfig: (config: ParapperConfig | null) => void;
  setAppliedConfig: (config: ParapperConfig | null) => void;
  setRuntime: Dispatch<SetStateAction<RuntimeState>>;
}) => {
  const refreshRecognitionStatus = async () => {
    const status = await services.recognition.status();
    setRuntime((current) => applyRecognitionStatus(current, status));
    return status;
  };

  useEffect(() => {
    if (!capabilities.mobile || capabilities.browser) return;
    const onVisible = () => {
      if (document.visibilityState === "visible") {
        void services.recognition.status().then(
          (status) =>
            setRuntime((current) => applyRecognitionStatus(current, status)),
          (error) =>
            console.warn("Could not refresh Android recognition status", error),
        );
      }
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => document.removeEventListener("visibilitychange", onVisible);
  }, [capabilities.browser, capabilities.mobile, services.recognition]);

  const recognitionStartRequest = useRef(0);
  const stopRecognition = async () => {
    if (capabilities.browser) recognitionStartRequest.current++;
    try {
      const status = await services.recognition.stop();
      setRuntime((current) => applyRecognitionStatus(current, status));
    } catch (error) {
      const payload = normalizeParapperErrorPayload(error);
      setRuntime((current) => ({ ...current, lastError: payload }));
      notifyParapperIssue(payload);
      await refreshRecognitionStatus();
    }
  };

  const startRecognition = async (beforeStart?: () => Promise<void>) => {
    if (!capabilities.recognitionControl) return;
    const request = ++recognitionStartRequest.current;
    setRuntime((current) => ({ ...current, starting: true, lastError: null }));
    try {
      const status = await services.recognition.start(beforeStart);
      if (request !== recognitionStartRequest.current) return;
      setRuntime((current) => applyRecognitionStatus(current, status));
    } catch (error) {
      if (request !== recognitionStartRequest.current) return;
      const payload = normalizeParapperErrorPayload(error);
      setRuntime((current) => ({
        ...current,
        running: false,
        starting: false,
        lastError: payload,
      }));
      if (payload.errorType === "MICROPHONE_UNAVAILABLE") {
        try {
          const updated = await services.config.load();
          setConfig(updated);
          setAppliedConfig(updated);
        } catch (error) {
          notifyParapperIssue(normalizeParapperErrorPayload(error));
        }
        return;
      }
      if (
        payload.errorType === "MICROPHONE_PERMISSION_DENIED" ||
        payload.errorType === "MICROPHONE_PERMISSION_SETTINGS"
      ) {
        return;
      }
      notifyParapperIssue(payload);
      try {
        await services.recognition.stop();
      } finally {
        await refreshRecognitionStatus();
      }
    }
  };

  const openMicrophonePermissionSettings = async () => {
    try {
      await services.recognition.openMicrophonePermissionSettings?.();
    } catch (error) {
      notifyParapperIssue(normalizeParapperErrorPayload(error));
    }
  };

  return {
    startRecognition,
    stopRecognition,
    openMicrophonePermissionSettings,
  };
};
