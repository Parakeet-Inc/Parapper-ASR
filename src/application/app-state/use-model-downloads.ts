import { notifications } from "@mantine/notifications";
import type { TFunction } from "i18next";
import { type Dispatch, type SetStateAction, useRef, useState } from "react";

import {
  normalizeParapperErrorPayload,
  notifyParapperIssue,
} from "../../components/ui/error";
import type {
  BrowserModeId,
  BrowserModelDownloadProgress,
  FrontendCapabilities,
  FrontendServices,
} from "../frontend-services";
import type { LocalTranslationModel, ParapperConfig } from "../types";
import {
  applyModelStatus,
  setModelDownloading,
  type ModelState,
  type RuntimeState,
} from "./reducer";

export type BrowserDownloadState =
  | {
      mode: BrowserModeId;
      progress: BrowserModelDownloadProgress | null;
      cancel: () => void;
    }
  | { mode: BrowserModeId; error: string };

export const useModelDownloads = ({
  config,
  capabilities,
  services,
  setConfig,
  setAppliedConfig,
  setModel,
  setRuntime,
  t,
}: {
  config: ParapperConfig | null;
  capabilities: Pick<FrontendCapabilities, "modelManagement">;
  services: Pick<FrontendServices, "config" | "models">;
  setConfig: (config: ParapperConfig | null) => void;
  setAppliedConfig: (config: ParapperConfig | null) => void;
  setModel: Dispatch<SetStateAction<ModelState>>;
  setRuntime: Dispatch<SetStateAction<RuntimeState>>;
  t: TFunction;
}) => {
  const [browserDownload, setBrowserDownload] =
    useState<BrowserDownloadState | null>(null);
  const browserRequest = useRef<AbortController | "deleting" | null>(null);

  const downloadSelectedModels = async (downloadConfig = config) => {
    if (!downloadConfig || !capabilities.modelManagement) return null;

    setModel((current) => setModelDownloading(current, true));
    try {
      const downloaded = await services.models.download(downloadConfig);
      setModel((current) => applyModelStatus(current, downloaded));
      setRuntime((current) => ({ ...current, asrWarning: null }));
      notifications.show({
        title: t("notifications.modelsPrepared.title"),
        message: downloaded.root_dir,
      });
      return downloaded;
    } finally {
      setModel((current) => setModelDownloading(current, false));
    }
  };

  const downloadLocalTranslationModel = async (
    localTranslationModel: LocalTranslationModel,
  ) => {
    if (!capabilities.modelManagement) return false;
    setModel((current) => setModelDownloading(current, true));
    try {
      const installed = await services.models.downloadLocalTranslation(
        localTranslationModel,
      );
      const status = await services.models.status();
      setModel((current) => applyModelStatus(current, status));
      return installed;
    } catch (error) {
      notifyParapperIssue(normalizeParapperErrorPayload(error));
      return false;
    } finally {
      setModel((current) => setModelDownloading(current, false));
    }
  };

  const refreshBrowserConfig = async () => {
    const applied = await services.config.load();
    setConfig(applied);
    setAppliedConfig(applied);
  };

  const selectBrowserMode = async (mode: BrowserModeId) => {
    if (!services.models.browser || browserRequest.current) return;
    const request = new AbortController();
    browserRequest.current = request;
    const cancel = () => request.abort();
    setBrowserDownload({ mode, progress: null, cancel });
    setModel((current) => setModelDownloading(current, true));
    try {
      const status = await services.models.browser.select(
        mode,
        request.signal,
        (progress) => {
          if (!request.signal.aborted)
            setBrowserDownload({ mode, progress, cancel });
        },
      );
      await refreshBrowserConfig();
      setModel((current) => applyModelStatus(current, status));
      setBrowserDownload(null);
    } catch (reason) {
      setBrowserDownload(
        request.signal.aborted
          ? null
          : {
              mode,
              error: reason instanceof Error ? reason.message : String(reason),
            },
      );
      try {
        const status = await services.models.status();
        setModel((current) => applyModelStatus(current, status));
      } catch (error) {
        console.warn("Could not refresh browser model status", error);
      }
    } finally {
      browserRequest.current = null;
      setModel((current) => setModelDownloading(current, false));
    }
  };

  const deleteStoredBrowserModels = async () => {
    const browser = services.models.browser;
    if (!browser || browserRequest.current) return;
    browserRequest.current = "deleting";
    setModel((current) => setModelDownloading(current, true));
    try {
      const status = await browser.deleteStoredModels();
      setModel((current) => applyModelStatus(current, status));
      setBrowserDownload(null);
    } finally {
      browserRequest.current = null;
      setModel((current) => setModelDownloading(current, false));
    }
  };

  return {
    browserDownload,
    deleteStoredBrowserModels,
    downloadSelectedModels,
    downloadLocalTranslationModel,
    selectBrowserMode,
  };
};
