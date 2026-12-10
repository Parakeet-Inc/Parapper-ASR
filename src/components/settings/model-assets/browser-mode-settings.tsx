import {
  Alert,
  Button,
  Group,
  Modal,
  Paper,
  Progress,
  Stack,
  Text,
} from "@mantine/core";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import type { BrowserDownloadState } from "../../../application/app-state/use-model-downloads";
import type {
  BrowserModeId,
  BrowserModeOption,
  BrowserModelService,
} from "../../../application/frontend-services";
import type { ModelStatus } from "../../../application/types";

const labels = {
  "ja-simple": {
    title: "mobile.browserModes.japaneseSimple",
    models: "mobile.browserModes.simpleModels",
  },
  "ja-streaming": {
    title: "mobile.browserModes.japaneseStreaming",
    models: "mobile.browserModes.streamingModels",
  },
} as const;

export function BrowserModeSettings({
  service,
  lanCaptionConnected,
  locked,
  modelStatus,
  download,
  onSelect,
  onDelete,
}: {
  service: BrowserModelService;
  lanCaptionConnected?: boolean;
  locked: boolean;
  modelStatus: ModelStatus | null;
  download?: BrowserDownloadState | null;
  onSelect: (mode: BrowserModeId) => Promise<void>;
  onDelete: () => Promise<void>;
}) {
  const { i18n, t } = useTranslation();
  const [options, setOptions] = useState<BrowserModeOption[]>([]);
  const activeDownload = download && "cancel" in download ? download : null;
  const [error, setError] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  useEffect(() => {
    let active = true;
    void service.list().then(
      (result) => {
        if (active) setOptions(result);
      },
      (reason) => {
        if (active) setError(String(reason));
      },
    );
    return () => {
      active = false;
    };
  }, [service, modelStatus]);

  async function select(option: BrowserModeOption) {
    if (locked || activeDownload) return;
    setError("");
    await onSelect(option.id);
  }

  async function deleteModels() {
    if (locked || activeDownload) return;
    setConfirmDelete(false);
    setError("");
    try {
      await onDelete();
    } catch (reason) {
      setError(
        t("mobile.browserModes.deleteFailed", {
          reason: reason instanceof Error ? reason.message : String(reason),
        }),
      );
    }
  }

  const format = new Intl.NumberFormat(i18n.resolvedLanguage, {
    maximumFractionDigits: 2,
  });
  const formatBytes = (size: number) =>
    size >= 1e9
      ? format.format(size / 1e9) + " GB"
      : format.format(size / 1e6) + " MB";
  return (
    <Stack gap="xs">
      <Text size="sm">
        {t(
          lanCaptionConnected
            ? "mobile.browserModes.localInferenceWithLan"
            : "mobile.browserModes.localInference",
        )}
      </Text>
      {options.map((option) => {
        const { title, models } = labels[option.id];
        const size = option.downloadBytes || option.totalBytes;
        const formatted = formatBytes(size);
        const currentDownload =
          activeDownload?.mode === option.id ? activeDownload : null;
        const progress = currentDownload?.progress;
        const percent = progress
          ? Math.min(
              progress.phase === "preparing" ? 100 : 99,
              Math.floor((progress.receivedBytes / progress.totalBytes) * 100),
            )
          : 0;
        const ready = option.downloadBytes === 0;
        const disabled =
          locked || !!activeDownload || (option.selected && ready);
        return (
          <Paper key={option.id} withBorder p="sm">
            <Group justify="space-between" align="flex-start" wrap="nowrap">
              <Stack gap={2} style={{ flex: 1, minWidth: 0 }}>
                <Text fw={600}>{t(title)}</Text>
                <Text size="sm">{t(models)}</Text>
                <Text size="xs" c="dimmed">
                  {t(
                    ready
                      ? "mobile.browserModes.downloaded"
                      : "mobile.browserModes.size",
                    { size: formatted },
                  )}
                </Text>
              </Stack>
              <Button
                size="compact-sm"
                style={{ flexShrink: 0 }}
                variant={option.selected && ready ? "filled" : "light"}
                disabled={disabled}
                onClick={() => void select(option)}
                aria-label={t(title) + (ready ? "" : " " + formatted)}
              >
                {t(
                  option.selected && ready
                    ? "mobile.browserModes.selected"
                    : ready
                      ? "mobile.browserModes.select"
                      : "mobile.browserModes.download",
                )}
              </Button>
            </Group>
            {currentDownload && (
              <Stack gap={4} mt="xs">
                <Group justify="space-between" gap="xs">
                  <Text role="status" size="sm">
                    {t(
                      progress?.phase === "downloading"
                        ? "mobile.browserModes.downloading"
                        : "mobile.browserModes.preparing",
                    )}
                  </Text>
                  <Button
                    size="compact-sm"
                    variant="subtle"
                    onClick={currentDownload.cancel}
                  >
                    {t("mobile.browserModes.cancel")}
                  </Button>
                </Group>
                {progress && (
                  <>
                    <Progress value={percent} aria-label={t(title)} />
                    <Text size="xs" c="dimmed">
                      {t("mobile.browserModes.progress", {
                        percent: format.format(percent),
                        received: formatBytes(progress.receivedBytes),
                        total: formatBytes(progress.totalBytes),
                      })}
                    </Text>
                  </>
                )}
              </Stack>
            )}
            {download?.mode === option.id && "error" in download && (
              <Alert color="red" role="alert" mt="xs">
                {download.error}
              </Alert>
            )}
          </Paper>
        );
      })}
      <Text size="sm" c="dimmed">
        {t("mobile.browserModes.performance")}
      </Text>
      <Button
        color="red"
        variant="light"
        size="compact-sm"
        disabled={locked || !!activeDownload}
        onClick={() => setConfirmDelete(true)}
        w="fit-content"
      >
        {t("mobile.browserModes.deleteStored")}
      </Button>
      <Modal
        opened={confirmDelete}
        onClose={() => setConfirmDelete(false)}
        title={t("mobile.browserModes.deleteTitle")}
        centered
      >
        <Stack gap="sm">
          <Text size="sm">{t("mobile.browserModes.deleteDescription")}</Text>
          <Group justify="flex-end">
            <Button variant="default" onClick={() => setConfirmDelete(false)}>
              {t("mobile.browserModes.cancel")}
            </Button>
            <Button
              color="red"
              disabled={locked || !!activeDownload}
              onClick={() => void deleteModels()}
            >
              {t("mobile.browserModes.deleteConfirm")}
            </Button>
          </Group>
        </Stack>
      </Modal>
      {error && (
        <Alert color="red" role="alert">
          {error}
        </Alert>
      )}
    </Stack>
  );
}
