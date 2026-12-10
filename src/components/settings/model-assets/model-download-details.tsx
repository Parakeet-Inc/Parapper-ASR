import { Text } from "@mantine/core";
import { useTranslation } from "react-i18next";

import type { ModelDownloadProgress } from "../../../application/types";

export const ModelDownloadDetails: React.FC<{
  progress: ModelDownloadProgress;
}> = ({ progress }) => {
  const { t } = useTranslation();
  const phase = progress.finished ? "completed" : "downloading";
  const megabytes = (bytes: number) => `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  return (
    <Text size="xs" c="dimmed" aria-live="polite">
      {t(`downloadProgress.${phase}`)} · {megabytes(progress.downloaded_bytes)}
      {progress.total_bytes ? ` / ${megabytes(progress.total_bytes)}` : ""}
    </Text>
  );
};
