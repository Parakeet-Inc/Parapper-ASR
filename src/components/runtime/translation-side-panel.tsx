import { Badge, Box, Group, Paper, Stack, Text, Title } from "@mantine/core";
import { type ReactNode, useEffect, useMemo, useRef } from "react";
import { useTranslation } from "react-i18next";

import { STT_PROFILE_DISPLAY_COLOR_CSS } from "./stt-profile-colors";
import { resolveRecognitionLogSourceMetaColor } from "../../application/app-state/recognition-log-source";
import {
  buildTranslationLogRows,
  type TranslationLogEntry,
} from "../../application/app-state/translation-log-rows";
import type {
  ParapperConfig,
  RecognitionSourceMeta,
  RecognizedTextEvent,
  SttProfileConfig,
  TranslationTextEvent,
} from "../../application/types";
import {
  fullSizeZeroMin,
  zeroMinHeight,
  zeroMinWidth,
} from "../ui/layout-styles";
import { notificationColor } from "../ui/theme";

type TranslationSidePanelProps = {
  config: ParapperConfig;
  recognizedTexts: RecognizedTextEvent[];
  translatedTexts: TranslationTextEvent[];
  profiles: SttProfileConfig[];
};

export const TranslationSidePanel: React.FC<TranslationSidePanelProps> = ({
  config,
  recognizedTexts,
  translatedTexts,
  profiles,
}) => {
  return (
    <Stack gap="md" style={fullSizeZeroMin}>
      <TranslationLogPanel
        config={config}
        recognizedTexts={recognizedTexts}
        translatedTexts={translatedTexts}
        profiles={profiles}
      />
    </Stack>
  );
};

export const TranslationLogSourceCard: React.FC<{
  rowId: string;
  source: RecognitionSourceMeta;
  profiles: SttProfileConfig[];
  children?: ReactNode;
}> = ({ rowId, source, profiles, children }) => (
  <Paper
    data-log-row-id={rowId}
    p="xs"
    withBorder
    radius="sm"
    pos="relative"
    style={{ overflow: "hidden" }}
  >
    <Box
      aria-hidden
      data-translation-source-color
      pos="absolute"
      top={0}
      bottom={0}
      left={0}
      w={3}
      style={{
        backgroundColor:
          STT_PROFILE_DISPLAY_COLOR_CSS[
            resolveRecognitionLogSourceMetaColor(profiles, source)
          ],
      }}
    />
    {children}
  </Paper>
);

const TranslationLogPanel: React.FC<{
  config: ParapperConfig;
  recognizedTexts: RecognizedTextEvent[];
  translatedTexts: TranslationTextEvent[];
  profiles: SttProfileConfig[];
}> = ({ config, recognizedTexts, translatedTexts, profiles }) => {
  const { t } = useTranslation();
  const logRef = useRef<HTMLDivElement | null>(null);
  const rows = useMemo(
    () => buildTranslationLogRows(config, recognizedTexts, translatedTexts),
    [config, recognizedTexts, translatedTexts],
  );

  useEffect(() => {
    const logElement = logRef.current;
    if (!logElement) return;
    logElement.scrollTop = logElement.scrollHeight;
  }, [rows]);

  return (
    <Paper
      withBorder
      radius="sm"
      p="md"
      style={{ height: "100%", ...zeroMinHeight, overflow: "hidden" }}
    >
      <Stack h="100%" gap="sm" style={zeroMinHeight}>
        <Group justify="space-between" align="center">
          <Title order={4}>{t("translationLog.title")}</Title>
        </Group>
        <Box
          ref={logRef}
          data-log-scroll
          style={{
            flex: 1,
            ...zeroMinHeight,
            overflowY: "auto",
            paddingRight: 4,
          }}
        >
          <Stack gap="xs">
            {rows.length === 0 ? (
              <Text c="dimmed" size="sm">
                {t("translationLog.empty")}
              </Text>
            ) : (
              rows.map((row) => (
                <TranslationLogSourceCard
                  key={row.rowId}
                  rowId={row.rowId}
                  source={row.source}
                  profiles={profiles}
                >
                  <Stack gap={4}>
                    {row.entries.map((entry) => (
                      <TranslationLogEntryRow
                        key={translationEntryKey(entry)}
                        entry={entry}
                      />
                    ))}
                  </Stack>
                </TranslationLogSourceCard>
              ))
            )}
          </Stack>
        </Box>
      </Stack>
    </Paper>
  );
};

const TranslationLogEntryRow: React.FC<{ entry: TranslationLogEntry }> = ({
  entry,
}) => {
  const { t } = useTranslation();
  if (entry.kind === "placeholder") {
    return <Box style={{ minHeight: "1.5em" }} />;
  }

  const isPending = entry.kind === "pending";
  const targetLang = isPending ? entry.target_lang : entry.event.target_lang;
  const text = isPending
    ? ""
    : entry.event.translated_text || entry.event.error || "";
  const status = isPending ? "pending" : entry.event.status;

  return (
    <Group
      align="center"
      wrap="nowrap"
      gap="sm"
      style={{ opacity: isPending ? 0.55 : 1 }}
    >
      <Text
        style={{
          flex: 1,
          ...zeroMinWidth,
          minHeight: "1.5em",
          whiteSpace: "pre-wrap",
          overflowWrap: "anywhere",
        }}
      >
        {text}
      </Text>
      <Badge
        color={
          status === "failure" ? notificationColor.warn : notificationColor.info
        }
        variant="light"
        size="sm"
      >
        {targetLang}
      </Badge>
      {status === "failure" ? (
        <Badge color={notificationColor.warn} variant="light">
          {t("translationLog.errorBadge")}
        </Badge>
      ) : null}
      <Text size="xs" c="dimmed" w={72} ta="right">
        {isPending ? "" : `${entry.event.elapsed_millis} ms`}
      </Text>
    </Group>
  );
};

const translationEntryKey = (entry: TranslationLogEntry) =>
  entry.kind === "ready" ? entry.event.id : entry.id;
