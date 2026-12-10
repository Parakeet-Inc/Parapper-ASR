import { Badge, Box, Group, Paper, Stack, Text } from "@mantine/core";
import type { ReactNode } from "react";

import { formatLogTime } from "../../../application/app-state/recognition-log-csv";
import { recognitionSourceRowId } from "../../../application/app-state/recognition-source";
import type {
  RecognizedTextEvent,
  SttProfileDisplayColor,
} from "../../../application/types";
import { zeroMinWidth } from "../../ui/layout-styles";
import { STT_PROFILE_DISPLAY_COLOR_CSS } from "../stt-profile-colors";

const LANGUAGE_BADGE_SLOT_WIDTH = 44;

const entryKey = (entry: RecognizedTextEvent) =>
  entry.update_mode === "replace"
    ? recognitionSourceRowId(entry.source)
    : `${entry.id}:${entry.source.output_sequence}`;

type RecognitionTextListProps = {
  entries: RecognizedTextEvent[];
  reserveLanguageBadge?: boolean;
  dateTimeLocale: string;
  emptyLabel: string;
  partialLabel: string;
  sourceColor?: (entry: RecognizedTextEvent) => SttProfileDisplayColor;
  renderActions?: (entry: RecognizedTextEvent) => ReactNode;
};

export const RecognitionTextList: React.FC<RecognitionTextListProps> = ({
  entries,
  reserveLanguageBadge = false,
  dateTimeLocale,
  emptyLabel,
  partialLabel,
  sourceColor,
  renderActions,
}) => (
  <Stack gap="xs">
    {entries.length === 0 ? (
      <Text c="dimmed" size="sm">
        {emptyLabel}
      </Text>
    ) : (
      entries.map((entry) => {
        const identity = entry.source.identity;
        const isLanCaption = identity.capture_endpoint_id === "lan-caption";
        const profileColor = sourceColor?.(entry);
        const edgeColor = isLanCaption
          ? profileColor
          : (identity.display_color ?? profileColor);

        return (
          <Paper
            key={entryKey(entry)}
            data-log-row-id={recognitionSourceRowId(entry.source)}
            data-recognition-final={entry.is_final}
            p="xs"
            withBorder
            radius="sm"
            pos="relative"
            style={{ overflow: "hidden" }}
          >
            {edgeColor ? (
              <Box
                aria-hidden
                data-recognition-source-color
                pos="absolute"
                top={0}
                bottom={0}
                left={0}
                w={3}
                style={{
                  backgroundColor: STT_PROFILE_DISPLAY_COLOR_CSS[edgeColor],
                }}
              />
            ) : null}
            <Group wrap="nowrap" gap="sm">
              {isLanCaption && (
                <Badge
                  size="xs"
                  variant="light"
                  color={
                    identity.display_color === "white"
                      ? "gray"
                      : identity.display_color
                  }
                  style={{ maxWidth: "32%" }}
                  title={identity.speaker_label}
                >
                  {identity.speaker_label}
                </Badge>
              )}
              <Text
                data-recognition-text
                style={{
                  flex: 1,
                  ...zeroMinWidth,
                  whiteSpace: "pre-wrap",
                  overflowWrap: "anywhere",
                }}
              >
                {entry.text}
              </Text>
              {reserveLanguageBadge || entry.detected_language ? (
                <Box
                  w={LANGUAGE_BADGE_SLOT_WIDTH}
                  miw={LANGUAGE_BADGE_SLOT_WIDTH}
                  style={{ display: "flex", justifyContent: "center" }}
                >
                  {entry.detected_language ? (
                    <Badge color="blue" variant="light" size="sm">
                      {entry.detected_language.toUpperCase()}
                    </Badge>
                  ) : null}
                </Box>
              ) : null}
              <Box
                w={72}
                miw={72}
                style={{ display: "flex", justifyContent: "flex-end" }}
              >
                {!entry.is_final ? (
                  <Badge color="cyan" variant="light" size="sm">
                    {partialLabel}
                  </Badge>
                ) : (
                  <Text size="xs" c="dimmed" ta="right">
                    {formatLogTime(entry.recognized_at_millis, dateTimeLocale)}
                  </Text>
                )}
              </Box>
              <Text size="xs" c="dimmed" w={72} ta="right">
                {!isLanCaption && `${entry.elapsed_millis} ms`}
              </Text>
              {renderActions?.(entry)}
            </Group>
          </Paper>
        );
      })
    )}
  </Stack>
);
