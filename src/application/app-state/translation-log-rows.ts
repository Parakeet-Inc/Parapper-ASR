import { mappingSourceId } from "../config-state/mapping-options";
import type {
  AsrLanguage,
  ParapperConfig,
  RecognitionSourceMeta,
  RecognizedTextEvent,
  TranslationLanguage,
  TranslationMapping,
  TranslationTextEvent,
} from "../types";
import { recognitionSourceRowId } from "./recognition-source";

type PendingTranslationEntry = {
  kind: "pending";
  id: string;
  source_recognition_id: string;
  source: RecognitionSourceMeta;
  target_lang: string;
};

type ReadyTranslationEntry = {
  kind: "ready";
  event: TranslationTextEvent;
};

type PlaceholderTranslationEntry = {
  kind: "placeholder";
  id: string;
};

export type TranslationLogEntry =
  | PendingTranslationEntry
  | ReadyTranslationEntry
  | PlaceholderTranslationEntry;

type TranslationLogRow = {
  rowId: string;
  source: RecognitionSourceMeta;
  entries: TranslationLogEntry[];
};

export const buildTranslationLogRows = (
  config: ParapperConfig,
  recognizedTexts: RecognizedTextEvent[],
  translatedTexts: TranslationTextEvent[],
): TranslationLogRow[] => {
  const translatedBySourceTarget = new Map<string, TranslationTextEvent>();
  for (const translated of translatedTexts) {
    translatedBySourceTarget.set(translationMapKey(translated), translated);
  }

  const usedTranslationIds = new Set<string>();
  const rows: TranslationLogRow[] = recognizedTexts.flatMap((recognized) => {
    const targets = translationTargetsForRecognizedText(
      config.translation_mappings,
      mappingSourceId(config, recognized.source.identity.source_id),
      recognized.source_language,
      recognized.detected_language,
    );
    if (targets.length === 0) {
      if (shouldReservePlaceholderTranslationRow(config, recognized)) {
        return [
          {
            rowId: recognitionSourceRowId(recognized.source),
            source: recognized.source,
            entries: [
              {
                kind: "placeholder",
                id: `${recognitionSourceRowId(recognized.source)}|placeholder`,
              },
            ],
          },
        ];
      }
      return [];
    }

    const rowId = recognitionSourceRowId(recognized.source);
    const showPending = shouldShowPendingTranslationForRecognizedText(
      config,
      recognized,
    );
    const entries = targets.flatMap((target_lang): TranslationLogEntry[] => {
      const translated = translatedBySourceTarget.get(
        translationSourceTargetKey(recognized.source, target_lang),
      );
      if (translated) {
        usedTranslationIds.add(translated.id);
        return [{ kind: "ready", event: translated }];
      }
      if (!showPending) {
        return [];
      }
      return [
        {
          kind: "pending",
          id: `${rowId}|${target_lang}`,
          source_recognition_id: recognized.id,
          source: recognized.source,
          target_lang,
        },
      ];
    });
    if (entries.length === 0) {
      if (shouldReservePlaceholderTranslationRow(config, recognized)) {
        return [
          {
            rowId,
            source: recognized.source,
            entries: [{ kind: "placeholder", id: `${rowId}|placeholder` }],
          },
        ];
      }
      return [];
    }
    return [{ rowId, source: recognized.source, entries }];
  });
  const rowsById = new Map(rows.map((row) => [row.rowId, row]));

  const orphanRows = translatedTexts
    .filter((translated) => !usedTranslationIds.has(translated.id))
    .reduce<
      Map<
        string,
        { source: RecognitionSourceMeta; entries: TranslationLogEntry[] }
      >
    >((grouped, translated) => {
      const rowId = recognitionSourceRowId(translated.source);
      const row = grouped.get(rowId) ?? {
        source: translated.source,
        entries: [],
      };
      row.entries.push({ kind: "ready", event: translated });
      grouped.set(rowId, row);
      return grouped;
    }, new Map());

  for (const [rowId, row] of orphanRows) {
    const existing = rowsById.get(rowId);
    if (existing) {
      existing.entries.push(...row.entries);
    } else {
      rows.push({ rowId, ...row });
    }
  }

  return rows;
};

const shouldShowPendingTranslationForRecognizedText = (
  config: ParapperConfig,
  recognized: RecognizedTextEvent,
) =>
  config.translation_enabled &&
  (config.translation_send_timing === "interim" || recognized.is_final);

const shouldReservePlaceholderTranslationRow = (
  config: ParapperConfig,
  recognized: RecognizedTextEvent,
) =>
  config.translation_enabled &&
  config.translation_send_timing === "final" &&
  !recognized.is_final;

const translationTargetsForRecognizedText = (
  mappings: TranslationMapping[],
  sourceId: string,
  sourceLanguage: AsrLanguage,
  detectedLanguage: string | null,
) => {
  const sourceLang =
    translationLanguageFromCode(detectedLanguage) ??
    translationLanguageFromAsrLanguage(sourceLanguage);
  if (sourceLang === null) {
    return [];
  }

  const seen = new Set<string>();
  return mappings
    .filter(
      ({ input_source }) =>
        input_source.kind === "all" ||
        (input_source.kind === "profile" && input_source.id === sourceId),
    )
    .filter((mapping) => mapping.source_lang === sourceLang)
    .filter((mapping) => mapping.target_lang !== sourceLang)
    .map((mapping) => mapping.target_lang)
    .filter((target) => {
      if (seen.has(target)) {
        return false;
      }
      seen.add(target);
      return true;
    });
};

const translationLanguageFromCode = (
  value: string | null,
): TranslationLanguage | null => {
  const normalized = value?.trim().toLowerCase();
  if (normalized?.startsWith("ja")) {
    return "ja";
  }
  if (normalized?.startsWith("en")) {
    return "en";
  }
  return null;
};

const translationLanguageFromAsrLanguage = (
  sourceLanguage: AsrLanguage,
): TranslationLanguage | null => {
  if (sourceLanguage === "japanese") {
    return "ja";
  }
  if (sourceLanguage === "english") {
    return "en";
  }
  return null;
};

const translationMapKey = (event: TranslationTextEvent) =>
  translationSourceTargetKey(event.source, event.target_lang);

const translationSourceTargetKey = (
  source: RecognitionSourceMeta,
  targetLang: string,
) => `${recognitionSourceRowId(source)}|${targetLang}`;
