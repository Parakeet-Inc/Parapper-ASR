import { Group, Select, Stack } from "@mantine/core";
import { useTranslation } from "react-i18next";

import { MappingInputSelect } from "./mapping-input-select";
import { MappingList } from "./mapping-list";
import {
  localTranslationModelOptions,
  DEFAULT_LOCAL_TRANSLATION_MODEL,
  makeId,
  translationLanguageOptions,
} from "../../../application/config-state/mapping-options";
import type {
  LocalTranslationModel,
  ParapperConfig,
  TranslationBackend,
  TranslationLanguage,
  TranslationMapping,
} from "../../../application/types";

export const TranslationMappingRows: React.FC<{
  mappings: TranslationMapping[];
  config: ParapperConfig;
  yncPluginAvailable: boolean;
  android: boolean;
  disabled: boolean;
  onChange: (mappings: TranslationMapping[]) => void;
}> = ({
  mappings,
  config,
  yncPluginAvailable,
  android,
  disabled,
  onChange,
}) => {
  const { t } = useTranslation();
  const backendOptions = [
    {
      value: "ync",
      label: t("translationSettings.backend.ync"),
      disabled: !yncPluginAvailable,
    },
    {
      value: "local",
      label: t("translationSettings.backend.local"),
    },
  ];
  const defaultBackend: TranslationBackend = yncPluginAvailable
    ? "ync"
    : "local";

  return (
    <MappingList
      rows={mappings}
      addLabel={t("translationSettings.mapping.addRow")}
      moveUpLabel={t("translationSettings.mapping.moveUp")}
      moveDownLabel={t("translationSettings.mapping.moveDown")}
      deleteLabel={t("translationSettings.mapping.deleteRow")}
      mutationDisabled={disabled}
      createRow={(): TranslationMapping => ({
        id: makeId("translation"),
        input_source: { kind: android ? "all" : "unassigned" },
        backend: defaultBackend,
        local_model: DEFAULT_LOCAL_TRANSLATION_MODEL,
        source_lang: "ja" as TranslationLanguage,
        target_lang: "en" as TranslationLanguage,
      })}
      onChange={onChange}
      renderHeader={(mapping, updateMapping) =>
        !android && (
          <MappingInputSelect
            config={config}
            inputSource={mapping.input_source}
            disabled={disabled}
            onChange={(input_source) => updateMapping({ input_source })}
          />
        )
      }
      renderBody={(mapping, updateMapping) => (
        <Stack gap="xs">
          {!android ? (
            <Select
              label={t("translationSettings.backend.label")}
              data={backendOptions}
              value={mapping.backend}
              allowDeselect={false}
              disabled={disabled}
              onChange={(value) =>
                updateMapping({
                  backend: (value ?? defaultBackend) as TranslationBackend,
                })
              }
            />
          ) : null}
          {mapping.backend === "local" ? (
            <Select
              label={t("translationSettings.localModel.label")}
              data={localTranslationModelOptions}
              value={mapping.local_model}
              allowDeselect={false}
              disabled={disabled}
              onChange={(value) =>
                updateMapping({
                  local_model: (value ??
                    DEFAULT_LOCAL_TRANSLATION_MODEL) as LocalTranslationModel,
                })
              }
            />
          ) : null}
          <Group grow>
            <Select
              label={t("translationSettings.mapping.sourceLang")}
              data={translationLanguageOptions}
              value={mapping.source_lang}
              allowDeselect={false}
              disabled={disabled}
              onChange={(value) => {
                const sourceLang = (value ?? "ja") as TranslationLanguage;
                updateMapping({
                  source_lang: sourceLang,
                  target_lang:
                    mapping.target_lang === sourceLang
                      ? oppositeTranslationLanguage(sourceLang)
                      : mapping.target_lang,
                });
              }}
            />
            <Select
              label={t("translationSettings.mapping.targetLang")}
              data={translationLanguageOptions}
              value={mapping.target_lang}
              allowDeselect={false}
              disabled={disabled}
              onChange={(value) => {
                const targetLang = (value ?? "en") as TranslationLanguage;
                updateMapping({
                  target_lang: targetLang,
                  source_lang:
                    mapping.source_lang === targetLang
                      ? oppositeTranslationLanguage(targetLang)
                      : mapping.source_lang,
                });
              }}
            />
          </Group>
        </Stack>
      )}
    />
  );
};

const oppositeTranslationLanguage = (
  language: TranslationLanguage,
): TranslationLanguage => (language === "ja" ? "en" : "ja");
