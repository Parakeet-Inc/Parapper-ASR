import {
  ActionIcon,
  Box,
  Button,
  Group,
  Select,
  SegmentedControl,
  Slider,
  Stack,
  Text,
  Tooltip,
} from "@mantine/core";
import { useMemo } from "react";
import { useTranslation } from "react-i18next";

import { MappingInputSelect } from "./mapping-input-select";
import { MappingList } from "./mapping-list";
import { buildOutputAudioDeviceOptions } from "../../../application/config-state/audio-devices";
import {
  makeId,
  recognitionLanguageOptions,
  translationLanguageOptions,
} from "../../../application/config-state/mapping-options";
import type {
  AudioDeviceInfo,
  ParapperConfig,
  LocalTtsVoice,
  SpeechBackend,
  SpeechMapping,
  SpeechSourceKind,
} from "../../../application/types";
import { modelContracts } from "../../../lib/model-contracts.generated";

import IconVolumeOff from "~icons/material-symbols/volume-off";
import IconVolumeUp from "~icons/material-symbols/volume-up";

const buildVoiceOptions = (
  voiceList: string[],
  selectedVoice?: string | null,
) => {
  const voices = new Set(voiceList);
  if (selectedVoice) {
    voices.add(selectedVoice);
  }
  return [...voices].map((voice) => ({ value: voice, label: voice }));
};

const localTtsVoiceOptions: { value: LocalTtsVoice; label: string }[] = [
  {
    value: "supertonic_2_onnx",
    label: "Supertonic 2 ONNX",
  },
  {
    value: "supertonic_3_onnx",
    label: "Supertonic 3 ONNX",
  },
  {
    value: "supertonic_3_onnx_quantized",
    label: "Supertonic3 (quantized)",
  },
];

const {
  defaultVoice: defaultLocalTtsVoice,
  voices,
  speakers,
} = modelContracts.localTts;
const languageNames = new Intl.DisplayNames("en", { type: "language" });

const ttsVoiceLanguageOptions = (voice: LocalTtsVoice) =>
  voices
    .find(({ id }) => id === voice)
    ?.languages?.map((value) => ({
      value,
      label: languageNames.of(value) ?? value,
    })) ?? null;

const supertonicSpeakerOptions = speakers.map(({ id, label }) => ({
  value: String(id),
  label,
}));
const ttsVoiceSpeakerOptions = (voice: LocalTtsVoice) =>
  voices.some(({ id }) => id === voice) ? supertonicSpeakerOptions : null;

const defaultTtsVoiceLanguage = (_voice: LocalTtsVoice) => "en";

export const SpeechMappingRows: React.FC<{
  mappings: SpeechMapping[];
  config: ParapperConfig;
  outputAudioDevices: AudioDeviceInfo[];
  voiceList: string[];
  refreshingVoiceList: boolean;
  modelLocked: boolean;
  yncPluginAvailable: boolean;
  android: boolean;
  onRefreshVoiceList: () => void;
  onChange: (mappings: SpeechMapping[]) => void;
}> = ({
  mappings,
  config,
  outputAudioDevices,
  voiceList,
  refreshingVoiceList,
  modelLocked,
  yncPluginAvailable,
  android,
  onRefreshVoiceList,
  onChange,
}) => {
  const { t } = useTranslation();
  const outputAudioDeviceOptions = useMemo(
    () =>
      buildOutputAudioDeviceOptions(outputAudioDevices, (kind) =>
        t(`audioOutputKind.${kind}`),
      ),
    [outputAudioDevices, t],
  );
  const defaultTranslationTarget =
    config.translation_mappings[0]?.target_lang ?? "en";
  const backendOptions = [
    ...(yncPluginAvailable
      ? [
          {
            value: "ync",
            label: t("speechSettings.backend.ync"),
          },
        ]
      : []),
    {
      value: "local_tts",
      label: t("speechSettings.backend.localTts"),
    },
  ];
  const defaultBackend: SpeechBackend = yncPluginAvailable
    ? "ync"
    : "local_tts";

  return (
    <MappingList
      rows={mappings}
      addLabel={t("speechSettings.mapping.addRow")}
      moveUpLabel={t("speechSettings.mapping.moveUp")}
      moveDownLabel={t("speechSettings.mapping.moveDown")}
      deleteLabel={t("speechSettings.mapping.deleteRow")}
      mutationDisabled={modelLocked}
      renderBeforeDeleteActions={(mapping, updateMapping) => (
        <Tooltip
          label={
            mapping.muted
              ? t("speechSettings.mapping.unmute")
              : t("speechSettings.mapping.mute")
          }
        >
          <ActionIcon
            aria-label={
              mapping.muted
                ? t("speechSettings.mapping.unmute")
                : t("speechSettings.mapping.mute")
            }
            variant="outline"
            color="gray"
            style={{
              borderColor: "var(--mantine-color-default-border)",
            }}
            onClick={() => updateMapping({ muted: !mapping.muted })}
          >
            {mapping.muted ? <IconVolumeOff /> : <IconVolumeUp />}
          </ActionIcon>
        </Tooltip>
      )}
      createRow={(): SpeechMapping => ({
        id: makeId("speech"),
        source_kind: "recognition" as const,
        input_source: { kind: android ? "all" : "unassigned" },
        source_lang: null,
        target_lang: null,
        backend: defaultBackend,
        talker: "",
        local_tts_voice: defaultLocalTtsVoice,
        local_tts_language: null,
        local_tts_speaker_id: null,
        output_device_id: null,
        output_device_host: null,
        output_device_name: null,
        muted: false,
        volume: 0,
      })}
      onChange={onChange}
      renderHeader={(mapping, updateMapping) => (
        <SegmentedControl
          value={mapping.source_kind}
          disabled={modelLocked}
          data={[
            {
              value: "recognition",
              label: t("speechSettings.mapping.sourceKind.recognition"),
            },
            {
              value: "translation",
              label: t("speechSettings.mapping.sourceKind.translation"),
            },
          ]}
          onChange={(value) =>
            updateMapping({
              source_kind: value as SpeechSourceKind,
              target_lang:
                value === "translation"
                  ? (mapping.target_lang ?? defaultTranslationTarget)
                  : null,
            })
          }
        />
      )}
      renderBody={(mapping, updateMapping) => {
        const backend =
          !yncPluginAvailable && mapping.backend === "ync"
            ? "local_tts"
            : mapping.backend;

        return (
          <>
            {!android && (
              <MappingInputSelect
                config={config}
                inputSource={mapping.input_source}
                disabled={modelLocked}
                onChange={(input_source) => updateMapping({ input_source })}
                showLabel
              />
            )}
            {mapping.source_kind === "recognition" ? (
              <Select
                label={t("speechSettings.mapping.sourceLang")}
                data={[
                  {
                    value: "any",
                    label: t("speechSettings.mapping.anyLanguage"),
                  },
                  ...recognitionLanguageOptions,
                ]}
                value={mapping.source_lang ?? "any"}
                allowDeselect={false}
                disabled={modelLocked}
                onChange={(value) =>
                  updateMapping({ source_lang: value === "any" ? null : value })
                }
              />
            ) : (
              <Select
                label={t("speechSettings.mapping.targetLang")}
                data={translationLanguageOptions}
                value={mapping.target_lang ?? defaultTranslationTarget}
                allowDeselect={false}
                disabled={modelLocked}
                onChange={(value) =>
                  updateMapping({
                    target_lang: value ?? defaultTranslationTarget,
                  })
                }
              />
            )}
            {!android ? (
              <Select
                label={t("speechSettings.backend.label")}
                data={backendOptions}
                value={backend}
                allowDeselect={false}
                disabled={modelLocked}
                onChange={(value) => {
                  const backend = (value ?? defaultBackend) as SpeechBackend;
                  const selectedLocalTtsVoice =
                    backend === "local_tts"
                      ? (mapping.local_tts_voice ?? defaultLocalTtsVoice)
                      : mapping.local_tts_voice;
                  const localTtsVoice =
                    backend === "local_tts"
                      ? (selectedLocalTtsVoice ?? defaultLocalTtsVoice)
                      : null;
                  updateMapping({
                    backend,
                    local_tts_voice: localTtsVoice,
                    local_tts_language:
                      localTtsVoice && ttsVoiceLanguageOptions(localTtsVoice)
                        ? (mapping.local_tts_language ??
                          defaultTtsVoiceLanguage(localTtsVoice))
                        : null,
                    local_tts_speaker_id:
                      localTtsVoice && ttsVoiceSpeakerOptions(localTtsVoice)
                        ? (mapping.local_tts_speaker_id ?? 0)
                        : null,
                  });
                }}
              />
            ) : null}
            {backend === "local_tts" ? (
              <>
                <Select
                  label={t("speechSettings.localTtsVoice.label")}
                  data={localTtsVoiceOptions}
                  value={mapping.local_tts_voice ?? defaultLocalTtsVoice}
                  allowDeselect={false}
                  disabled={modelLocked}
                  onChange={(value) => {
                    const localTtsVoice =
                      (value as LocalTtsVoice | null) ?? defaultLocalTtsVoice;
                    updateMapping({
                      local_tts_voice: localTtsVoice,
                      local_tts_language: ttsVoiceLanguageOptions(localTtsVoice)
                        ? defaultTtsVoiceLanguage(localTtsVoice)
                        : null,
                      local_tts_speaker_id: ttsVoiceSpeakerOptions(
                        localTtsVoice,
                      )
                        ? 0
                        : null,
                    });
                  }}
                />
                {ttsVoiceLanguageOptions(
                  mapping.local_tts_voice ?? defaultLocalTtsVoice,
                ) ? (
                  <Group grow>
                    <Select
                      label={t("speechSettings.localTtsLanguage.label")}
                      data={
                        ttsVoiceLanguageOptions(
                          mapping.local_tts_voice ?? defaultLocalTtsVoice,
                        ) ?? []
                      }
                      value={
                        mapping.local_tts_language ??
                        defaultTtsVoiceLanguage(
                          mapping.local_tts_voice ?? defaultLocalTtsVoice,
                        )
                      }
                      allowDeselect={false}
                      onChange={(value) =>
                        updateMapping({
                          local_tts_language:
                            value ??
                            defaultTtsVoiceLanguage(
                              mapping.local_tts_voice ?? defaultLocalTtsVoice,
                            ),
                        })
                      }
                    />
                    <Select
                      label={t("speechSettings.localTtsSpeaker.label")}
                      data={
                        ttsVoiceSpeakerOptions(
                          mapping.local_tts_voice ?? defaultLocalTtsVoice,
                        ) ?? []
                      }
                      value={String(mapping.local_tts_speaker_id ?? 0)}
                      allowDeselect={false}
                      onChange={(value) =>
                        updateMapping({
                          local_tts_speaker_id: Number(value ?? 0),
                        })
                      }
                    />
                  </Group>
                ) : null}
                <Select
                  label={t("speechSettings.outputAudioDevice.label")}
                  placeholder={t(
                    "speechSettings.outputAudioDevice.placeholder",
                  )}
                  data={outputAudioDeviceOptions}
                  value={
                    mapping.output_device_host && mapping.output_device_id
                      ? `${mapping.output_device_host}\u0000${mapping.output_device_id}`
                      : null
                  }
                  clearable
                  searchable
                  maxDropdownHeight={180}
                  disabled={modelLocked}
                  onChange={(value) => {
                    if (!value) {
                      updateMapping({
                        output_device_id: null,
                        output_device_host: null,
                        output_device_name: null,
                      });
                      return;
                    }

                    const [host, id] = value.split("\u0000");
                    const device = outputAudioDevices.find(
                      (candidate) =>
                        candidate.host === host && candidate.id === id,
                    );
                    updateMapping({
                      output_device_id: id,
                      output_device_host: host,
                      output_device_name: device?.display_name ?? null,
                    });
                  }}
                />
              </>
            ) : (
              <Group align="end" gap="xs" wrap="nowrap">
                <Select
                  label={t("speechSettings.talker.label")}
                  data={buildVoiceOptions(voiceList, mapping.talker)}
                  value={mapping.talker || null}
                  clearable
                  searchable
                  nothingFoundMessage={t("speechSettings.talker.empty")}
                  style={{ flex: 1 }}
                  onChange={(value) => updateMapping({ talker: value ?? "" })}
                />
                <Button
                  variant="light"
                  loading={refreshingVoiceList}
                  onClick={onRefreshVoiceList}
                >
                  {t("speechSettings.talker.refresh")}
                </Button>
              </Group>
            )}
            <VolumeSlider
              label={t("speechSettings.volume.label")}
              value={mapping.volume}
              onChange={(value) => updateMapping({ volume: value })}
            />
          </>
        );
      }}
    />
  );
};

const VolumeSlider: React.FC<{
  label: string;
  value: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}> = ({ label, value, disabled = false, onChange }) => (
  <Stack gap={4}>
    <Group justify="space-between" wrap="nowrap">
      <Text size="sm" fw={500}>
        {label}
      </Text>
      <Text size="sm" c="dimmed" style={{ fontVariantNumeric: "tabular-nums" }}>
        {value.toFixed(1)} dB
      </Text>
    </Group>
    <Box px={20} pb={12}>
      <Slider
        value={value}
        min={-20}
        max={20}
        step={1}
        marks={[
          {
            value: -20,
            label: (
              <Text size="xs" ta="left" w={40}>
                -20
              </Text>
            ),
          },
          {
            value: 0,
            label: (
              <Text size="xs" ta="center" w={40}>
                0
              </Text>
            ),
          },
          {
            value: 20,
            label: (
              <Text size="xs" ta="right" w={40}>
                20
              </Text>
            ),
          },
        ]}
        disabled={disabled}
        label={(sliderValue) => `${sliderValue} dB`}
        onChange={onChange}
      />
    </Box>
  </Stack>
);
