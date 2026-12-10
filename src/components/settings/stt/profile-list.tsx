import {
  ActionIcon,
  Button,
  Checkbox,
  ColorSwatch,
  Group,
  Modal,
  Select,
  Stack,
  Text,
} from "@mantine/core";
import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";

import {
  sttProfileDisplayName,
  type sttProfileListPresentation,
} from "../../../application/stt-profiles/stt-profiles";
import type { SttProfileConfig } from "../../../application/types";
import { STT_PROFILE_DISPLAY_COLOR_CSS } from "../../runtime/stt-profile-colors";

import IconAdd from "~icons/material-symbols/add";
import IconDelete from "~icons/material-symbols/delete";

type SttProfileSelectorProps = {
  profiles: ReturnType<typeof sttProfileListPresentation>;
  value: string;
  onChange: (profileId: string) => void;
};

export const SttProfileSelector: React.FC<SttProfileSelectorProps> = ({
  profiles,
  value,
  onChange,
}) => {
  const { t } = useTranslation();
  const selectedProfile = profiles.find((profile) => profile.id === value);
  const selectedProfileColor = selectedProfile
    ? STT_PROFILE_DISPLAY_COLOR_CSS[selectedProfile.color]
    : null;
  return (
    <Select
      label={t("sttProfiles.selectorLabel")}
      data={profiles.map(({ id, label }) => ({ value: id, label }))}
      value={value}
      leftSection={
        selectedProfile ? (
          <ColorSwatch
            color={selectedProfileColor ?? "transparent"}
            size={12}
            style={{ border: "1px solid var(--mantine-color-default-border)" }}
          />
        ) : undefined
      }
      renderOption={({ option }) => {
        const profile = profiles.find(({ id }) => id === option.value);
        return (
          <Group gap="xs" wrap="nowrap">
            {profile ? (
              <ColorSwatch
                color={STT_PROFILE_DISPLAY_COLOR_CSS[profile.color]}
                size={12}
                style={{
                  border: "1px solid var(--mantine-color-default-border)",
                }}
              />
            ) : null}
            <Text size="sm">{option.label}</Text>
          </Group>
        );
      }}
      allowDeselect={false}
      onChange={(next) => {
        if (next) onChange(next);
      }}
    />
  );
};

type SttProfileListProps = {
  profiles: Array<
    ReturnType<typeof sttProfileListPresentation>[number] & {
      enabled: boolean;
    }
  >;
  runtimeLocked: boolean;
  onChange: (profileId: string) => void;
  onEnabledChange: (profileId: string, enabled: boolean) => void;
  onDelete: (profileId: string) => void;
  onAdd: () => void;
  onAddLan?: () => void;
};

export const SttProfileList: React.FC<SttProfileListProps> = ({
  profiles,
  runtimeLocked,
  onChange,
  onEnabledChange,
  onDelete,
  onAdd,
  onAddLan,
}) => {
  const { t } = useTranslation();
  const enabledProfileCount = profiles.filter(
    (profile) => profile.enabled,
  ).length;
  return (
    <Stack gap={4}>
      <Text size="sm" fw={500}>
        {t("sttProfiles.selectorLabel")}
      </Text>
      <Stack gap={4} role="listbox" aria-label={t("sttProfiles.selectorLabel")}>
        {profiles.map(({ id, label, color, selected, enabled }) => {
          const isLastEnabledProfile = enabled && enabledProfileCount === 1;
          const profileColor = STT_PROFILE_DISPLAY_COLOR_CSS[color];
          const profileButtonColor =
            profileColor === "transparent" ? "gray" : color;
          const selectedBorderColor =
            profileColor === "transparent"
              ? "var(--mantine-color-gray-6)"
              : profileColor;
          return (
            <Group
              key={id}
              gap="xs"
              wrap="nowrap"
              p={4}
              styles={{
                root: {
                  borderRadius: "var(--mantine-radius-sm)",
                  border: `1px solid ${
                    selected
                      ? selectedBorderColor
                      : "var(--mantine-color-default-border)"
                  }`,
                },
              }}
            >
              <Button
                role="option"
                aria-selected={selected}
                variant={selected ? "light" : "subtle"}
                color={selected ? profileButtonColor : "gray"}
                style={{ flex: 1 }}
                justify="flex-start"
                leftSection={
                  <ColorSwatch
                    color={profileColor}
                    size={14}
                    style={{
                      border: "1px solid var(--mantine-color-default-border)",
                    }}
                  />
                }
                onClick={() => onChange(id)}
              >
                {label}
              </Button>
              <Checkbox
                aria-label={t("sttProfiles.enabledFor", { name: label })}
                checked={enabled}
                disabled={runtimeLocked || isLastEnabledProfile}
                style={
                  isLastEnabledProfile
                    ? ({
                        opacity: 1,
                        "--checkbox-color": "var(--mantine-color-blue-filled)",
                      } as CSSProperties)
                    : undefined
                }
                styles={
                  isLastEnabledProfile
                    ? {
                        root: { opacity: 1 },
                        input: {
                          opacity: 1,
                          backgroundColor: "var(--mantine-color-blue-filled)",
                          borderColor: "var(--mantine-color-blue-filled)",
                        },
                        icon: {
                          opacity: 1,
                          color: "var(--mantine-color-white)",
                        },
                      }
                    : undefined
                }
                onChange={(event) =>
                  onEnabledChange(id, event.currentTarget.checked)
                }
              />
              <ActionIcon
                variant="subtle"
                color="red"
                aria-label={t("sttProfiles.deleteFor", { name: label })}
                disabled={runtimeLocked || profiles.length <= 1}
                onClick={() => onDelete(id)}
              >
                <IconDelete />
              </ActionIcon>
            </Group>
          );
        })}
      </Stack>
      <Button
        variant="light"
        leftSection={<IconAdd />}
        disabled={runtimeLocked}
        onClick={onAdd}
      >
        {t("sttProfiles.add")}
      </Button>
      {onAddLan && (
        <Button
          variant="light"
          leftSection={<IconAdd />}
          disabled={runtimeLocked}
          onClick={onAddLan}
        >
          {t("sttProfiles.addLanInput")}
        </Button>
      )}
    </Stack>
  );
};

type SttProfileDeleteConfirmationModalProps = {
  profile: SttProfileConfig | null;
  disabled: boolean;
  withinPortal?: boolean;
  onCancel: () => void;
  onConfirm: () => void;
};

export const SttProfileDeleteConfirmationModal: React.FC<
  SttProfileDeleteConfirmationModalProps
> = ({ profile, disabled, withinPortal, onCancel, onConfirm }) => {
  const { t } = useTranslation();
  const profileName = profile
    ? sttProfileDisplayName(profile, (number) =>
        t("sttProfiles.defaultName", { number }),
      )
    : "";

  return (
    <Modal
      opened={profile !== null}
      onClose={onCancel}
      title={t("sttProfiles.deleteConfirmationTitle")}
      centered
      withinPortal={withinPortal}
    >
      <Stack gap="md">
        <Text size="sm">
          {t("sttProfiles.deleteConfirmationBody", { name: profileName })}
        </Text>
        <Group justify="flex-end">
          <Button variant="subtle" onClick={onCancel}>
            {t("common.cancel")}
          </Button>
          <Button color="red" disabled={disabled} onClick={onConfirm}>
            {t("sttProfiles.delete")}
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
};
