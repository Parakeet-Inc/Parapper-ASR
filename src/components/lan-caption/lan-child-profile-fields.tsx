import { Group, Select, TextInput } from "@mantine/core";
import { useTranslation } from "react-i18next";

import { STT_PROFILE_DISPLAY_COLORS } from "../../application/stt-profiles/stt-profiles";
import type { LanChildProfile } from "../../application/types";

export function LanChildProfileFields({
  profile,
  onChange,
  disabled,
}: {
  profile: LanChildProfile;
  onChange: (profile: LanChildProfile) => void;
  disabled: boolean;
}) {
  const { t } = useTranslation();
  return (
    <Group grow align="flex-start">
      <TextInput
        label={t("lanConnection.childName")}
        placeholder={t("lanConnection.childNamePlaceholder")}
        value={profile.name}
        maxLength={32}
        disabled={disabled}
        onChange={(event) => {
          const name = event.currentTarget.value;
          if (!/\p{Cc}/u.test(name)) onChange({ ...profile, name });
        }}
      />
      <Select
        label={t("sttProfiles.color")}
        data={STT_PROFILE_DISPLAY_COLORS.map((value) => ({
          value,
          label: t(`sttProfiles.colors.${value}`),
        }))}
        value={profile.color}
        allowDeselect={false}
        disabled={disabled}
        onChange={(value) => {
          const color = STT_PROFILE_DISPLAY_COLORS.find(
            (option) => option === value,
          );
          if (color) onChange({ ...profile, color });
        }}
      />
    </Group>
  );
}
