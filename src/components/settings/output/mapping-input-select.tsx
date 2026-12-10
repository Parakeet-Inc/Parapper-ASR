import { Select } from "@mantine/core";
import { useTranslation } from "react-i18next";

import {
  effectiveSttProfiles,
  sttProfileDisplayName,
} from "../../../application/stt-profiles/stt-profiles";
import type { MappingInput, ParapperConfig } from "../../../application/types";

export const MappingInputSelect = ({
  config,
  inputSource,
  disabled,
  onChange,
  showLabel = false,
}: {
  config: ParapperConfig;
  inputSource: MappingInput;
  disabled: boolean;
  onChange: (input: MappingInput) => void;
  showLabel?: boolean;
}) => {
  const { t } = useTranslation();
  const label = t("sttProfiles.mappingInput.label");
  const options = effectiveSttProfiles(config).map((profile) => ({
    value: "profile:" + profile.id,
    label: sttProfileDisplayName(profile, (number) =>
      t("sttProfiles.defaultName", { number }),
    ),
  }));
  const value =
    inputSource.kind === "profile"
      ? "profile:" + inputSource.id
      : inputSource.kind;
  const selected =
    inputSource.kind !== "profile" ||
    options.some((option) => option.value === value)
      ? value
      : "unassigned";

  return (
    <Select
      label={showLabel ? label : undefined}
      aria-label={label}
      data={[
        {
          value: "unassigned",
          label: t("sttProfiles.mappingInput.unassigned"),
        },
        { value: "all", label: t("sttProfiles.mappingInput.any") },
        ...options,
      ]}
      value={selected}
      allowDeselect={false}
      disabled={disabled}
      style={showLabel ? undefined : { flex: 1 }}
      onChange={(value) => {
        if (value === "unassigned" || value === "all") {
          onChange({ kind: value });
        } else if (value?.startsWith("profile:")) {
          onChange({ kind: "profile", id: value.slice("profile:".length) });
        }
      }}
    />
  );
};
