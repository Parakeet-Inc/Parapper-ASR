import type { SttProfileConfig, SttProfileDisplayColor } from "../types";

export const STT_PROFILE_DISPLAY_COLORS: readonly SttProfileDisplayColor[] = [
  "green",
  "blue",
  "violet",
  "red",
  "orange",
  "yellow",
  "white",
];

export const sttProfileDisplayName = (
  profile: Pick<SttProfileConfig, "id" | "name">,
  defaultName: (ordinal: number) => string,
) => {
  if (profile.name !== profile.id) return profile.name;
  const match = /^stt-profile-(\d+)$/.exec(profile.id);
  return match ? defaultName(Number(match[1])) : profile.name;
};

export const resolveSttProfileNameEdit = (
  profiles: readonly Pick<SttProfileConfig, "id" | "name">[],
  profile: Pick<SttProfileConfig, "id" | "name">,
  draft: string,
  defaultName: (ordinal: number) => string,
) => {
  const name = draft.trim();
  if (
    !name ||
    name === profile.name ||
    name === sttProfileDisplayName(profile, defaultName)
  ) {
    return null;
  }
  const duplicate = profiles.some(
    (candidate) =>
      candidate.id !== profile.id &&
      sttProfileDisplayName(candidate, defaultName) === name,
  );
  return duplicate ? null : name;
};

export const sttProfileListPresentation = (
  profiles: readonly SttProfileConfig[],
  selectedProfileId: string,
  defaultName: (ordinal: number) => string,
) =>
  profiles.map((profile) => ({
    id: profile.id,
    label: sttProfileDisplayName(profile, defaultName),
    color: profile.display_color,
    enabled: profile.enabled,
    selected: profile.id === selectedProfileId,
  }));
