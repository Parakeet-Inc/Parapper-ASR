import type {
  AudioDeviceInfo,
  MappingInput,
  ParapperConfig,
  SttProfileConfig,
} from "../types";
import { nextAvailableInputChannel } from "./input-channels";
import {
  DEFAULT_STT_PROFILE_DISPLAY_COLOR,
  effectiveSttProfiles,
  materializeSttProfiles,
  virtualSttProfileFromLegacy,
} from "./legacy";

export {
  sttProfileEditorConfig,
  sttProfileWithAsrModel,
  updateSttProfileFromEditorField,
} from "./editor-config";
export {
  availableInputChannelForProfile,
  buildInputChannelRows,
  type InputChannelChoice,
  nextAvailableInputChannel,
  occupiedInputChannelsForDevice,
} from "./input-channels";
export {
  DEFAULT_STT_PROFILE_DISPLAY_COLOR,
  DEFAULT_STT_PROFILE_ID,
  effectiveSttProfiles,
  materializeSttProfiles,
  virtualSttProfileFromLegacy,
} from "./legacy";
export {
  resolveSttProfileNameEdit,
  STT_PROFILE_DISPLAY_COLORS,
  sttProfileDisplayName,
  sttProfileListPresentation,
} from "./presentation";

export const addLanSttProfile = (config: ParapperConfig): ParapperConfig => {
  const profiles = effectiveSttProfiles(config);
  const id = nextProfileId(profiles);
  const template = virtualSttProfileFromLegacy(config);
  return materializeSttProfiles(config, [
    ...profiles,
    {
      ...template,
      id,
      name: id,
      input: {
        kind: "lan_caption",
        device_host: null,
        device_id: null,
        device_name: null,
        channel_index: 0,
        volume_db: 0,
        muted: false,
      },
    },
  ]);
};

export const updateSttProfile = (
  config: ParapperConfig,
  profileId: string,
  update: (profile: SttProfileConfig) => SttProfileConfig,
): ParapperConfig =>
  materializeSttProfiles(
    config,
    effectiveSttProfiles(config).map((profile) =>
      profile.id === profileId ? update(profile) : profile,
    ),
  );

const nextProfileId = (profiles: readonly SttProfileConfig[]) => {
  const used = new Set(profiles.map((profile) => profile.id));
  let ordinal = profiles.length + 1;
  let id = `stt-profile-${ordinal}`;
  while (used.has(id)) {
    ordinal += 1;
    id = `stt-profile-${ordinal}`;
  }
  return id;
};

export const addSttProfile = (
  config: ParapperConfig,
  selectedProfileId: string,
  inputAudioDevices: readonly AudioDeviceInfo[],
): ParapperConfig | null => {
  const profiles = effectiveSttProfiles(config);
  const selected =
    profiles.find(
      (profile) =>
        profile.id === selectedProfileId &&
        profile.input.kind !== "lan_caption",
    ) ??
    profiles.find((profile) => profile.input.kind !== "lan_caption") ??
    virtualSttProfileFromLegacy(config);
  const input = nextAvailableInputChannel(
    profiles,
    inputAudioDevices,
    selected.input,
  );
  if (!input) return null;

  const id = nextProfileId(profiles);
  return materializeSttProfiles(config, [
    ...profiles,
    {
      ...selected,
      id,
      name: id,
      enabled: true,
      neo_http_enabled: true,
      developer_http_enabled: true,
      display_color: DEFAULT_STT_PROFILE_DISPLAY_COLOR,
      input,
      noise_cancellation: { ...selected.noise_cancellation },
      segmentation: { ...selected.segmentation },
      turn: { ...selected.turn },
      asr: {
        ...selected.asr,
        hotwords: structuredClone(selected.asr.hotwords),
        enabled_models: [...selected.asr.enabled_models],
        runtime_profiles: [],
      },
    },
  ]);
};

export const deleteSttProfile = (
  config: ParapperConfig,
  profileId: string,
): { config: ParapperConfig; selectedProfileId: string } | null => {
  const profiles = effectiveSttProfiles(config);
  if (profiles.length <= 1) return null;
  const index = profiles.findIndex((profile) => profile.id === profileId);
  if (index < 0) return null;
  const remaining = profiles.filter((profile) => profile.id !== profileId);
  const selectedProfileId = remaining[Math.min(index, remaining.length - 1)].id;
  const profilesWithAnEnabledProfile = remaining.some(
    (profile) => profile.enabled,
  )
    ? remaining
    : remaining.map((profile) =>
        profile.id === selectedProfileId
          ? { ...profile, enabled: true }
          : profile,
      );
  const clearRemovedInput = <T extends { input_source: MappingInput }>(
    mapping: T,
  ): T =>
    mapping.input_source.kind === "profile" &&
    mapping.input_source.id === profileId
      ? { ...mapping, input_source: { kind: "unassigned" } }
      : mapping;
  return {
    config: materializeSttProfiles(
      {
        ...config,
        translation_mappings:
          config.translation_mappings.map(clearRemovedInput),
        speech_mappings: config.speech_mappings.map(clearRemovedInput),
      },
      profilesWithAnEnabledProfile,
    ),
    selectedProfileId,
  };
};

/**
 * Updates a profile's activation without permitting a persisted profile mode
 * that has no capture lane left to run.
 */
export const setSttProfileEnabled = (
  config: ParapperConfig,
  profileId: string,
  enabled: boolean,
): ParapperConfig => {
  const profiles = effectiveSttProfiles(config);
  const profile = profiles.find((candidate) => candidate.id === profileId);
  if (!profile || profile.enabled === enabled) return config;
  if (
    !enabled &&
    profiles.filter((candidate) => candidate.enabled).length === 1
  ) {
    return config;
  }
  return materializeSttProfiles(
    config,
    profiles.map((candidate) =>
      candidate.id === profileId ? { ...candidate, enabled } : candidate,
    ),
  );
};
