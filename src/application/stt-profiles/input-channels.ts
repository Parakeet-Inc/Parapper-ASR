import type { AudioDeviceInfo, SttProfileConfig } from "../types";

export const nextAvailableInputChannel = (
  profiles: readonly SttProfileConfig[],
  inputAudioDevices: readonly AudioDeviceInfo[],
  preferred: SttProfileConfig["input"],
) => {
  if (preferred.device_host === null && preferred.device_id === null) {
    return { ...preferred, channel_index: 0, muted: false };
  }
  const preferredDevice = inputAudioDevices.find(
    (device) =>
      device.host === preferred.device_host &&
      device.id === preferred.device_id,
  );
  const candidates = preferredDevice
    ? [preferredDevice]
    : inputAudioDevices.filter((device) => device.channels > 0);

  for (const device of candidates) {
    for (
      let channelIndex = 0;
      channelIndex < device.channels;
      channelIndex += 1
    ) {
      const used = profiles.some(
        (profile) =>
          profile.input.device_host === device.host &&
          profile.input.device_id === device.id &&
          profile.input.channel_index === channelIndex,
      );
      if (!used) {
        return {
          device_host: device.host,
          device_id: device.id,
          device_name: device.display_name,
          channel_index: channelIndex,
          volume_db: 0,
          muted: false,
        };
      }
    }
  }
  if (preferredDevice && preferred.channel_index < preferredDevice.channels) {
    return { ...preferred, muted: false };
  }
  return null;
};

export const occupiedInputChannelsForDevice = (
  profiles: readonly SttProfileConfig[],
  selectedProfileId: string,
  input: SttProfileConfig["input"],
) =>
  new Set(
    profiles
      .filter(
        (profile) =>
          profile.id !== selectedProfileId &&
          profile.input.device_host === input.device_host &&
          profile.input.device_id === input.device_id,
      )
      .map((profile) => profile.input.channel_index),
  );

export type InputChannelChoice = {
  channelIndex: number;
  occupied: boolean;
};

export const buildInputChannelRows = (
  profiles: readonly SttProfileConfig[],
  selectedProfileId: string,
  device: AudioDeviceInfo,
  channelsPerRow = 16,
): InputChannelChoice[][] => {
  const occupied = occupiedInputChannelsForDevice(profiles, selectedProfileId, {
    device_host: device.host,
    device_id: device.id,
    device_name: device.display_name,
    channel_index: 0,
    volume_db: 0,
    muted: false,
  });
  const choices = Array.from(
    { length: device.channels },
    (_, channelIndex) => ({
      channelIndex,
      occupied: occupied.has(channelIndex),
    }),
  );

  return Array.from(
    { length: Math.ceil(choices.length / channelsPerRow) },
    (_, rowIndex) =>
      choices.slice(rowIndex * channelsPerRow, (rowIndex + 1) * channelsPerRow),
  );
};

export const availableInputChannelForProfile = (
  profiles: readonly SttProfileConfig[],
  selectedProfileId: string,
  device: AudioDeviceInfo,
) => {
  const selected = profiles.find((profile) => profile.id === selectedProfileId);
  if (
    selected?.input.device_host === device.host &&
    selected.input.device_id === device.id &&
    selected.input.channel_index < device.channels
  ) {
    return selected.input.channel_index;
  }

  const occupied = occupiedInputChannelsForDevice(profiles, selectedProfileId, {
    device_host: device.host,
    device_id: device.id,
    device_name: device.display_name,
    channel_index: 0,
    volume_db: 0,
    muted: false,
  });
  return (
    Array.from({ length: device.channels }, (_, channelIndex) =>
      occupied.has(channelIndex) ? null : channelIndex,
    ).find((channelIndex) => channelIndex !== null) ??
    (device.channels > 0 ? 0 : null)
  );
};
