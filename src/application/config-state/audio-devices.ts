import type {
  AudioDeviceInfo,
  AudioInputKind,
  AudioOutputKind,
} from "../types";

export type AudioDeviceOptionGroup = {
  group: string;
  items: { label: string; value: string }[];
};

const preferredHostOrder = ["Wasapi", "CoreAudio", "Null"];

// Kept in sync with `LOOPBACK_HOST_SUFFIX` in src-tauri/src/audio/device.rs: the
// backend tags system-audio (loopback) capture sources by appending this suffix to
// the host name, and resolves them back by stripping it.
const LOOPBACK_HOST_SUFFIX = " (Loopback)";
export const SYSTEM_DEFAULT_INPUT_VALUE = "system-default-input";

export const isLoopbackHost = (host: string): boolean =>
  host.endsWith(LOOPBACK_HOST_SUFFIX);

const deviceOption = (device: AudioDeviceInfo) => ({
  label: device.display_name,
  value: `${device.host}\u0000${device.id}`,
});

type DeviceLabelParts = {
  kind: AudioInputKind | AudioOutputKind;
  caption: string;
  address?: string;
};

const buildDeviceOptions = (
  audioDevices: readonly AudioDeviceInfo[],
  loopbackGroupLabel?: string,
  labelParts?: (device: AudioDeviceInfo) => DeviceLabelParts | undefined,
): AudioDeviceOptionGroup[] => {
  const regularDevices = audioDevices.filter(
    (device) => !isLoopbackHost(device.host),
  );
  const loopbackDevices = audioDevices.filter((device) =>
    isLoopbackHost(device.host),
  );

  const knownHosts = new Set(preferredHostOrder);
  const hosts = [
    ...preferredHostOrder,
    ...Array.from(
      new Set(
        regularDevices
          .map((device) => device.host)
          .filter((host) => !knownHosts.has(host)),
      ),
    ).sort(),
  ];

  const groups = hosts
    .map((host) => {
      const devices = regularDevices
        .filter((device) => device.host === host)
        .map((device) => ({
          option: deviceOption(device),
          product: device.display_name.trim(),
          parts: labelParts?.(device),
        }));
      const items = devices.map(({ option, product, parts }) => {
        if (!parts) return option;
        const { kind, caption, address } = parts;
        const label = product ? `${caption} · ${product}` : caption;
        const showAddress =
          address?.trim() &&
          devices.some(
            (other) =>
              other.option.value !== option.value &&
              other.parts?.kind === kind &&
              other.product === product,
          );
        return {
          ...option,
          label: showAddress ? `${label} (${address})` : label,
        };
      });
      return { group: host, items };
    })
    .filter((group) => group.items.length > 0);

  if (loopbackDevices.length > 0) {
    // All loopback sources are collapsed under a single, human-friendly group
    // regardless of their underlying host (there is at most one per platform).
    groups.push({
      group: loopbackGroupLabel ?? "Loopback",
      items: loopbackDevices.map(deviceOption),
    });
  }

  return groups;
};

export const buildAudioDeviceOptions = (
  devices: readonly AudioDeviceInfo[],
  loopbackGroupLabel?: string,
  inputKindLabel?: (kind: AudioInputKind) => string,
) =>
  buildDeviceOptions(devices, loopbackGroupLabel, (device) => {
    const kind = device.input_kind;
    if (!kind || !inputKindLabel) return;
    return {
      kind,
      caption: inputKindLabel(kind),
      address: kind === "built_in" ? device.input_address : undefined,
    };
  });

export const buildAndroidMicrophoneOptions = (
  devices: readonly AudioDeviceInfo[],
  defaultLabel: string,
  inputKindLabel: (kind: AudioInputKind) => string,
) => [
  { value: SYSTEM_DEFAULT_INPUT_VALUE, label: defaultLabel },
  ...buildAudioDeviceOptions(
    devices.filter((device) => !isLoopbackHost(device.host)),
    undefined,
    inputKindLabel,
  ),
];

export const buildOutputAudioDeviceOptions = (
  devices: readonly AudioDeviceInfo[],
  outputKindLabel: (kind: AudioOutputKind) => string,
) =>
  buildDeviceOptions(devices, undefined, (device) => {
    const kind = device.output_kind;
    if (!kind) return;
    return {
      kind,
      caption: outputKindLabel(kind),
      address:
        kind === "built_in_speaker" || kind === "earpiece"
          ? device.output_address
          : undefined,
    };
  });
