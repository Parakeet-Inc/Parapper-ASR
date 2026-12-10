export type DeviceIdentity = Pick<
  Navigator,
  "userAgent" | "platform" | "maxTouchPoints"
>;

export const usesMobileLayout = (device: DeviceIdentity): boolean =>
  /android|iphone|ipad|ipod/i.test(device.userAgent) ||
  // iPadOS can advertise a Mac desktop user agent.
  (device.platform === "MacIntel" && device.maxTouchPoints > 1);
