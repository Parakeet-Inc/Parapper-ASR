import { usesMobileLayout } from "../../application/device-layout";
import type { DeviceIdentity } from "../../application/device-layout";

export const browserLayoutParameter = "parapper-layout";

export function browserLayout(device: DeviceIdentity, url?: URL) {
  const requested = url?.searchParams.get(browserLayoutParameter);
  if (requested === "mobile" || requested === "desktop") return requested;
  return usesMobileLayout(device) ? "mobile" : "desktop";
}
