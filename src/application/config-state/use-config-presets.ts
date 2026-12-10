import { notifications } from "@mantine/notifications";
import type { TFunction } from "i18next";
import { useEffect, useState } from "react";

import { notificationColor } from "../../components/ui/theme";
import type { FrontendServices } from "../frontend-services";
import type { ConfigPreset, ParapperConfig } from "../types";

export function useConfigPresets(
  service: FrontendServices["presets"],
  t: TFunction,
) {
  const [configPresets, setConfigPresets] = useState<ConfigPreset[]>([]);

  useEffect(() => {
    void service
      .list()
      .then(setConfigPresets)
      .catch((error) => {
        notifications.show({
          title: t("notifications.configPresetsLoadFailed.title"),
          message: String(error),
          color: notificationColor.error,
        });
      });
  }, [service, t]);

  const saveConfigPreset = async (name: string, config: ParapperConfig) => {
    const presets = await service.save(name, config);
    setConfigPresets(presets);
    return presets;
  };

  const deleteConfigPreset = async (name: string) => {
    const presets = await service.delete(name);
    setConfigPresets(presets);
    return presets;
  };

  return { configPresets, saveConfigPreset, deleteConfigPreset };
}
