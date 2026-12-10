import { notifications } from "@mantine/notifications";
import type { TFunction } from "i18next";
import { type Dispatch, type SetStateAction, useEffect, useRef } from "react";

import { notificationColor } from "../../components/ui/theme";
import type {
  FrontendCapabilities,
  FrontendServices,
} from "../frontend-services";
import type { ConnectionStateEvent, ParapperConfig } from "../types";
import { applyConnectionAvailability, type RuntimeState } from "./reducer";

export const canNeoMainTextDelayTranslationSpeech = (config: ParapperConfig) =>
  config.neo_http_enabled &&
  config.translation_enabled &&
  config.translation_mappings.length > 0 &&
  config.speech_mappings.some(
    (mapping) =>
      !mapping.muted &&
      mapping.source_kind === "translation" &&
      mapping.backend === "ync" &&
      mapping.talker.trim() !== "",
  );

export const useConnectionStatus = ({
  services,
  capabilities,
  config,
  setRuntime,
  t,
}: {
  services: Pick<FrontendServices, "connections">;
  capabilities: Pick<FrontendCapabilities, "externalConnectionProbe">;
  config: ParapperConfig | null;
  setRuntime: Dispatch<SetStateAction<RuntimeState>>;
  t: TFunction;
}) => {
  const nativeConnectionsDisabled = !capabilities.externalConnectionProbe;
  const notifiedMissingTargetsRef = useRef<Set<ConnectionStateEvent["target"]>>(
    new Set(),
  );

  const applyConnectionState = (
    target: ConnectionStateEvent["target"],
    found: boolean,
    detail?: string | null,
    clearOnFound = true,
  ) => {
    if (found && !clearOnFound) {
      return;
    }

    setRuntime((current) =>
      applyConnectionAvailability(current, target, found),
    );

    if (found) {
      notifiedMissingTargetsRef.current.delete(target);
      return;
    }

    if (notifiedMissingTargetsRef.current.has(target)) {
      return;
    }
    notifiedMissingTargetsRef.current.add(target);
    notifications.show({
      title: t(`notifications.connectionNotFound.${target}.title`),
      message:
        detail ?? t(`notifications.connectionNotFound.${target}.message`),
      color: notificationColor.warn,
    });
    if (detail) console.warn(detail);
  };

  useEffect(() => {
    if (!config) return;

    if (!canNeoMainTextDelayTranslationSpeech(config)) {
      setRuntime((current) => ({
        ...current,
        translationSpeechDelaySuspected: false,
      }));
    }

    if (nativeConnectionsDisabled) {
      applyConnectionState("neo", true);
      applyConnectionState("vrchat", true);
      return;
    }

    if (config.neo_http_enabled) {
      void services.connections
        .checkNeo(config.neo_http_enabled, config.neo_http_port)
        .then(async (found) => {
          const detectedPort = found
            ? null
            : await services.connections.findNeoPort().catch(() => null);
          const detail =
            detectedPort && detectedPort !== config.neo_http_port
              ? t("notifications.connectionNotFound.neo.detectedPortMessage", {
                  configuredPort: config.neo_http_port,
                  detectedPort,
                })
              : null;
          applyConnectionState("neo", found, detail, false);
        });
    } else {
      applyConnectionState("neo", true);
    }

    if (config.vrc_osc_micmute) {
      void services.connections
        .checkVrchat(config.vrc_osc_micmute)
        .then((found) => applyConnectionState("vrchat", found, null, false));
    } else {
      applyConnectionState("vrchat", true);
    }
  }, [
    config?.neo_http_enabled,
    config?.neo_http_port,
    config?.vrc_osc_micmute,
    nativeConnectionsDisabled,
    services.connections,
  ]);

  return applyConnectionState;
};
