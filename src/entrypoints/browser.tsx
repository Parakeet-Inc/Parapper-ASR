import "@mantine/core/styles.css";
import "@mantine/notifications/styles.css";
import {
  ColorSchemeScript,
  MantineProvider,
  localStorageColorSchemeManager,
} from "@mantine/core";
import { Notifications, notifications } from "@mantine/notifications";
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { useTranslation } from "react-i18next";

import "../i18n";
import { App } from "../app";
import { useLanChildProfile } from "../components/lan-caption/use-lan-child-profile";
import { theme } from "../components/ui/theme";
import {
  CaptionClient,
  initialCaptionClientState,
} from "../platform/browser/caption-client";
import {
  browserCapabilities,
  createBrowserFrontendServices,
} from "../platform/browser/frontend-services";

function BrowserApp() {
  const { t } = useTranslation();
  const [profile, setProfile] = useLanChildProfile();
  const [captionState, setCaptionState] = useState(initialCaptionClientState);
  const [captionClient] = useState(
    () => new CaptionClient(setCaptionState, profile),
  );
  const [{ services, capabilities }] = useState(() => {
    const services = createBrowserFrontendServices((caption) =>
      captionClient.send(caption),
    );
    const capabilities = browserCapabilities(navigator, new URL(location.href));
    return { services, capabilities };
  });
  const { connection, offer, openConnection, error, supportsProfileUpdates } =
    captionState;
  const connecting = connection === "connecting";
  const connected = connection === "connected";
  const showConnection = Boolean(offer) || connecting || connected;
  const qrError = showConnection ? null : error;
  useEffect(() => captionClient.start(true), [captionClient]);
  useEffect(() => {
    if (qrError) {
      notifications.show({
        message: t(`lanConnection.errors.${qrError}`),
        color: "red",
      });
    }
  }, [openConnection, qrError, t]);

  let message = t("lanConnection.localNetworkPermission");
  if (connected) {
    message = t("lanConnection.pcConnected");
  } else if (error) {
    message = t(`lanConnection.errors.${error}`);
  }

  return (
    <App
      services={services}
      capabilities={capabilities}
      captionClient={
        showConnection
          ? {
              profile,
              openConnection,
              onProfileChange: (next) => {
                setProfile(next);
                captionClient.updateProfile(next);
              },
              profileDisabled: connected && !supportsProfileUpdates,
              showProfileCompatibilityHelp: Boolean(
                offer && !offer.supportsProfileUpdates,
              ),
              connect:
                !connected && offer
                  ? () => void captionClient.connect()
                  : undefined,
              disconnect: connected
                ? () => captionClient.disconnect()
                : undefined,
              connecting,
              failed: !connected && Boolean(error),
              message,
            }
          : undefined
      }
    />
  );
}

createRoot(document.getElementById("root")!).render(
  <>
    <ColorSchemeScript defaultColorScheme="auto" />
    <MantineProvider
      theme={theme}
      defaultColorScheme="auto"
      colorSchemeManager={localStorageColorSchemeManager({
        key: "mantine-color-scheme",
      })}
    >
      <Notifications />
      <BrowserApp />
    </MantineProvider>
  </>,
);
