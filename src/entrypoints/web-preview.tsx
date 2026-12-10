import "@mantine/core/styles.css";
import "@mantine/notifications/styles.css";

import {
  ColorSchemeScript,
  localStorageColorSchemeManager,
  MantineProvider,
} from "@mantine/core";
import { Notifications } from "@mantine/notifications";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import "../i18n";
import { App } from "../app";
import { theme } from "../components/ui/theme";
import {
  createMemoryFrontendServices,
  memoryCapabilities,
} from "../platform/memory/frontend-services";

const services = createMemoryFrontendServices();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ColorSchemeScript defaultColorScheme="auto" />
    <MantineProvider
      theme={theme}
      defaultColorScheme="auto"
      colorSchemeManager={localStorageColorSchemeManager({
        key: "mantine-color-scheme",
      })}
    >
      <Notifications />
      <App services={services} capabilities={memoryCapabilities} />
    </MantineProvider>
  </StrictMode>,
);
