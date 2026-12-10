import {
  Accordion,
  Button,
  Group,
  List,
  NumberInput,
  Paper,
  Select,
  SegmentedControl,
  Stack,
  Switch,
  Text,
} from "@mantine/core";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { TranslationMappingRows } from "./translation-mapping-rows";
import {
  localTranslationModelOptions,
  DEFAULT_LOCAL_TRANSLATION_MODEL,
} from "../../../application/config-state/mapping-options";
import type {
  LocalTranslationModel,
  NeoSendTiming,
  ParapperConfig,
  TranslationHttpListenerStatus,
} from "../../../application/types";
import { DisabledReasonTooltip, settingLabel } from "../../ui/display";

type TranslationSettingsProps = {
  config: ParapperConfig;
  runtimeLocked: boolean;
  yncPluginAvailable: boolean;
  android: boolean;
  localTranslationServerAvailable: boolean;
  onUpdateConfig: <K extends keyof ParapperConfig>(
    key: K,
    value: ParapperConfig[K],
  ) => void;
  onDownloadServerModel: (model: LocalTranslationModel) => Promise<boolean>;
  onGetTranslationServerStatus: () => Promise<TranslationHttpListenerStatus>;
  onGetLocalTranslationInstalled: (
    model: LocalTranslationModel,
  ) => Promise<boolean>;
  onStartTranslationServer: (
    port: number,
    model: LocalTranslationModel,
  ) => Promise<TranslationHttpListenerStatus>;
  onStopTranslationServer: () => Promise<TranslationHttpListenerStatus>;
};

const sendTimingOptions = (t: (key: string) => string) => [
  { value: "interim", label: t("options.neoSendTiming.interim") },
  { value: "final", label: t("options.neoSendTiming.final") },
];

export const TranslationSettings: React.FC<TranslationSettingsProps> = ({
  config,
  runtimeLocked,
  yncPluginAvailable,
  android,
  localTranslationServerAvailable,
  onUpdateConfig,
  onDownloadServerModel,
  onGetTranslationServerStatus,
  onGetLocalTranslationInstalled,
  onStartTranslationServer,
  onStopTranslationServer,
}) => {
  const { t } = useTranslation();
  const [translationListenerStatus, setTranslationListenerStatus] =
    useState<TranslationHttpListenerStatus>({
      state: "stopped",
      port: null,
      error: null,
    });
  const [translationListenerPending, setTranslationListenerPending] =
    useState(false);
  const [serverModelInstalled, setServerModelInstalled] = useState<
    boolean | null
  >(null);
  const [downloadingServerModel, setDownloadingServerModel] = useState(false);
  const translationListenerRunning = [
    "starting",
    "running",
    "stopping",
  ].includes(translationListenerStatus.state);
  const serverModelMissing = serverModelInstalled === false;

  useEffect(() => {
    if (!localTranslationServerAvailable) return;
    void onGetTranslationServerStatus().then(setTranslationListenerStatus);
  }, [localTranslationServerAvailable, onGetTranslationServerStatus]);

  useEffect(() => {
    let cancelled = false;
    if (!localTranslationServerAvailable) return;
    setServerModelInstalled(null);
    void onGetLocalTranslationInstalled(
      config.translation_local_server_model,
    ).then((installed) => {
      if (!cancelled) {
        setServerModelInstalled(installed);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [
    config.translation_local_server_model,
    localTranslationServerAvailable,
    onGetLocalTranslationInstalled,
  ]);

  const downloadServerModel = async () => {
    setDownloadingServerModel(true);
    try {
      const installed = await onDownloadServerModel(
        config.translation_local_server_model,
      );
      setServerModelInstalled(installed);
    } finally {
      setDownloadingServerModel(false);
    }
  };

  return (
    <Stack gap="sm">
      <DisabledReasonTooltip
        disabled={runtimeLocked}
        label={t("tooltip.runtimeLocked")}
      >
        <Switch
          label={settingLabel(
            t("translationSettings.enable.label"),
            t("translationSettings.enable.description"),
          )}
          checked={config.translation_enabled}
          disabled={runtimeLocked}
          onChange={(event) =>
            onUpdateConfig("translation_enabled", event.currentTarget.checked)
          }
        />
      </DisabledReasonTooltip>
      <SegmentedControl
        aria-label={t("translationSettings.sendTiming.label")}
        value={config.translation_send_timing}
        disabled={runtimeLocked}
        data={sendTimingOptions(t)}
        onChange={(value) =>
          onUpdateConfig("translation_send_timing", value as NeoSendTiming)
        }
      />
      <TranslationMappingRows
        mappings={config.translation_mappings}
        config={config}
        yncPluginAvailable={yncPluginAvailable}
        android={android}
        disabled={runtimeLocked}
        onChange={(translationMappings) =>
          onUpdateConfig("translation_mappings", translationMappings)
        }
      />
      {localTranslationServerAvailable ? (
        <Paper withBorder radius="md" p="md" style={{ order: -1 }}>
          <Stack gap="sm">
            <Text fw={600}>{t("translationSettings.localServer.title")}</Text>
            <Group grow align="end">
              <NumberInput
                label={t("translationSettings.localServer.port.label")}
                value={config.translation_local_server_port}
                min={1}
                max={65535}
                disabled={runtimeLocked || translationListenerRunning}
                onChange={(value) =>
                  onUpdateConfig(
                    "translation_local_server_port",
                    typeof value === "number" ? value : 18081,
                  )
                }
              />
              <Select
                label={t("translationSettings.localServer.model.label")}
                data={localTranslationModelOptions}
                value={config.translation_local_server_model}
                allowDeselect={false}
                disabled={
                  runtimeLocked ||
                  translationListenerRunning ||
                  downloadingServerModel
                }
                onChange={(value) =>
                  onUpdateConfig(
                    "translation_local_server_model",
                    (value ??
                      DEFAULT_LOCAL_TRANSLATION_MODEL) as LocalTranslationModel,
                  )
                }
              />
            </Group>
            <Group justify="space-between">
              <Text
                size="xs"
                c={
                  translationListenerStatus.state === "error" ? "red" : "dimmed"
                }
              >
                {translationListenerStatus.error ??
                  (serverModelMissing && !translationListenerRunning
                    ? t("translationSettings.localServer.status.modelMissing")
                    : t(
                        `translationSettings.localServer.status.${translationListenerStatus.state}`,
                        { port: translationListenerStatus.port },
                      ))}
              </Text>
              {serverModelMissing && !translationListenerRunning ? (
                <Button
                  variant="filled"
                  loading={downloadingServerModel}
                  disabled={runtimeLocked}
                  onClick={() => void downloadServerModel()}
                >
                  {t("translationSettings.localServer.downloadModel")}
                </Button>
              ) : (
                <Button
                  variant={translationListenerRunning ? "light" : "filled"}
                  loading={translationListenerPending}
                  disabled={
                    translationListenerStatus.state === "starting" ||
                    translationListenerStatus.state === "stopping"
                  }
                  onClick={() => {
                    setTranslationListenerPending(true);
                    const command = translationListenerRunning
                      ? onStopTranslationServer()
                      : onStartTranslationServer(
                          config.translation_local_server_port,
                          config.translation_local_server_model,
                        );
                    void command
                      .then(setTranslationListenerStatus)
                      .catch(() =>
                        onGetTranslationServerStatus().then(
                          setTranslationListenerStatus,
                        ),
                      )
                      .finally(() => setTranslationListenerPending(false));
                  }}
                >
                  {t(
                    translationListenerRunning
                      ? "translationSettings.localServer.stop"
                      : "translationSettings.localServer.start",
                  )}
                </Button>
              )}
            </Group>
            <Accordion variant="contained">
              <Accordion.Item value="ync-neo-setup">
                <Accordion.Control>
                  {t("translationSettings.localServer.setup.title")}
                </Accordion.Control>
                <Accordion.Panel>
                  <List size="sm" spacing="xs">
                    <List.Item>
                      {t("translationSettings.localServer.setup.engine")}
                    </List.Item>
                    <List.Item>
                      {t("translationSettings.localServer.setup.url", {
                        port: config.translation_local_server_port,
                      })}
                    </List.Item>
                    <List.Item>
                      {t("translationSettings.localServer.setup.postMode")}
                    </List.Item>
                    <List.Item>
                      {t("translationSettings.localServer.setup.model")}
                    </List.Item>
                    <List.Item>
                      {t("translationSettings.localServer.setup.avoidInputApi")}
                    </List.Item>
                  </List>
                </Accordion.Panel>
              </Accordion.Item>
            </Accordion>
          </Stack>
        </Paper>
      ) : null}
    </Stack>
  );
};
