import {
  Alert,
  Button,
  Group,
  Modal,
  SegmentedControl,
  Stack,
  Text,
  TextInput,
} from "@mantine/core";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import type { FrontendServices } from "../../application/frontend-services";
import {
  lanCaptionErrorCode,
  type LanCaptionErrorCode,
} from "../../platform/lan-caption-errors";

type Receiver = NonNullable<FrontendServices["lanCaptionReceiver"]>;
const DEFAULT_BROWSER_URL =
  "https://parakeet-inc-parapper-browser.static.hf.space/index.html";

export function LanCaptionReceiver({
  receiver,
  profileId,
  enabled,
  waitForConfigSave,
}: {
  receiver: Receiver;
  profileId: string;
  enabled: boolean;
  waitForConfigSave: () => Promise<void>;
}) {
  const { t } = useTranslation();
  const [opened, setOpened] = useState(false);
  const [mode, setMode] = useState("native");
  const [browserUrl, setBrowserUrl] = useState(
    import.meta.env.VITE_PARAPPER_BROWSER_URL?.trim() || DEFAULT_BROWSER_URL,
  );
  const [bindIp, setBindIp] = useState("");
  const [offer, setOffer] = useState<Awaited<
    ReturnType<Receiver["start"]>
  > | null>(null);
  const [connected, setConnected] = useState(false);
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<LanCaptionErrorCode | null>(null);
  useEffect(() => {
    let disposed = false;
    let receivedEvent = false;
    const subscription = receiver.subscribe((state) => {
      if (disposed || state.profile_id !== profileId) return;
      receivedEvent = true;
      setConnected(state.connected);
      setRunning(state.running);
      if (!state.running) setOffer(null);
    });
    void subscription
      .then(() => receiver.status(profileId))
      .then((state) => {
        if (disposed || receivedEvent) return;
        setConnected(state.connected);
        setRunning(state.running);
      })
      .catch((reason) => {
        if (!disposed) setError(lanCaptionErrorCode(reason, "statusFailed"));
      });
    return () => {
      disposed = true;
      void subscription.then(
        (unsubscribe) => unsubscribe(),
        () => {},
      );
    };
  }, [receiver, profileId]);

  useEffect(() => {
    if (!offer) return;
    const timeout = setTimeout(() => setOffer(null), offer.valid_for_ms);
    return () => clearTimeout(timeout);
  }, [offer]);

  async function start() {
    setBusy(true);
    setError(null);
    try {
      await waitForConfigSave();
      setOffer(
        await receiver.start(
          profileId,
          bindIp,
          mode === "native" ? null : browserUrl.trim(),
        ),
      );
      setRunning(true);
    } catch (reason) {
      setError(lanCaptionErrorCode(reason, "receiverStartFailed"));
    } finally {
      setBusy(false);
    }
  }

  async function stop() {
    setBusy(true);
    setError(null);
    try {
      await receiver.stop(profileId);
      setConnected(false);
      setRunning(false);
      setOffer(null);
    } catch (reason) {
      setError(lanCaptionErrorCode(reason, "disconnectFailed"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Button
        variant="light"
        disabled={!enabled && !running}
        onClick={() => setOpened(true)}
      >
        {t(
          connected
            ? "lanConnection.pairingConnected"
            : "lanConnection.pairing",
        )}
      </Button>
      <Modal
        opened={opened}
        onClose={() => setOpened(false)}
        title={t("lanConnection.receiveTitle")}
        closeButtonProps={{ "aria-label": t("lanConnection.closePairing") }}
      >
        <Stack>
          <Text size="sm">{t("lanConnection.receiveHelp")}</Text>
          <SegmentedControl
            aria-label={t("lanConnection.childType")}
            data={[
              { value: "native", label: t("lanConnection.androidApp") },
              { value: "browser", label: t("lanConnection.browser") },
            ]}
            value={mode}
            onChange={setMode}
            disabled={busy || !!offer}
          />
          {mode === "browser" && (
            <TextInput
              label={t("lanConnection.browserUrl")}
              value={browserUrl}
              placeholder="https://…"
              disabled={busy || !!offer}
              onChange={(event) => setBrowserUrl(event.currentTarget.value)}
            />
          )}
          <TextInput
            label={t("lanConnection.bindIp")}
            placeholder={t("lanConnection.automaticAddress")}
            value={bindIp}
            disabled={running || busy}
            onChange={(event) => setBindIp(event.currentTarget.value)}
          />
          {error && (
            <Alert color="red">{t(`lanConnection.errors.${error}`)}</Alert>
          )}
          {offer && (
            <>
              <Text size="sm">
                {t(
                  mode === "native"
                    ? "lanConnection.scanFromAndroid"
                    : "lanConnection.scanFromBrowser",
                )}{" "}
                {t("lanConnection.qrValidity", {
                  count: Math.ceil(offer.valid_for_ms / 60_000),
                })}
              </Text>
              <svg
                role="img"
                aria-label={t("lanConnection.qrLabel")}
                width={240}
                height={240}
                viewBox={`0 0 ${offer.qr_size} ${offer.qr_size}`}
                shapeRendering="crispEdges"
              >
                <rect
                  width={offer.qr_size}
                  height={offer.qr_size}
                  fill="white"
                />
                <path d={offer.qr_path} fill="black" />
              </svg>
              <Text size="xs" c="dimmed">
                {offer.address}
              </Text>
            </>
          )}
          {running && (
            <Text size="sm">
              {t(
                connected
                  ? "lanConnection.childConnected"
                  : "lanConnection.waiting",
              )}
            </Text>
          )}
          <Group>
            {running && (
              <Button
                onClick={() => void stop()}
                loading={busy}
                variant="default"
              >
                {t("lanConnection.stopReceiving")}
              </Button>
            )}
            {!offer && (
              <Button
                onClick={() => void start()}
                loading={busy}
                disabled={
                  !enabled || (mode === "browser" && !browserUrl.trim())
                }
              >
                {t(
                  running ? "lanConnection.reissueQr" : "lanConnection.showQr",
                )}
              </Button>
            )}
          </Group>
        </Stack>
      </Modal>
    </>
  );
}
