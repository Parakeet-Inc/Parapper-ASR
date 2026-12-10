import { Alert, Button } from "@mantine/core";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { LanChildProfileFields } from "./lan-child-profile-fields";
import { useLanChildProfile } from "./use-lan-child-profile";
import type { FrontendServices } from "../../application/frontend-services";
import type { LanChildProfile } from "../../application/types";
import {
  lanCaptionErrorCode,
  type LanCaptionErrorCode,
} from "../../platform/lan-caption-errors";

export function LanCaptionSender({
  sender,
}: {
  sender: NonNullable<FrontendServices["lanCaptionSender"]>;
}) {
  const { t } = useTranslation();
  const [connected, setConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<LanCaptionErrorCode | null>(null);
  const [profileCompatibility, setProfileCompatibility] = useState(false);
  const [profile, setProfile] = useLanChildProfile();

  useEffect(() => {
    let active = true;
    let receivedEvent = false;
    const subscription = sender.subscribe((value) => {
      receivedEvent = true;
      if (active) setConnected(value);
    });
    void subscription
      .then(() => sender.connected())
      .then((value) => {
        if (active && !receivedEvent) setConnected(value);
      })
      .catch((reason) => {
        if (active) setError(lanCaptionErrorCode(reason, "statusFailed"));
      });
    return () => {
      active = false;
      void subscription.then(
        (unsubscribe) => unsubscribe(),
        () => {},
      );
    };
  }, [sender]);

  async function toggle() {
    setBusy(true);
    setError(null);
    setProfileCompatibility(false);
    try {
      if (connected) await sender.disconnect();
      else {
        await sender.scanAndConnect(
          profile.name.trim(),
          profile.color,
          t("lanConnection.scanPrompt"),
        );
      }
    } catch (reason) {
      setError(
        lanCaptionErrorCode(
          reason,
          connected ? "disconnectFailed" : "connectFailed",
        ),
      );
    } finally {
      setBusy(false);
    }
  }

  function updateProfile(next: LanChildProfile) {
    setProfile(next);
    if (connected) {
      void sender.updateProfile({ ...next, name: next.name.trim() }).then(
        (supported) => setProfileCompatibility(!supported),
        (reason) =>
          setError(lanCaptionErrorCode(reason, "profileUpdateFailed")),
      );
    }
  }

  return (
    <>
      <LanChildProfileFields
        profile={profile}
        onChange={updateProfile}
        disabled={busy}
      />
      {connected && profileCompatibility && (
        <Alert>{t("lanConnection.profileCompatibility")}</Alert>
      )}
      <Button
        fullWidth
        variant="light"
        loading={busy}
        onClick={() => void toggle()}
      >
        {t(connected ? "lanConnection.disconnect" : "lanConnection.connect")}
      </Button>
      {error && <Alert color="red">{t(`lanConnection.errors.${error}`)}</Alert>}
    </>
  );
}
