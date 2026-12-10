import { Button, Text } from "@mantine/core";
import { useTranslation } from "react-i18next";

import { LanChildProfileFields } from "./lan-child-profile-fields";
import type { LanChildProfile } from "../../application/types";

export type LanCaptionClient = {
  profile: LanChildProfile;
  onProfileChange: (profile: LanChildProfile) => void;
  profileDisabled: boolean;
  showProfileCompatibilityHelp: boolean;
  connect?: () => void;
  disconnect?: () => void;
  connecting: boolean;
  message: string;
  failed: boolean;
  openConnection?: number;
};

export function LanConnectionPanel({ client }: { client: LanCaptionClient }) {
  const { t } = useTranslation();
  return (
    <>
      <LanChildProfileFields
        profile={client.profile}
        onChange={client.onProfileChange}
        disabled={client.profileDisabled}
      />
      {client.showProfileCompatibilityHelp && (
        <Text size="xs" c="dimmed">
          {t("lanConnection.profileCompatibility")}
        </Text>
      )}
      {(client.connect || client.disconnect) && (
        <Button
          variant="light"
          loading={client.connecting}
          onClick={client.disconnect ?? client.connect}
        >
          {t(
            client.disconnect
              ? "lanConnection.disconnect"
              : "lanConnection.connect",
          )}
        </Button>
      )}
      <Text
        size="sm"
        role={client.failed ? "alert" : "status"}
        c={client.failed ? "red" : "dimmed"}
      >
        {client.message}
      </Text>
    </>
  );
}
