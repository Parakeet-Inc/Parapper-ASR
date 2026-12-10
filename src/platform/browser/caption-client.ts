import { CaptionConnection, parseCaptionOffer } from "./lan-captions";
import type { CaptionOffer } from "./lan-captions";
import type {
  LanChildProfile,
  RecognizedTextEvent,
} from "../../application/types";
import { lanCaptionErrorCode } from "../lan-caption-errors";
import type { LanCaptionErrorCode } from "../lan-caption-errors";

type SavedOffer = { fragment: string; expiresAt: number };
type ConnectionAttempt = {
  cancellation: AbortController;
  fragment?: string;
  connection?: CaptionConnection;
};

export type CaptionClientState = {
  offer: CaptionOffer | null;
  openConnection: number;
  connection: "disconnected" | "connecting" | "connected";
  supportsProfileUpdates: boolean;
  error: LanCaptionErrorCode | null;
};

export const initialCaptionClientState: CaptionClientState = {
  offer: null,
  openConnection: 0,
  connection: "disconnected",
  supportsProfileUpdates: false,
  error: null,
};

function saveOffer(offer: SavedOffer | null, stripHash = false) {
  history.replaceState(
    { ...history.state, parapperCaptionOffer: offer },
    "",
    stripHash ? location.pathname + location.search : undefined,
  );
}

function savedOffer(): SavedOffer | undefined {
  return history.state?.parapperCaptionOffer as SavedOffer | undefined;
}

function hasPairingFragment(fragment: string) {
  return (
    Boolean(fragment) &&
    new URLSearchParams(fragment.slice(1)).has("parapper-lan")
  );
}

export class CaptionClient {
  private state = initialCaptionClientState;
  private active?: ConnectionAttempt;
  private expiryTimer?: number;
  private readonly onChange: (state: CaptionClientState) => void;
  private profile: LanChildProfile;

  constructor(
    onChange: (state: CaptionClientState) => void,
    profile: LanChildProfile,
  ) {
    this.onChange = onChange;
    this.profile = profile;
  }

  start(openSettings: boolean) {
    const openNewOffer = () => this.readOffer(true);
    const openScannedOffer = () => {
      if (hasPairingFragment(location.hash)) openNewOffer();
    };
    const close = () => this.disconnect();
    window.addEventListener("hashchange", openScannedOffer);
    window.addEventListener("popstate", openNewOffer);
    window.addEventListener("pagehide", close);
    this.readOffer(openSettings);
    return () => {
      window.clearTimeout(this.expiryTimer);
      window.removeEventListener("hashchange", openScannedOffer);
      window.removeEventListener("popstate", openNewOffer);
      window.removeEventListener("pagehide", close);
      close();
    };
  }

  private readOffer(openSettings: boolean) {
    const fragment = location.hash;
    this.disconnectForPendingOffer();
    const saved = savedOffer();
    try {
      const fresh = parseCaptionOffer(
        fragment,
        saved?.fragment === fragment ? saved.expiresAt : undefined,
      );
      const next =
        fresh ?? (saved && parseCaptionOffer(saved.fragment, saved.expiresAt));
      if (!next) {
        window.clearTimeout(this.expiryTimer);
        this.disconnect();
        if (this.state.offer || this.state.error) {
          this.update({ offer: null, error: null });
        }
        return;
      }
      if (fresh) saveOffer({ fragment, expiresAt: fresh.expiresAt }, true);
      window.clearTimeout(this.expiryTimer);
      const remaining = next.expiresAt - Date.now();
      if (remaining <= 0) {
        this.rejectOffer("expiredQr", openSettings);
        return;
      }
      this.expiryTimer = window.setTimeout(
        () => this.rejectOffer("expiredQr"),
        remaining,
      );
      this.update({
        offer: next,
        error: null,
        openConnection: this.state.openConnection + Number(openSettings),
      });
      // The actual QR navigation starts one connection attempt. Restored
      // history remains usable for manual retry without reconnecting on reload.
      if (fresh) void this.connect();
    } catch (reason) {
      window.clearTimeout(this.expiryTimer);
      this.rejectOffer(
        lanCaptionErrorCode(reason, "invalidQr"),
        openSettings,
        hasPairingFragment(fragment),
      );
    }
  }

  private rejectOffer(
    error: LanCaptionErrorCode,
    openSettings = false,
    stripHash = false,
  ) {
    saveOffer(null, stripHash);
    this.update({
      offer: null,
      error,
      openConnection: this.state.openConnection + Number(openSettings),
    });
  }

  async connect() {
    if (this.disconnectForPendingOffer() || this.active) return;
    const { offer } = this.state;
    if (!offer) return;
    if (offer.expiresAt <= Date.now()) {
      this.update({ error: "expiredQr" });
      return;
    }
    const attempt: ConnectionAttempt = {
      cancellation: new AbortController(),
      fragment: savedOffer()?.fragment,
    };
    this.active = attempt;
    this.update({ connection: "connecting", error: null });
    try {
      const connection = await CaptionConnection.connect(
        offer,
        () => {
          if (this.active === attempt) this.disconnect();
        },
        attempt.cancellation.signal,
      );
      // A QR may have been opened while this handshake was in flight.
      if (this.disconnectForPendingOffer() || this.active !== attempt) {
        connection.close();
        return;
      }
      attempt.connection = connection;
      connection.updateProfile(this.profile);
      this.update({
        connection: "connected",
        supportsProfileUpdates: offer.supportsProfileUpdates,
      });
    } catch (reason) {
      if (this.active !== attempt) return;
      this.active = undefined;
      this.update({
        connection: "disconnected",
        error: lanCaptionErrorCode(reason, "connectFailed"),
      });
    }
  }

  updateProfile(profile: LanChildProfile) {
    this.profile = profile;
    if (this.disconnectForPendingOffer()) return;
    this.active?.connection?.updateProfile(profile);
  }

  disconnect() {
    const active = this.active;
    if (!active) return;
    this.active = undefined;
    active.cancellation.abort();
    active.connection?.close();
    this.update({ connection: "disconnected", supportsProfileUpdates: false });
  }

  send(caption: RecognizedTextEvent) {
    // The URL can already contain a new QR before hashchange is dispatched.
    if (this.disconnectForPendingOffer()) return;
    this.active?.connection?.send(caption);
  }

  private disconnectForPendingOffer() {
    const pendingScan = hasPairingFragment(location.hash);
    const restoredFragment = savedOffer()?.fragment;
    const changedHistory =
      this.active?.fragment &&
      restoredFragment &&
      this.active.fragment !== restoredFragment;
    if (!pendingScan && !changedHistory) {
      return false;
    }
    this.disconnect();
    return true;
  }

  private update(patch: Partial<CaptionClientState>) {
    this.state = { ...this.state, ...patch };
    this.onChange(this.state);
  }
}
