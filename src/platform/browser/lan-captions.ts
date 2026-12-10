import { recognitionSourceRowId } from "../../application/app-state/recognition-source";
import type {
  LanChildProfile,
  RecognizedTextEvent,
} from "../../application/types";
import { LanCaptionError } from "../lan-caption-errors";

export type CaptionOffer = {
  address: string;
  token: string;
  pin: Uint8Array<ArrayBuffer>;
  expiresAt: number;
  supportsChildProfile: boolean;
  supportsProfileUpdates: boolean;
  supportsRecognitionMetadata: boolean;
};

const OFFER_TTL_MS = 5 * 60_000;

export function parseCaptionOffer(
  fragment: string,
  limit = Date.now() + OFFER_TTL_MS,
): CaptionOffer | null {
  const params = new URLSearchParams(fragment.replace(/^#/, ""));
  if (!params.has("parapper-lan")) return null;
  const address = params.get("pc") ?? "";
  const token = params.get("token") ?? "";
  const pin = params.get("pin") ?? "";
  const expires = params.get("expires");
  const expiresAt = expires === null ? limit : Number(expires);
  const [host, port, extra] = address.split(":");
  const octets = host.split(".").map(Number);
  const [first, second] = octets;
  if (
    params.get("parapper-lan") !== "1" ||
    extra !== undefined ||
    !/^\d{1,3}(?:\.\d{1,3}){3}$/.test(host) ||
    octets.some((value) => value > 255) ||
    !(
      first === 10 ||
      first === 127 ||
      (first === 172 && second >= 16 && second <= 31) ||
      (first === 192 && second === 168) ||
      (first === 169 && second === 254)
    ) ||
    !/^\d{1,5}$/.test(port ?? "") ||
    Number(port) < 1 ||
    Number(port) > 65535 ||
    !/^[a-f0-9]{32}$/.test(token) ||
    !/^[a-f\d]{2}(?::[a-f\d]{2}){31}$/i.test(pin) ||
    (expires !== null && !/^\d+$/.test(expires)) ||
    !Number.isSafeInteger(expiresAt) ||
    expiresAt <= 0
  ) {
    throw new LanCaptionError("invalidQr");
  }
  return {
    address: `${octets.join(".")}:${Number(port)}`,
    token,
    pin: Uint8Array.from(pin.split(":"), (value) => Number.parseInt(value, 16)),
    expiresAt: Math.min(expiresAt, limit),
    supportsChildProfile: params.get("child-profile") === "1",
    supportsProfileUpdates: params.get("live-child-profile") === "1",
    supportsRecognitionMetadata: params.get("recognition-metadata") === "1",
  };
}

export class CaptionConnection {
  private turn = 0;
  private sequence = 0;
  private lastTurn = "";
  private pending = 0;
  private closed = false;
  private readonly encode = new TextEncoder();
  private readonly transport: WebTransport;
  private readonly writer: WritableStreamDefaultWriter<Uint8Array>;
  private profile?: LanChildProfile;
  private readonly offer: CaptionOffer;
  private readonly onClose: () => void;

  private constructor(
    transport: WebTransport,
    writer: WritableStreamDefaultWriter<Uint8Array>,
    offer: CaptionOffer,
    onClose: () => void,
  ) {
    this.transport = transport;
    this.writer = writer;
    this.offer = offer;
    this.onClose = onClose;
    void transport.closed.then(
      () => this.close(),
      () => this.close(),
    );
  }

  static async connect(
    offer: CaptionOffer,
    onClose: () => void,
    signal?: AbortSignal,
  ) {
    signal?.throwIfAborted();
    if (typeof WebTransport === "undefined") {
      throw new LanCaptionError("unsupportedWebTransport");
    }
    const transport = new WebTransport(
      `https://${offer.address}/captions/${offer.token}`,
      { serverCertificateHashes: [{ algorithm: "sha-256", value: offer.pin }] },
    );
    const closed = transport.closed.then(() => {
      throw new LanCaptionError("connectFailed");
    });
    let cancel: (() => void) | undefined;
    const canceled = new Promise<never>((_, reject) => {
      cancel = () => {
        reject(signal?.reason);
        transport.close();
      };
      signal?.addEventListener("abort", cancel, { once: true });
    });
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const writer = await Promise.race([
        transport.ready.then(async () =>
          (await transport.createUnidirectionalStream()).getWriter(),
        ),
        new Promise<never>((_, reject) => {
          timer = setTimeout(
            () => reject(new LanCaptionError("connectTimeout")),
            20_000,
          );
        }),
        closed,
        canceled,
      ]);
      signal?.throwIfAborted();
      return new CaptionConnection(transport, writer, offer, onClose);
    } catch (error) {
      if (!signal?.aborted) transport.close();
      if (error instanceof LanCaptionError) throw error;
      throw new LanCaptionError("connectFailed");
    } finally {
      if (cancel) signal?.removeEventListener("abort", cancel);
      clearTimeout(timer);
    }
  }

  updateProfile(profile: LanChildProfile) {
    const name = profile.name.trim();
    if (this.profile?.name === name && this.profile.color === profile.color) {
      return;
    }
    this.profile = { name, color: profile.color };
    if (this.offer.supportsProfileUpdates) {
      this.write({ profile: this.profile });
    }
  }

  send(event: RecognizedTextEvent) {
    if (this.closed) return;
    const turn = recognitionSourceRowId(event.source);
    if (turn !== this.lastTurn) {
      this.lastTurn = turn;
      this.turn += 1;
    }
    const sequence = ++this.sequence;
    this.write({
      turn_id: this.turn,
      sequence,
      is_final: event.is_final,
      text: event.text,
      profile:
        sequence === 1 &&
        this.offer.supportsChildProfile &&
        !this.offer.supportsProfileUpdates
          ? this.profile
          : undefined,
      recognition: this.offer.supportsRecognitionMetadata
        ? {
            model_config: {
              model: event.source_asr_model,
              params: event.source_asr_latency_ms
                ? { latency_ms: event.source_asr_latency_ms }
                : undefined,
            },
            source_language: event.source_language,
            detected_language: event.detected_language,
          }
        : undefined,
    });
  }

  private write(message: object) {
    if (this.closed) return;
    const line = this.encode.encode(JSON.stringify(message) + "\n");
    if (this.pending >= 128 || line.byteLength > 32 * 1024) {
      this.close();
      return;
    }
    this.pending += 1;
    // WritableStream serializes writes on one ordered stream, including the final.
    void this.writer
      .write(line)
      .catch(() => this.close())
      .finally(() => {
        this.pending -= 1;
      });
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    void this.writer.abort().catch(() => {});
    this.transport.close();
    this.onClose();
  }
}
