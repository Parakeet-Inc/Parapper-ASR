import { en } from "../i18n/locales/en";

export type LanCaptionErrorCode = keyof typeof en.lanConnection.errors;

export class LanCaptionError extends Error {
  readonly code: LanCaptionErrorCode;

  constructor(code: LanCaptionErrorCode) {
    super(code);
    this.code = code;
  }
}

export function lanCaptionErrorCode(
  reason: unknown,
  fallback: LanCaptionErrorCode,
): LanCaptionErrorCode {
  if (reason instanceof LanCaptionError) return reason.code;
  if (
    typeof reason === "string" &&
    Object.hasOwn(en.lanConnection.errors, reason)
  ) {
    return reason as LanCaptionErrorCode;
  }
  return fallback;
}
