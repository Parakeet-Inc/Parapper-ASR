export const MIN_INPUT_GAIN_DB = -40;
export const MAX_INPUT_GAIN_DB = 20;

export const normalizeInputGainDb = (value: number) =>
  Number.isFinite(value)
    ? Math.min(MAX_INPUT_GAIN_DB, Math.max(MIN_INPUT_GAIN_DB, value))
    : 0;

export const inputGainDbToLinear = (value: number) => {
  const db = normalizeInputGainDb(value);
  return db === MIN_INPUT_GAIN_DB ? 0 : 10 ** (db / 20);
};

export const formatInputGainDb = (value: number, mutedLabel: string) => {
  const db = normalizeInputGainDb(value);
  if (db === MIN_INPUT_GAIN_DB) return mutedLabel;
  const rounded = Math.round(db * 100) / 100;
  if (rounded === 0) return "±0 dB";
  return (rounded > 0 ? "+" : "") + rounded + " dB";
};
