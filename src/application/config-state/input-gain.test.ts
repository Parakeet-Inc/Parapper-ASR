import { expect, it } from "vitest";

import { formatInputGainDb, inputGainDbToLinear } from "./input-gain";

it.each([
  [-50, "Muted", 0],
  [-40, "Muted", 0],
  [-39, "-39 dB", 10 ** (-39 / 20)],
  [0, "±0 dB", 1],
  [20, "+20 dB", 10],
  [30, "+20 dB", 10],
])(
  "applies %s dB consistently in the UI and browser capture",
  (db, label, gain) => {
    expect(formatInputGainDb(db, "Muted")).toBe(label);
    expect(inputGainDbToLinear(db)).toBeCloseTo(gain);
  },
);
