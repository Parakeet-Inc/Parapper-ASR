import { describe, expect, it } from "vitest";

import {
  applyConnectionAvailability,
  applyInputLevel,
  applyRecognitionStatus,
  applyVadState,
  initialRuntimeState,
} from "./reducer";

describe("application runtime reducer", () => {
  it("derives running state from the backend status and preserves unrelated diagnostics", () => {
    const withWarning = {
      ...initialRuntimeState,
      asrWarning: "model warning",
    };

    expect(applyRecognitionStatus(withWarning, "listening")).toEqual({
      ...withWarning,
      status: "listening",
      running: true,
      starting: false,
    });
    expect(applyRecognitionStatus(withWarning, "stopped")).toEqual({
      ...withWarning,
      status: "stopped",
      running: false,
      starting: false,
    });
  });

  it("updates only the connection target reported by the platform", () => {
    const unavailable = applyConnectionAvailability(
      initialRuntimeState,
      "neo",
      false,
    );

    expect(unavailable.neoNotFound).toBe(true);
    expect(unavailable.vrcNotFound).toBe(false);
    expect(
      applyConnectionAvailability(unavailable, "vrchat", false),
    ).toMatchObject({ neoNotFound: true, vrcNotFound: true });
  });

  it("clamps invalid negative input levels without changing runtime status", () => {
    expect(applyInputLevel(initialRuntimeState, -1, 0.25)).toMatchObject({
      status: "idle",
      inputLevelBeforeGain: 0,
      inputLevel: 0.25,
    });
  });

  it("retains source-scoped input levels while preserving the legacy global level", () => {
    const updated = applyInputLevel(initialRuntimeState, 0.4, 0.8, "profile-a");

    expect(updated.inputLevelsBySource).toEqual({
      "profile-a": { inputLevel: 0.8, inputLevelBeforeGain: 0.4 },
    });
    expect(updated.inputLevel).toBe(0.8);
    expect(updated.inputLevelBeforeGain).toBe(0.4);
  });

  it("keeps the global fallback when a legacy input-level event has no source", () => {
    const updated = applyInputLevel(initialRuntimeState, 0.2, 0.3);

    expect(updated.inputLevelsBySource).toEqual({});
    expect(updated.inputLevel).toBe(0.3);
    expect(updated.inputLevelBeforeGain).toBe(0.2);
  });

  it("clears source-scoped levels when a new recognition session starts", () => {
    const withLevel = applyInputLevel(
      initialRuntimeState,
      0.4,
      0.8,
      "profile-a",
    );

    expect(
      applyRecognitionStatus(withLevel, "waiting_for_client"),
    ).toMatchObject({
      inputLevel: 0,
      inputLevelBeforeGain: 0,
      inputLevelsBySource: {},
    });
  });
});

describe("VAD badge across profiles", () => {
  it.each([
    ["profile-a", "profile-b"],
    ["profile-b", "profile-a"],
  ])(
    "stays on while %s speaks even when %s repeatedly reports silence",
    (speaker, other) => {
      // VAD producers emit one update per processed frame; their updates interleave.
      const frames = [
        [speaker, "speech", 0.8, "speech"],
        [other, "silence", 0.1, "speech"],
        [other, "silence", 0.2, "speech"],
        [other, "speech", 0.9, "speech"],
        [speaker, "silence", 0.1, "speech"],
        [other, "silence", 0.2, "silence"],
      ] as const;
      let runtime = initialRuntimeState;
      for (const [source_id, state, probability, expected] of frames) {
        runtime = applyVadState(runtime, { source_id, state, probability });
        expect(runtime.vadState?.state).toBe(expected);
      }
    },
  );

  it.each(["idle", "waiting_for_client", "stopped", "error"] as const)(
    "clears stale speech on %s before another profile starts",
    (status) => {
      const speaking = applyVadState(initialRuntimeState, {
        source_id: "old-profile",
        state: "speech",
        probability: 0.9,
      });
      const reset = applyRecognitionStatus(speaking, status);
      expect(reset.vadState).toBeNull();
      const next = applyVadState(applyRecognitionStatus(reset, "listening"), {
        source_id: "new-profile",
        state: "silence",
        probability: 0.1,
      });
      expect(next.vadState?.state).toBe("silence");
    },
  );

  it("continues to update speech and silence for legacy events without a source", () => {
    const speech = applyVadState(initialRuntimeState, {
      state: "speech",
      probability: 0.9,
    });
    expect(speech.vadState?.state).toBe("speech");
    expect(
      applyVadState(speech, { state: "silence", probability: 0.1 }).vadState
        ?.state,
    ).toBe("silence");
  });
});
