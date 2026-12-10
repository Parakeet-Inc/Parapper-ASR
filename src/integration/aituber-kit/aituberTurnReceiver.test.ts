import { describe, expect, it } from "vitest";

import { createParapperTurnReceiver } from "../../../documents/developer/example/aituber-kit/useParapperSpeechRecognition";

const turnMessage = (
  type: string,
  turn_id = 1,
  text = "draft",
  turn_session_id = 7,
) => ({
  type,
  turn_id,
  text,
  turn_session_id,
});

describe.each(["turn.final", "turn.cancelled"])(
  "AITuberKit WebSocket turn receiver: %s",
  (terminalType) => {
    it("closes a draft without text and accepts the next turn without reviving late results", () => {
      const receiver = createParapperTurnReceiver();
      const updates = [
        turnMessage("turn.partial"),
        turnMessage(terminalType, 1, ""),
        turnMessage("turn.partial", 1, "late draft"),
        turnMessage("turn.final", 1, "late final"),
        turnMessage(terminalType, 1, ""),
        turnMessage("turn.partial", 2, "next draft"),
        turnMessage("turn.final", 2, " next final "),
        turnMessage("turn.final", 2, "duplicate final"),
      ].map((message) => receiver.receive(message));
      expect(updates).toEqual([
        { displayText: "draft" },
        { displayText: "" },
        {},
        {},
        {},
        { displayText: "next draft" },
        { displayText: "next final", finalText: "next final" },
        {},
      ]);
    });

    it.each(["another turn", "another session", "manual input"])(
      "empty terminal preserves %s displayed after the draft",
      (owner) => {
        const receiver = createParapperTurnReceiver();
        receiver.receive(turnMessage("turn.partial"));
        if (owner === "manual input") receiver.releaseDisplay();
        else
          receiver.receive(
            turnMessage(
              "turn.partial",
              owner === "another turn" ? 2 : 1,
              "new draft",
              owner === "another session" ? 8 : 7,
            ),
          );
        expect(receiver.receive(turnMessage(terminalType, 1, ""))).toEqual({});
        expect(
          receiver.receive(turnMessage("turn.final", 1, "cancelled final")),
        ).toEqual({});
      },
    );

    it("keeps a confirmed turn immutable while allowing another session and a reset connection", () => {
      const receiver = createParapperTurnReceiver();
      expect(
        receiver.receive(turnMessage("turn.final", 1, "confirmed")),
      ).toEqual({ displayText: "confirmed", finalText: "confirmed" });
      for (const type of ["turn.partial", "turn.cancelled", "turn.final"]) {
        expect(receiver.receive(turnMessage(type))).toEqual({});
      }
      expect(
        receiver.receive(turnMessage("turn.final", 1, "new session", 8)),
      ).toEqual({ displayText: "new session", finalText: "new session" });
      receiver.reset();
      expect(receiver.receive(turnMessage("turn.partial"))).toEqual({
        displayText: "draft",
      });
      expect(receiver.receive(turnMessage(terminalType, 1, ""))).toEqual({
        displayText: "",
      });
    });
  },
);
