import { afterEach, expect, it, vi } from "vitest";

import { createVolumeUpdates } from "./volume-updates";

afterEach(() => {
  vi.useRealTimers();
});

it("coalesces drag changes at 100ms intervals and sends the final value once", () => {
  vi.useFakeTimers();
  const sent: Array<[number, number]> = [];
  vi.setSystemTime(0);
  const updates = createVolumeUpdates(100, (value) =>
    sent.push([Date.now(), value]),
  );
  updates.push(90);
  vi.advanceTimersByTime(40);
  updates.push(70);
  vi.advanceTimersByTime(59);
  expect(sent).toEqual([]);
  vi.advanceTimersByTime(1);
  expect(sent).toEqual([[100, 70]]);
  updates.push(50);
  updates.push(0);
  vi.advanceTimersByTime(100);
  expect(sent).toEqual([
    [100, 70],
    [200, 0],
  ]);
  updates.push(0);
  vi.advanceTimersByTime(500);
  expect(sent).toEqual([
    [100, 70],
    [200, 0],
  ]);
});

it("keeps profiles independent, skips a drag returning to its original value and cancels removed rows", () => {
  vi.useFakeTimers();
  const a = vi.fn();
  const b = vi.fn();
  const first = createVolumeUpdates(100, a);
  const second = createVolumeUpdates(80, b);
  first.push(40);
  first.push(100);
  second.push(20);
  vi.advanceTimersByTime(100);
  expect(a.mock.calls).toEqual([]);
  expect(b.mock.calls).toEqual([[20]]);
  second.push(50);
  second.cancel();
  vi.advanceTimersByTime(100);
  expect(b.mock.calls).toEqual([[20]]);
});
