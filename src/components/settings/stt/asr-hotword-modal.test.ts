import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, expect, it, vi } from "vitest";

import { AsrHotwordModal } from "./asr-hotword-modal";

// Exercise the modal's real input/save handlers. Only rendering and React's
// storage are substituted; NumberInput's documented number|string events are replayed.
const harness = vi.hoisted(() => ({
  surface: {} as {
    value: string;
    error?: unknown;
    onChange: (event: { currentTarget: { value: string } }) => void;
  },
  reading: {} as {
    value: string;
    error?: unknown;
    onChange: (event: { currentTarget: { value: string } }) => void;
  },
  slots: [] as unknown[],
  cursor: 0,
  opened: false,
  score: {} as {
    value: number | string;
    error?: unknown;
    clampBehavior?: string;
    onChange: (value: number | string) => void;
  },
  save: {} as { disabled: boolean; onClick: () => void },
}));
vi.mock("react", async () => {
  const actual = await vi.importActual<typeof import("react")>("react");
  return {
    ...actual,
    useState: (initial: unknown) => {
      const index = harness.cursor++;
      if (!(index in harness.slots)) harness.slots[index] = initial;
      return [
        harness.slots[index],
        (next: unknown) => {
          harness.slots[index] =
            typeof next === "function" ? next(harness.slots[index]) : next;
        },
      ];
    },
    useEffect: (effect: () => void) => {
      if (!harness.opened) {
        harness.opened = true;
        effect();
      }
    },
  };
});
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));
vi.mock("~icons/material-symbols/add", () => ({ default: () => null }));
vi.mock("~icons/material-symbols/auto-fix-high", () => ({
  default: () => null,
}));
vi.mock("~icons/material-symbols/delete", () => ({ default: () => null }));
vi.mock("@mantine/core", () => {
  const container = ({ children }: { children?: ReactNode }) =>
    children ?? null;
  return {
    ActionIcon: container,
    Divider: container,
    Group: container,
    Modal: container,
    Stack: container,
    Text: container,
    Textarea: (props: typeof harness.reading) => {
      harness.reading = props;
      return null;
    },
    TextInput: (props: typeof harness.surface) => {
      harness.surface = props;
      return null;
    },
    Tooltip: container,
    Table: Object.assign(container, {
      ScrollContainer: container,
      Thead: container,
      Tbody: container,
      Tr: container,
      Th: container,
      Td: container,
    }),
    NumberInput: (props: typeof harness.score) => {
      harness.score = props;
      return null;
    },
    Button: (props: typeof harness.save & { children?: ReactNode }) => {
      if (props.children === "settings.hotwords.save") harness.save = props;
      return null;
    },
  };
});

beforeEach(() => {
  harness.slots = [];
  harness.cursor = 0;
  harness.opened = false;
});

it("keeps decimal input intact and warns about zero only when saving", () => {
  const onSave = vi.fn();
  const hotwords = [
    { surface: "小春音アミ", readings: ["こはるねあみ"], score: null },
  ];
  const render = () => {
    harness.cursor = 0;
    renderToStaticMarkup(
      createElement(AsrHotwordModal, {
        opened: true,
        hotwords,
        disabled: false,
        onClose: vi.fn(),
        onSave,
        onSuggestReadings: async () => [],
      }),
    );
  };
  render();
  render();
  harness.score.onChange(0);
  render();
  expect(harness.score.value).toBe(0);
  expect(harness.score.error).toBeUndefined();
  expect(harness.save.disabled).toBe(false);
  harness.save.onClick();
  render();
  expect(onSave).not.toHaveBeenCalled();
  expect(harness.score.error).toBe("settings.hotwords.invalidScore");
  for (const value of ["0.", "0.0", 0.05]) {
    harness.score.onChange(value);
    render();
    expect(harness.score.value).toBe(value);
    expect(harness.score.error).toBeUndefined();
  }
  expect(harness.score.clampBehavior).toBe("none");
  harness.save.onClick();
  expect(onSave.mock.calls).toEqual([[[{ ...hotwords[0], score: 0.05 }]]]);
  harness.score.onChange(".");
  render();
  expect(harness.score.error).toBeUndefined();
  harness.save.onClick();
  render();
  expect(harness.score.error).toBe("settings.hotwords.invalidScore");
  expect(onSave).toHaveBeenCalledTimes(1);
  harness.score.onChange("");
  render();
  harness.save.onClick();
  expect(onSave.mock.calls[1]).toEqual([hotwords]);
});

it.each([
  { field: "surface" as const, value: "", warning: "surfaceRequired" },
  { field: "surface" as const, value: "小春音", warning: "duplicateSurface" },
  { field: "surface" as const, value: "こはるね", warning: "pathCollision" },
  { field: "reading" as const, value: "こはるね", warning: "duplicateReading" },
])(
  "checks $warning only on save and clears it when editing resumes",
  ({ field, value, warning }) => {
    const hotwords = [
      { surface: "小春音", readings: ["こはるね"], score: 10 },
      { surface: "小春音アミ", readings: ["こはるねあみ"], score: 100 },
    ];
    const onSave = vi.fn();
    const render = () => {
      harness.cursor = 0;
      renderToStaticMarkup(
        createElement(AsrHotwordModal, {
          opened: true,
          hotwords,
          disabled: false,
          onClose: vi.fn(),
          onSave,
          onSuggestReadings: async () => [],
        }),
      );
    };
    render();
    render();
    const original = harness[field].value;
    harness[field].onChange({ currentTarget: { value } });
    render();
    expect(harness[field].value).toBe(value);
    expect(harness[field].error).toBeUndefined();
    expect(harness.save.disabled).toBe(false);
    harness.save.onClick();
    render();
    expect(onSave).not.toHaveBeenCalled();
    expect(harness[field].error).toBe(`settings.hotwords.${warning}`);
    harness[field].onChange({ currentTarget: { value: original } });
    render();
    expect(harness[field].error).toBeUndefined();
    harness.save.onClick();
    expect(onSave.mock.calls).toEqual([[hotwords]]);
  },
);
