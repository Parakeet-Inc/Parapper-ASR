import { Slider, type SliderProps } from "@mantine/core";
import { useTranslation } from "react-i18next";

import {
  formatInputGainDb,
  MAX_INPUT_GAIN_DB,
  MIN_INPUT_GAIN_DB,
} from "../../application/config-state/input-gain";

type InputGainSliderProps = Pick<
  SliderProps,
  "aria-label" | "onChange" | "onChangeEnd" | "style" | "value"
>;

export function InputGainSlider(props: InputGainSliderProps) {
  const { t } = useTranslation();

  return (
    <Slider
      {...props}
      min={MIN_INPUT_GAIN_DB}
      max={MAX_INPUT_GAIN_DB}
      step={1}
      label={(db) => formatInputGainDb(db, t("sttProfiles.volumeMuted"))}
      marks={[{ value: 0 }]}
      styles={{
        markWrapper: { insetInlineStart: "calc(var(--mark-offset) - 1px)" },
        mark: {
          width: 2,
          border: 0,
          borderRadius: 0,
          backgroundColor: "var(--mantine-color-text)",
        },
      }}
    />
  );
}
