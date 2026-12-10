import { expect, it } from "vitest";

import {
  recognitionLanguageOptions,
  translationLanguageOptions,
} from "./mapping-options";
import { modelContracts } from "../../lib/model-contracts.generated";

it("shows English and Japanese first, with readable names and stable language codes", () => {
  const preferred = [
    { value: "en", label: "English" },
    { value: "ja", label: "Japanese" },
  ];
  expect(translationLanguageOptions).toEqual(preferred);
  expect(recognitionLanguageOptions.slice(0, 2)).toEqual(preferred);
  expect(recognitionLanguageOptions).toContainEqual({
    value: "de",
    label: "German",
  });
  expect(recognitionLanguageOptions.map(({ value }) => value).sort()).toEqual(
    [...modelContracts.asrLanguageCodes].sort(),
  );
});
