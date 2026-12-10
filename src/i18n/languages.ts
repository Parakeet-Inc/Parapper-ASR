export type SupportedLanguage = "ja" | "en";

export const availableLanguages: {
  code: SupportedLanguage;
  labelKey: string;
}[] = [
  { code: "ja", labelKey: "language.ja" },
  { code: "en", labelKey: "language.en" },
];

export const normalizeLanguage = (language: string | null | undefined) => {
  const normalized = language?.toLowerCase().split("-")[0];
  return normalized &&
    availableLanguages.some((language) => language.code === normalized)
    ? (normalized as SupportedLanguage)
    : "ja";
};
