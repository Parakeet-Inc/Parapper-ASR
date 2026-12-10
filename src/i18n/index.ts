import i18n from "i18next";
import { initReactI18next } from "react-i18next";

import { normalizeLanguage } from "./languages";
import { en } from "./locales/en";
import { ja } from "./locales/ja";
import {
  readLocalPreference,
  saveLocalPreference,
} from "../platform/local-preferences";

const STORAGE_KEY = "parapper.language";

export const resources = {
  ja: { translation: ja },
  en: { translation: en },
} as const;

export {
  availableLanguages,
  normalizeLanguage,
  type SupportedLanguage,
} from "./languages";

const initialLanguage = normalizeLanguage(
  readLocalPreference(STORAGE_KEY) ?? navigator.language,
);
const html = globalThis.document?.documentElement;
if (html) html.lang = initialLanguage;

void i18n.use(initReactI18next).init({
  resources,
  lng: initialLanguage,
  fallbackLng: "ja",
  interpolation: {
    escapeValue: false,
  },
  returnNull: false,
});

i18n.on("languageChanged", (language) => {
  const locale = normalizeLanguage(language);
  if (html) html.lang = locale;
  saveLocalPreference(STORAGE_KEY, locale);
});

export default i18n;
