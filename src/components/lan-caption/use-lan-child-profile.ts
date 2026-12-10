import { useState } from "react";

import {
  DEFAULT_STT_PROFILE_DISPLAY_COLOR,
  STT_PROFILE_DISPLAY_COLORS,
} from "../../application/stt-profiles/stt-profiles";
import type { LanChildProfile } from "../../application/types";

const NAME_KEY = "parapper.lan-child.name";
const COLOR_KEY = "parapper.lan-child.color";

export function useLanChildProfile() {
  const [profile, setProfile] = useState<LanChildProfile>(() => {
    try {
      const color = localStorage.getItem(COLOR_KEY);
      return {
        name: localStorage.getItem(NAME_KEY) ?? "",
        color:
          STT_PROFILE_DISPLAY_COLORS.find((value) => value === color) ??
          DEFAULT_STT_PROFILE_DISPLAY_COLOR,
      };
    } catch {
      return { name: "", color: DEFAULT_STT_PROFILE_DISPLAY_COLOR };
    }
  });

  function updateProfile(next: LanChildProfile) {
    setProfile(next);
    try {
      localStorage.setItem(NAME_KEY, next.name);
      localStorage.setItem(COLOR_KEY, next.color);
    } catch {
      // Keep the fields usable when the browser blocks persistent storage.
    }
  }

  return [profile, updateProfile] as const;
}
