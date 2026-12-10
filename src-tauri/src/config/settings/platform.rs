use super::{InputSourceKind, ParapperConfig};
use crate::config::{LocalTtsVoice, SpeechBackend, TranslationBackend};

fn is_explicit_android_input(host: Option<&str>, id: Option<&str>) -> bool {
    host.is_some_and(|host| host.eq_ignore_ascii_case("AAudio"))
        && id.is_some_and(|id| {
            // The default sentinel may be bare or part of CPAL's host-qualified ID.
            let id = id.rsplit_once(':').map_or(id, |(_, id)| id);
            !matches!(id, "" | "-1" | "0")
        })
}

impl ParapperConfig {
    pub(super) fn normalized_for_platform(mut self) -> Self {
        self = self.with_platform_input_constraints();
        if !Self::neo_http_supported() {
            self.neo.http_enabled = false;
        }
        if !Self::vrc_osc_supported() {
            self.vrc.osc_micmute = false;
        }
        self
    }

    pub(crate) fn with_platform_input_constraints(self) -> Self {
        self.normalized_for_target(cfg!(target_os = "android"))
    }

    #[cfg(any(target_os = "android", test))]
    pub(crate) fn switch_missing_android_input_to_default(&mut self, host: &str, id: &str) -> bool {
        let matches = |device_host: Option<&str>, device_id: Option<&str>| {
            device_host == Some(host) && device_id == Some(id)
        };
        let mut changed = false;
        if matches(
            self.input.device_host.as_deref(),
            self.input.device_id.as_deref(),
        ) {
            self.input.device_host = None;
            self.input.device_id = None;
            self.input.device_name = None;
            changed = true;
        }
        for profile in &mut self.stt_profiles {
            let input = &mut profile.input;
            if matches(input.device_host.as_deref(), input.device_id.as_deref()) {
                input.device_host = None;
                input.device_id = None;
                input.device_name = None;
                input.channel_index = 0;
                changed = true;
            }
        }
        changed
    }

    pub(super) fn normalized_for_target(mut self, android: bool) -> Self {
        if !android {
            return self;
        }
        self.neo.http_enabled = false;
        self.vrc.osc_micmute = false;
        self.streaming_recognition.enabled = false;
        for mapping in &mut self.translation.mappings {
            mapping.backend = TranslationBackend::Local;
            mapping.input_source = crate::config::MappingInput::All;
        }
        for mapping in &mut self.speech.mappings {
            mapping.backend = SpeechBackend::LocalTts;
            mapping.input_source = crate::config::MappingInput::All;
            mapping
                .local_tts_voice
                .get_or_insert_with(LocalTtsVoice::default);
        }
        for profile in &mut self.delivery_profiles {
            profile.http_profile_ids.clear();
            profile.neo_text_enabled = false;
        }
        self.models.dir = None;
        self.input.source_kind = InputSourceKind::DesktopAudio;
        self.input.capture_endpoint = None;
        self.input.recognition_sources.clear();
        if !is_explicit_android_input(
            self.input.device_host.as_deref(),
            self.input.device_id.as_deref(),
        ) {
            self.input.device_host = None;
            self.input.device_id = None;
            self.input.device_name = None;
        }
        self.stt_profiles
            .retain(|profile| profile.input.kind.is_desktop_audio());
        if !self.stt_profiles.is_empty() {
            let selected = self
                .stt_profiles
                .iter()
                .position(|profile| {
                    profile.enabled
                        && !profile
                            .input
                            .device_host
                            .as_deref()
                            .is_some_and(|host| host.ends_with(" (Loopback)"))
                })
                .or_else(|| self.stt_profiles.iter().position(|profile| profile.enabled))
                .unwrap_or(0);
            let mut profile = self.stt_profiles.remove(selected);
            profile.enabled = true;
            profile.neo_http_enabled = false;
            profile.developer_http_enabled = false;
            if !is_explicit_android_input(
                profile.input.device_host.as_deref(),
                profile.input.device_id.as_deref(),
            ) {
                profile.input.device_host = None;
                profile.input.device_id = None;
                profile.input.device_name = None;
                profile.input.channel_index = 0;
            }
            self.stt_profiles = vec![profile];
        }
        self
    }
}
