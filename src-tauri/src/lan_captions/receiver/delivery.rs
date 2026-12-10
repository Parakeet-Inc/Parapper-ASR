use parapper_stt_engine::RecognizedTurn;
use tauri::AppHandle;

use super::runtime::enabled_lan_profile;
use crate::{
    config::ParapperConfig,
    delivery::{dispatch_recognized_text, spawn_mute_check_if_needed},
};

pub(super) fn deliver_with_config(
    handle: &AppHandle,
    current_config: ParapperConfig,
    output: &RecognizedTurn,
    draft_config: &mut Option<ParapperConfig>,
) {
    let profile_id = output.meta.source.identity.source_id.as_str();
    let enabled = enabled_lan_profile(&current_config, profile_id).is_some();
    if let Some(draft) = draft_config {
        // Keep the destinations that received this draft, while applying live
        // translation and speech settings to each new revision.
        draft.translation.clone_from(&current_config.translation);
        draft.speech.clone_from(&current_config.speech);
    }
    let mut cleared_output = None;
    let config = if output.meta.is_final && (output.text.is_empty() || !enabled) {
        // Close the draft in the destinations that received it even if the
        // profile has since been disabled, deleted or rerouted.
        let Some(config) = draft_config.take() else {
            return;
        };
        if !output.text.is_empty() {
            let mut clear = output.clone();
            clear.text.clear();
            cleared_output = Some(clear);
        }
        config
    } else {
        if !enabled {
            return;
        }
        if output.meta.is_final {
            draft_config.take().unwrap_or(current_config)
        } else {
            draft_config.get_or_insert(current_config).clone()
        }
    };
    let Ok(route) = config.resolved_delivery_route_for_stt_profile(profile_id) else {
        return;
    };
    let mute_check = spawn_mute_check_if_needed(handle, &config);
    dispatch_recognized_text(
        handle,
        &config,
        mute_check,
        cleared_output.as_ref().unwrap_or(output),
        &route,
    );
}
