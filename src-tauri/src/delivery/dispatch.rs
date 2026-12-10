use std::{
    thread::JoinHandle,
    time::{SystemTime, UNIX_EPOCH},
};

use tauri::AppHandle;

use crate::{
    audio::ASR_SAMPLE_RATE,
    config::ParapperConfig,
    delivery::{
        RecognizedTextOutput,
        sinks::{DispatchContext, registered_recognized_text_sinks},
    },
};

pub(crate) fn dispatch_recognized_text(
    handle: &AppHandle,
    config: &ParapperConfig,
    mute_check: Option<JoinHandle<bool>>,
    output: &RecognizedTextOutput,
    route: &crate::config::DeliveryRouteSnapshot,
) {
    if crate::delivery::cancellation::is_cancelled(Some(handle), &output.meta.source) {
        return;
    }
    if output.meta.is_final && output.text.trim().is_empty() {
        // Close downstream work without changing the legacy final wire event.
        crate::delivery::cancellation::cancel(handle, &output.meta.source);
    }
    #[cfg(target_os = "android")]
    crate::lan_captions::sender::android::publish(handle, output);
    #[cfg(target_os = "android")]
    if let Some(preview) = notification_preview(output.meta.is_final, &output.text) {
        crate::android_microphone::publish_notification_preview(handle, preview);
    }
    let elapsed_millis = output.elapsed_millis;
    #[expect(clippy::cast_precision_loss)]
    let audio_seconds = output.phrase.len() as f64 / f64::from(ASR_SAMPLE_RATE);
    let recognized_at_millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or_default();
    let recognized_text_id = output.meta.id.clone();
    let is_final = is_final_for_ync_delivery(output);
    log::info!(
        "Recognized text dispatch id={recognized_text_id} final={} update={:?} elapsed_ms={} audio_seconds={audio_seconds:.3}",
        output.meta.is_final,
        output.meta.update_mode,
        elapsed_millis
    );
    let metadata = crate::delivery::sinks::DispatchMetadata {
        recognized_text_id: &recognized_text_id,
        recognized_at_millis,
        audio_seconds,
        elapsed_millis,
        is_final_for_ync_delivery: is_final,
    };
    let ctx = DispatchContext::from_metadata(handle, config, route, &metadata, mute_check);
    let event = crate::delivery::router::TextEvent::recognition(output, ctx.route.clone());
    let route_failures = crate::delivery::router::enqueue_text_event(&event);
    for failure in route_failures {
        log::warn!("recognized text delivery route rejected event: {failure:?}");
    }
    for sink in registered_recognized_text_sinks() {
        log::trace!("Delivering recognized text to {}", sink.name());
        sink.deliver(&ctx, output);
    }
}

fn is_final_for_ync_delivery(output: &RecognizedTextOutput) -> bool {
    output.meta.is_final
}

#[cfg(any(target_os = "android", test))]
fn notification_preview(is_final: bool, text: &str) -> Option<String> {
    if !is_final {
        return None;
    }
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return None;
    }
    let mut chars = text.chars();
    let mut preview: String = chars.by_ref().take(40).collect();
    if chars.next().is_some() {
        preview.truncate(preview.trim_end().len());
        preview.push('…');
    }
    Some(preview)
}

#[cfg(test)]
mod tests {
    use super::{is_final_for_ync_delivery, notification_preview};
    use crate::{
        config::{AsrLanguage, AsrModel},
        delivery::{RecognitionSourceMeta, RecognizedTextMeta, RecognizedTextOutput},
    };

    #[test]
    fn android_notification_shows_only_the_opening_of_a_nonempty_final_result() {
        let at_limit = "あ".repeat(40);
        let long_text = format!("{}🎤続き", "あ".repeat(39));
        let truncated = format!("{}🎤…", "あ".repeat(39));
        for (is_final, input, expected) in [
            (false, "認識途中", None),
            (true, " \n\t", None),
            (
                true,
                "  音声認識の\n結果です。  ",
                Some("音声認識の 結果です。"),
            ),
            (true, at_limit.as_str(), Some(at_limit.as_str())),
            (true, long_text.as_str(), Some(truncated.as_str())),
        ] {
            assert_eq!(notification_preview(is_final, input).as_deref(), expected);
        }
    }

    #[test]
    fn ync_delivery_final_flag_does_not_promote_partial_turns() {
        let output = RecognizedTextOutput {
            phrase: Vec::new().into(),
            text: "今日は...".to_string(),
            source_asr_model: AsrModel::ReazonSpeechK2V2,
            source_asr_latency_ms: None,
            source_language: AsrLanguage::Japanese,
            detected_language: None,
            meta: RecognizedTextMeta::replace_turn(
                "turn-1".to_string(),
                RecognitionSourceMeta {
                    identity: parapper_stt_engine::SourceIdentitySnapshot::legacy_single_source(),
                    turn_session_id: 1,
                    turn_id: 1,
                    turn_revision: 0,
                    output_sequence: 1,
                    segment_id: 1,
                    previous_segment_id: None,
                },
                false,
            ),
            elapsed_millis: 0,
        };

        assert!(!is_final_for_ync_delivery(&output));
    }
}
