use crate::delivery::RecognitionSourceMeta;
use std::{collections::HashSet, sync::Mutex};
use tauri::{AppHandle, Manager};

/// Application-owned tombstones shared by asynchronous delivery workers.
/// They contain identity only; no transcript or audio is retained.
#[derive(Default)]
struct CancelledTurns(Mutex<HashSet<(parapper_stt_engine::SourceSessionKey, u64)>>);

pub(crate) fn cancel(handle: &AppHandle, source: &RecognitionSourceMeta) {
    if handle.try_state::<CancelledTurns>().is_none() {
        handle.manage(CancelledTurns::default());
    }
    handle
        .state::<CancelledTurns>()
        .0
        .lock()
        .expect("cancelled turns lock poisoned")
        .insert((source.source_session_key(), source.turn_id));
}

pub(crate) fn is_cancelled(handle: Option<&AppHandle>, source: &RecognitionSourceMeta) -> bool {
    handle
        .and_then(tauri::Manager::try_state::<CancelledTurns>)
        .is_some_and(|state| {
            state
                .0
                .lock()
                .expect("cancelled turns lock poisoned")
                .contains(&(source.source_session_key(), source.turn_id))
        })
}
