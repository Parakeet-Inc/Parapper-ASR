use super::{AsrWorkerStartupResult, AsrWorkerStartupSender, queue::PendingAsrRequests};
use crate::{
    config::ParapperConfig,
    error_event::{ErrorSeverity, ParapperErrorType, emit_parapper_error},
    recognition::{
        events::{MissingModelKind, emit_missing_model_event},
        model_factory::load_asr_models,
    },
};
use parapper_stt_engine::transcription::task::{AsrRequest, AsrResult, AsrResultStatus};
use parapper_stt_engine::{AsrExecutionRuntime, SourceSessionKey};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, RecvTimeoutError, Sender},
    },
    time::{Duration, Instant},
};
use tauri::AppHandle;

pub(crate) fn emit_asr_warning(handle: &AppHandle, error: &anyhow::Error) {
    emit_parapper_error(
        handle,
        ParapperErrorType::Asr,
        ErrorSeverity::Warning,
        Some(error.to_string()),
    );
}

pub(super) enum AsrWorkerCommand {
    Request(Box<AsrRequest>),
    RequestFor(Box<AsrRequest>, Sender<AsrResult>),
    SetNormalizeInputAudio(bool),
    ResetStreamingSessions,
    ResetStreamingSessionsForSource(SourceSessionKey),
}

pub(super) fn run_engine_asr_request_worker(
    handle: &AppHandle,
    initial_config: &ParapperConfig,
    request_receiver: &Receiver<AsrWorkerCommand>,
    result_sender: &Sender<AsrResult>,
    stop_requested: &Arc<AtomicBool>,
    startup_sender: Option<AsrWorkerStartupSender>,
) {
    run_engine_asr_request_worker_with_pool_startup(
        handle,
        initial_config,
        request_receiver,
        result_sender,
        stop_requested,
        startup_sender,
        None,
    );
}

pub(super) fn run_engine_asr_request_worker_with_pool_startup(
    handle: &AppHandle,
    initial_config: &ParapperConfig,
    request_receiver: &Receiver<AsrWorkerCommand>,
    result_sender: &Sender<AsrResult>,
    stop_requested: &Arc<AtomicBool>,
    startup_sender: Option<AsrWorkerStartupSender>,
    pool_startup_sender: Option<Sender<AsrWorkerStartupResult>>,
) {
    let current_config = initial_config.clone();
    let (models, startup_errors) = load_asr_models(handle, &current_config);
    let asr = AsrExecutionRuntime::new(models);
    for reason in &startup_errors {
        log::warn!("{reason}");
        emit_missing_model_event(handle, MissingModelKind::Asr, reason.clone());
    }
    let startup_result = if startup_errors.is_empty() {
        Ok(())
    } else {
        Err(startup_errors.clone())
    };
    if let Some(sender) = startup_sender {
        let _ = sender.send(startup_result.clone());
    }
    if let Some(sender) = pool_startup_sender {
        let _ = sender.send(startup_result);
    }

    run_loaded_asr_worker(
        handle,
        current_config,
        request_receiver,
        result_sender,
        stop_requested,
        asr,
    );
}

pub(super) fn run_loaded_asr_worker(
    handle: &AppHandle,
    mut current_config: ParapperConfig,
    request_receiver: &Receiver<AsrWorkerCommand>,
    result_sender: &Sender<AsrResult>,
    stop_requested: &Arc<AtomicBool>,
    mut asr: AsrExecutionRuntime,
) {
    let mut pending = PendingAsrRequests::default();
    while !stop_requested.load(Ordering::Acquire) {
        // Drain all currently available commands before selecting one request.
        // Control messages remain ordered and are applied immediately; request
        // messages enter the source/model fair scheduler below.
        let first_command = if pending.is_empty() {
            match request_receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(command) => Some(command),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            None
        };
        if let Some(command) = first_command {
            apply_asr_worker_command(command, &mut pending, &mut current_config, &mut asr);
        }
        while let Ok(command) = request_receiver.try_recv() {
            apply_asr_worker_command(command, &mut pending, &mut current_config, &mut asr);
        }
        let Some(mut job) = pending.pop() else {
            continue;
        };
        let request = &job.request;
        let result = if job.cancelled {
            log::debug!(
                "Cancelled queued interim ASR request={:?} source={:?} segment={:?}",
                request.request_id,
                request.target.source_session,
                request.target.last_segment_id
            );
            AsrResult {
                request_id: request.request_id,
                kind: request.kind,
                target: request.target.clone(),
                route: request.route,
                status: AsrResultStatus::Cancelled,
                completed_at_frame: request.created_at_frame,
                elapsed_millis: 0,
            }
        } else {
            let started_at = *job.started_at.get_or_insert_with(Instant::now);
            let Some(result) = run_engine_asr_request_step(
                handle,
                &current_config,
                &mut asr,
                request.as_ref(),
                &mut job.processing_time,
            ) else {
                pending.enqueue(job, true);
                continue;
            };
            log::debug!(
                "ASR timing request={:?} source={:?} kind={:?} processing_ms={} worker_wait_ms={}",
                request.request_id,
                request.target.source_session,
                request.kind,
                job.processing_time.as_millis(),
                started_at
                    .elapsed()
                    .saturating_sub(job.processing_time)
                    .as_millis(),
            );
            result
        };
        match job.destination {
            Some(destination) => {
                if destination.send(result).is_err() {
                    log::debug!("ASR lane receiver closed before result delivery");
                }
            }
            None if result_sender.send(result).is_err() => break,
            None => {}
        }
    }
    asr.reset_streaming_sessions();
}

fn apply_asr_worker_command(
    command: AsrWorkerCommand,
    pending: &mut PendingAsrRequests,
    current_config: &mut ParapperConfig,
    asr: &mut AsrExecutionRuntime,
) {
    match command {
        AsrWorkerCommand::Request(request) => pending.push(request, None),
        AsrWorkerCommand::RequestFor(request, destination) => {
            pending.push(request, Some(destination));
        }
        AsrWorkerCommand::SetNormalizeInputAudio(enabled) => {
            current_config.asr.normalize_input_audio = enabled;
        }
        AsrWorkerCommand::ResetStreamingSessions => {
            pending.cancel_interim(None);
            asr.reset_streaming_sessions();
        }
        AsrWorkerCommand::ResetStreamingSessionsForSource(source) => {
            pending.cancel_interim(Some(&source));
            asr.reset_streaming_sessions_for_source(&source);
        }
    }
}

#[cfg(test)]
pub(crate) fn run_engine_asr_request(
    handle: &AppHandle,
    config: &ParapperConfig,
    asr: &mut AsrExecutionRuntime,
    request: &AsrRequest,
) -> AsrResult {
    let mut processing_time = Duration::ZERO;
    loop {
        if let Some(result) =
            run_engine_asr_request_step(handle, config, asr, request, &mut processing_time)
        {
            return result;
        }
    }
}

fn run_engine_asr_request_step(
    handle: &AppHandle,
    config: &ParapperConfig,
    asr: &mut AsrExecutionRuntime,
    request: &AsrRequest,
    processing_time: &mut Duration,
) -> Option<AsrResult> {
    let request_id = request.request_id;
    let kind = request.kind;
    let target = request.target.clone();
    let route = request.route;
    let source_session = &target.source_session;
    let segment_id = target.last_segment_id;
    let completed_at_frame = request.created_at_frame;
    if kind != parapper_stt_engine::transcription::task::AsrTaskKind::InterimDisplay {
        let peak = request
            .audio
            .iter()
            .copied()
            .filter(|sample| sample.is_finite())
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        log::debug!(
            "ASR completion input request={request_id:?} source={source_session:?} segment={segment_id:?} turn={:?} kind={kind:?} model={:?} samples={} peak={peak:.6} normalize={}",
            target.allocated_turn_id(),
            route.model(),
            request.audio.len(),
            config.asr.normalize_input_audio,
        );
    }
    let step_started = Instant::now();
    let step = asr.execute_step(
        &crate::recognition::config::stt_engine_config(config).asr,
        request,
    );
    // Accumulate before yielding, at Duration precision (not truncated per 80ms).
    // Other sources' model execution and queue waits are not ASR processing time.
    *processing_time += step_started.elapsed();
    let status = match step {
        Ok(Some(transcript)) => AsrResultStatus::Ok(transcript),
        Ok(None) => return None,
        Err(err) => {
            emit_asr_warning(handle, &err);
            AsrResultStatus::Failed(err.to_string())
        }
    };

    if kind != parapper_stt_engine::transcription::task::AsrTaskKind::InterimDisplay {
        match &status {
            AsrResultStatus::Cancelled => unreachable!("executed ASR cannot be queue-cancelled"),
            AsrResultStatus::Ok(transcript) => log::debug!(
                "ASR completion result request={request_id:?} source={source_session:?} segment={segment_id:?} turn={:?} kind={kind:?} model={:?} text_chars={} empty={} elapsed_ms={}",
                target.allocated_turn_id(),
                route.model(),
                transcript.text.chars().count(),
                transcript.text.trim().is_empty(),
                processing_time.as_millis(),
            ),
            AsrResultStatus::Failed(error) => log::warn!(
                "ASR completion failed request={request_id:?} source={source_session:?} segment={segment_id:?} turn={:?} kind={kind:?} model={:?}: {error}",
                target.allocated_turn_id(),
                route.model(),
            ),
        }
    }
    Some(AsrResult {
        request_id,
        kind,
        target,
        route,
        status,
        completed_at_frame,
        elapsed_millis: processing_time.as_millis(),
    })
}
