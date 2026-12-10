use super::{RecognitionStartError, RecognitionStreamEvent, source_loop::RecognitionVadStage};
use crate::{
    audio::{
        AudioInputProcessor, ExplicitAudioLaneStartup, InputChunk, RunningAudioInput,
        SourceQueueOverrun,
    },
    config::{CaptureEndpointConfig, ParapperConfig, RecognitionSourceConfig, SttProfileConfig},
    error_event::{ErrorSeverity, ParapperErrorType, emit_parapper_error},
    recognition::{
        AsrRuntimePool, AsrRuntimePoolHandle, AsrWorkerStartupReport, AsrWorkerStartupSender,
        DeliveryTurnOutputSink, TurnOutputSink,
    },
};
use anyhow::{Context, Result, anyhow};
use parapper_stt_engine::{SourceId, SourceIdentitySnapshot};
use std::sync::{
    Arc,
    mpsc::{Receiver, Sender},
};
use tauri::AppHandle;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ProfileCaptureGroup {
    pub(super) endpoint_id: String,
    pub(super) device_host: Option<String>,
    pub(super) device_id: Option<String>,
    pub(super) profile_ids: Vec<String>,
}

pub(super) type ProfileAsrPools = (Vec<AsrRuntimePool>, Vec<(String, AsrRuntimePoolHandle)>);

/// The explicit capture path owns exactly one scheduling thread.  Each source
/// keeps its own processor, VAD, driver, clock and FIFO; only the choice of the
/// next ready source is shared.
pub(super) struct RecognitionStartup {
    pub(super) audio_processor: AudioInputProcessor,
    pub(super) vad_stage: RecognitionVadStage,
}

pub(super) struct RecognitionWorkerStartup {
    pub(super) config: ParapperConfig,
    pub(super) source_identity: SourceIdentitySnapshot,
    pub(super) receiver: Receiver<InputChunk>,
    pub(super) audio_processor: AudioInputProcessor,
    pub(super) vad_stage: RecognitionVadStage,
    pub(super) asr_startup_sender: AsrWorkerStartupSender,
    pub(super) output_sink: Box<dyn TurnOutputSink>,
    pub(super) queue_overrun: Option<Arc<SourceQueueOverrun>>,
    pub(super) asr_pool: Option<AsrRuntimePoolHandle>,
    pub(super) profile_mode: bool,
}

pub(super) fn build_recognition_startup(
    handle: &AppHandle,
    config: &ParapperConfig,
    source_sample_rate: u32,
    activity_sender: Option<Sender<RecognitionStreamEvent>>,
    source_id: Option<SourceId>,
) -> Result<RecognitionStartup> {
    let audio_processor = AudioInputProcessor::initialize_for_source(
        handle.clone(),
        config,
        source_sample_rate,
        source_id.clone(),
    )?;
    let vad_stage =
        match RecognitionVadStage::new(handle.clone(), config, activity_sender, source_id) {
            Ok(stage) => stage,
            Err(err) => {
                emit_parapper_error(
                    handle,
                    ParapperErrorType::Vad,
                    ErrorSeverity::Fatal,
                    Some(err.to_string()),
                );
                return Err(err);
            }
        };
    Ok(RecognitionStartup {
        audio_processor,
        vad_stage,
    })
}

pub(super) fn build_explicit_worker_specs(
    handle: &AppHandle,
    config: &ParapperConfig,
    lanes: Vec<ExplicitAudioLaneStartup>,
    asr_pool: &AsrRuntimePoolHandle,
    startup_report_sender: &Sender<AsrWorkerStartupReport>,
) -> Result<(Vec<RecognitionWorkerStartup>, Vec<SourceId>), RecognitionStartError> {
    let mut worker_specs = Vec::with_capacity(lanes.len());
    let mut expected_source_ids = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let source_id = lane.identity.source_id.clone();
        let startup = build_recognition_startup(
            handle,
            config,
            lane.source_sample_rate,
            None,
            Some(source_id.clone()),
        )
        .map_err(|error| {
            RecognitionStartError::AudioInput(anyhow!(
                "recognition source {source_id} failed to initialize: {error}"
            ))
        })?;
        let source_config = config
            .with_asr_route_for_source(source_id.as_str())
            .map_err(RecognitionStartError::Asr)?;
        let RecognitionStartup {
            audio_processor,
            vad_stage,
        } = startup;
        expected_source_ids.push(source_id.clone());
        let output_sink =
            DeliveryTurnOutputSink::new_for_source(handle.clone(), config, source_id.as_str())
                .map_err(RecognitionStartError::Asr)?;
        worker_specs.push(RecognitionWorkerStartup {
            source_identity: lane.identity,
            config: source_config,
            receiver: lane.receiver,
            audio_processor,
            vad_stage,
            asr_startup_sender: AsrWorkerStartupSender::new(
                source_id,
                startup_report_sender.clone(),
            ),
            output_sink: Box::new(output_sink),
            queue_overrun: Some(lane.queue_overrun),
            asr_pool: Some(asr_pool.clone()),
            profile_mode: false,
        });
    }
    Ok((worker_specs, expected_source_ids))
}

pub(super) fn prepare_profile_captures(
    config: &ParapperConfig,
) -> Result<(Vec<RunningAudioInput>, Vec<ExplicitAudioLaneStartup>), RecognitionStartError> {
    let mut captures = Vec::new();
    let mut lanes = Vec::new();
    for ProfileCaptureGroup {
        endpoint_id,
        device_host,
        device_id,
        profile_ids,
    } in profile_capture_groups(config)
    {
        let sources = profile_ids
            .iter()
            .map(|profile_id| {
                config
                    .resolved_stt_profile(profile_id)
                    .map(|profile| profile_recognition_source(profile, &endpoint_id))
            })
            .collect::<Result<Vec<_>>>()
            .map_err(RecognitionStartError::AudioInput)?;
        let prepared = match (device_host, device_id) {
            (Some(device_host), Some(device_id)) => {
                let endpoint = CaptureEndpointConfig {
                    id: endpoint_id,
                    device_host,
                    device_id,
                    device_name: None,
                };
                RunningAudioInput::prepare_profile_endpoint(&endpoint, &sources)
            }
            (None, None) => {
                let default_profile_config = config
                    .config_for_stt_profile(&profile_ids[0])
                    .map_err(RecognitionStartError::AudioInput)?;
                RunningAudioInput::prepare_default_profile_endpoint(
                    &default_profile_config,
                    &endpoint_id,
                    &sources,
                )
            }
            _ => Err(anyhow!(
                "STT profile capture endpoint must configure both device host and device id"
            )),
        }
        .map_err(RecognitionStartError::AudioInput)?;
        captures.push(prepared.input);
        lanes.extend(prepared.lanes);
    }
    Ok((captures, lanes))
}

pub(super) fn profile_capture_groups(config: &ParapperConfig) -> Vec<ProfileCaptureGroup> {
    let mut groups: Vec<(Option<String>, Option<String>, Vec<String>)> = Vec::new();
    for profile in config.enabled_audio_stt_profiles() {
        let key = (
            profile.input.device_host.clone(),
            profile.input.device_id.clone(),
        );
        if let Some((_, _, profile_ids)) = groups
            .iter_mut()
            .find(|(host, id, _)| *host == key.0 && *id == key.1)
        {
            profile_ids.push(profile.id.clone());
        } else {
            groups.push((key.0, key.1, vec![profile.id.clone()]));
        }
    }
    groups
        .into_iter()
        .map(|(host, id, profile_ids)| ProfileCaptureGroup {
            endpoint_id: profile_capture_endpoint_id(host.as_deref(), id.as_deref()),
            device_host: host,
            device_id: id,
            profile_ids,
        })
        .collect()
}

pub(super) fn profile_capture_endpoint_id(
    device_host: Option<&str>,
    device_id: Option<&str>,
) -> String {
    match (device_host, device_id) {
        (Some(host), Some(id)) => format!("stt-device:{}:{host}:{}:{id}", host.len(), id.len()),
        (None, None) => "stt-default-capture".to_owned(),
        _ => "stt-invalid-capture".to_owned(),
    }
}

fn profile_recognition_source(
    profile: &SttProfileConfig,
    capture_endpoint_id: &str,
) -> RecognitionSourceConfig {
    RecognitionSourceConfig {
        source_id: profile.id.clone(),
        speaker_label: profile.name.clone(),
        capture_endpoint_id: capture_endpoint_id.to_owned(),
        channel_index: profile.input.channel_index,
        delivery_profile_id: profile.delivery_profile_id.clone(),
        asr_route_policy: None,
    }
}

pub(super) fn start_profile_asr_pools(
    handle: &AppHandle,
    config: &ParapperConfig,
) -> std::result::Result<ProfileAsrPools, RecognitionStartError> {
    let mut pools = Vec::new();
    let mut keyed_handles: Vec<(String, AsrRuntimePoolHandle)> = Vec::new();
    let mut profile_handles = Vec::with_capacity(config.stt_profiles.len());
    for profile in config.enabled_audio_stt_profiles() {
        let profile_config = config
            .config_for_stt_profile(&profile.id)
            .map_err(RecognitionStartError::Asr)?;
        let key = serde_json::to_string(&profile_config.asr).map_err(|error| {
            RecognitionStartError::Asr(anyhow!(
                "failed to serialize ASR configuration for STT profile {:?}: {error}",
                profile.id
            ))
        })?;
        let handle = if let Some((_, handle)) = keyed_handles
            .iter()
            .find(|(existing_key, _)| *existing_key == key)
        {
            handle.clone()
        } else {
            let mut pool_config = profile_config;
            // The profile's own ASR config is the complete pool key. The
            // top-level profile collection is only a startup plan and must not
            // make this pool preload unrelated profile models.
            pool_config.stt_profiles.clear();
            match AsrRuntimePool::start(handle.clone(), &pool_config) {
                Ok((pool, pool_handle)) => {
                    pools.push(pool);
                    keyed_handles.push((key.clone(), pool_handle.clone()));
                    pool_handle
                }
                Err(errors) => {
                    for pool in &mut pools {
                        pool.shutdown();
                    }
                    return Err(RecognitionStartError::Asr(anyhow!(errors.join("; "))));
                }
            }
        };
        profile_handles.push((profile.id.clone(), handle));
    }
    Ok((pools, profile_handles))
}

pub(super) fn build_profile_worker_specs(
    handle: &AppHandle,
    config: &ParapperConfig,
    lanes: Vec<ExplicitAudioLaneStartup>,
    pool_handles: &[(String, AsrRuntimePoolHandle)],
    startup_report_sender: &Sender<AsrWorkerStartupReport>,
) -> Result<(Vec<RecognitionWorkerStartup>, Vec<SourceId>), RecognitionStartError> {
    let mut worker_specs = Vec::with_capacity(lanes.len());
    let mut expected_source_ids = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let source_id = lane.identity.source_id.clone();
        let source_config = config
            .config_for_stt_profile(source_id.as_str())
            .map_err(RecognitionStartError::AudioInput)?;
        let startup = build_recognition_startup(
            handle,
            &source_config,
            lane.source_sample_rate,
            None,
            Some(source_id.clone()),
        )
        .map_err(|error| {
            RecognitionStartError::AudioInput(anyhow!(
                "STT profile {source_id} failed to initialize: {error}"
            ))
        })?;
        let pool = pool_handles
            .iter()
            .find(|(profile_id, _)| profile_id == source_id.as_str())
            .map(|(_, pool)| pool)
            .with_context(|| format!("STT profile {source_id:?} has no ASR runtime pool"))
            .map_err(RecognitionStartError::Asr)?;
        let output_sink =
            DeliveryTurnOutputSink::new_for_stt_profile(handle.clone(), config, source_id.as_str())
                .map_err(RecognitionStartError::Asr)?;
        let RecognitionStartup {
            audio_processor,
            vad_stage,
        } = startup;
        expected_source_ids.push(source_id.clone());
        worker_specs.push(RecognitionWorkerStartup {
            source_identity: lane.identity,
            config: source_config,
            receiver: lane.receiver,
            audio_processor,
            vad_stage,
            asr_startup_sender: AsrWorkerStartupSender::new(
                source_id,
                startup_report_sender.clone(),
            ),
            output_sink: Box::new(output_sink),
            queue_overrun: Some(lane.queue_overrun),
            asr_pool: Some(pool.clone()),
            profile_mode: true,
        });
    }
    Ok((worker_specs, expected_source_ids))
}
