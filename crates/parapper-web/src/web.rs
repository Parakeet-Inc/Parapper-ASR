use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use crate::config::recognition_config;
use js_sys::{Array, Float32Array, Object, Reflect};
use parapper_models::{
    asr::{
        AsrLanguage, AsrTranscript,
        contracts::{NemotronContract, NemotronExport, NemotronLatency},
        frontend::{KaldiFbankFrontend, KaldiFeatures, NemoStreamingAdapter, NemoStreamingWindow},
    },
    td::{
        TurnBoundaryCandidate,
        morph::{JapaneseMorphAnalyzer, candidates_for_transcript},
    },
};
use parapper_stt_engine::{
    RecognitionDriver, RecognitionSession, RecognizedTurn, VadResult,
    is_nemotron_streaming_interim_request,
    ports::{
        AsrRequestRunner, RecognitionOutputSink, TranscriptBoundaryDetector, TurnDecisionRunner,
    },
    transcription::{
        preprocess::{
            asr_stream_config_for_source_audio,
            maybe_shift_transcript_timestamps_for_leading_padding, normalize_asr_input_audio,
            prepare_asr_input_audio,
        },
        route::RecognitionRoute,
        task::{AsrRequest, AsrResult, AsrResultStatus, AsrStreamingSessionKey, AsrTaskKind},
    },
    turn::TurnDecision,
};
use wasm_bindgen::prelude::*;

#[derive(serde::Serialize)]
struct BrowserTranscript {
    pieces: Vec<String>,
    timestamps: Vec<f32>,
    durations: Vec<Option<f32>>,
}

pub(crate) fn browser_transcript(transcript: AsrTranscript) -> Result<String, JsValue> {
    let mut output = BrowserTranscript {
        pieces: Vec::with_capacity(transcript.tokens.len()),
        timestamps: Vec::with_capacity(transcript.tokens.len()),
        durations: Vec::with_capacity(transcript.tokens.len()),
    };
    for token in transcript.tokens {
        output.pieces.push(token.text);
        output.timestamps.push(token.start_sec.unwrap_or_default());
        output.durations.push(token.duration_sec);
    }
    serde_json::to_string(&output).map_err(js_error)
}

#[derive(Default)]
struct Queues {
    requests: VecDeque<AsrRequest>,
    completed: VecDeque<AsrResult>,
    results: VecDeque<RecognizedTurn>,
    stream_generation: u32,
}

#[derive(Clone, Default)]
struct BrowserPorts(Arc<Mutex<Queues>>);

impl BrowserPorts {
    fn lock(&self) -> std::sync::MutexGuard<'_, Queues> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl AsrRequestRunner for BrowserPorts {
    fn reset_streaming_sessions(&mut self) {
        self.lock().stream_generation += 1;
    }

    fn reset_streaming_sessions_for_source(&mut self, _: &parapper_stt_engine::SourceSessionKey) {
        self.reset_streaming_sessions();
    }

    fn submit(&mut self, request: AsrRequest) -> bool {
        self.lock().requests.push_back(request);
        true
    }

    fn try_recv_result(&mut self) -> Option<AsrResult> {
        self.lock().completed.pop_front()
    }
}

impl RecognitionOutputSink for BrowserPorts {
    fn emit(&mut self, output: RecognizedTurn) {
        self.lock().results.push_back(output);
    }
}

struct BrowserTurnDetector;

impl TurnDecisionRunner for BrowserTurnDetector {
    fn decide(&mut self, _: RecognitionRoute, _: &str, _: u32) -> anyhow::Result<TurnDecision> {
        anyhow::bail!("Morph does not use Namo inference")
    }
}

struct BrowserBoundaries(Option<JapaneseMorphAnalyzer>);

impl TranscriptBoundaryDetector for BrowserBoundaries {
    fn candidates_for_transcript(
        &self,
        language: AsrLanguage,
        transcript: &AsrTranscript,
        audio: &[f32],
        vad_results: &[VadResult],
    ) -> Vec<TurnBoundaryCandidate> {
        candidates_for_transcript(language, transcript, audio, vad_results, self.0.as_ref())
    }
}

struct BrowserStream {
    id: u32,
    generation: u32,
    key: AsrStreamingSessionKey,
    adapter: NemoStreamingAdapter,
}

struct IssuedRequest {
    request: AsrRequest,
    leading_padding: usize,
    generation: u32,
    inference: PendingInference,
}

enum PendingInference {
    Transcribe(Option<KaldiFeatures>),
    Stream {
        id: u32,
        windows: VecDeque<Option<NemoStreamingWindow>>,
    },
}

impl IssuedRequest {
    fn is_current(&self, generation: u32) -> bool {
        self.generation == generation
            || self.request.kind != AsrTaskKind::InterimDisplay
            || !self.request.route.model().is_nemotron()
    }
}

#[derive(PartialEq, Eq)]
enum Shutdown {
    Listening,
    Draining,
    Finished,
}

#[wasm_bindgen]
pub struct BrowserCore {
    driver: RecognitionDriver,
    ports: BrowserPorts,
    issued: BTreeMap<u64, IssuedRequest>,
    kaldi: KaldiFbankFrontend,
    stream: Option<BrowserStream>,
    stream_id: u32,
    nemo_latency: Option<NemotronLatency>,
    shutdown: Shutdown,
}

#[wasm_bindgen]
impl BrowserCore {
    #[wasm_bindgen(constructor)]
    pub fn new(
        session_id: u32,
        use_morph: bool,
        show_interim: bool,
        nemotron_latency_ms: u32,
        vad_millis: &[u32],
        dictionary: &[u8],
        rerecognize_full_on_complete: Option<bool>,
    ) -> Result<Self, JsValue> {
        let ports = BrowserPorts::default();
        let vad_millis = vad_millis
            .try_into()
            .map_err(|_| JsValue::from_str("expected three browser VAD timings"))?;
        let config = recognition_config(
            use_morph,
            show_interim,
            rerecognize_full_on_complete.unwrap_or(true),
            nemotron_latency_ms,
            vad_millis,
        )
        .map_err(js_error)?;
        let analyzer = use_morph
            .then(|| JapaneseMorphAnalyzer::from_dictionary_reader(dictionary))
            .transpose()
            .map_err(js_error)?;
        let session = RecognitionSession::with_ports(
            config.clone(),
            u64::from(session_id),
            Box::new(ports.clone()),
            Box::new(BrowserTurnDetector),
            Box::new(ports.clone()),
            None,
            None,
            Some(Box::new(BrowserBoundaries(analyzer))),
        );
        Ok(Self {
            driver: RecognitionDriver::new(session, &config),
            ports,
            issued: BTreeMap::new(),
            kaldi: KaldiFbankFrontend::new(),
            stream: None,
            stream_id: 0,
            nemo_latency: NemotronContract::japanese_fine_tuned(nemotron_latency_ms)
                .map(|contract| contract.latency),
            shutdown: Shutdown::Listening,
        })
    }

    #[wasm_bindgen(js_name = pushVadFrame)]
    pub fn push_vad_frame(&mut self, samples: &[f32], probability: f32) -> Result<(), JsValue> {
        if samples.len() != parapper_models::vad::SILERO.chunk_samples
            || !(0.0..=1.0).contains(&probability)
            || samples.iter().any(|sample| !sample.is_finite())
        {
            return Err(JsValue::from_str("invalid Silero VAD frame"));
        }
        self.driver.push_vad_frame(
            samples,
            VadResult {
                probability,
                is_speech: probability > 0.5,
            },
        );
        self.pump();
        Ok(())
    }

    #[wasm_bindgen(js_name = takeRequest)]
    pub fn take_request(&mut self) -> Result<Option<u64>, JsValue> {
        let Some(request) = self.ports.lock().requests.pop_front() else {
            return Ok(None);
        };
        let id = request.request_id.0;
        let (inference, leading_padding) = if request.route.model().is_nemotron() {
            let (stream_id, windows, padding) = self.stream_windows(&request)?;
            let windows = if windows.is_empty() {
                VecDeque::from([None])
            } else {
                windows.into_iter().map(Some).collect()
            };
            (
                PendingInference::Stream {
                    id: stream_id,
                    windows,
                },
                padding,
            )
        } else {
            self.stream = None;
            let prepared = prepare_asr_input_audio(&request.audio, &request.vad_results);
            let audio = normalize_asr_input_audio(true, &prepared.audio);
            let features = self.kaldi.process(&audio).map_err(js_error)?;
            (
                PendingInference::Transcribe(Some(features)),
                prepared.leading_padding_samples,
            )
        };
        self.issued.insert(
            id,
            IssuedRequest {
                request,
                leading_padding,
                generation: self.ports.lock().stream_generation,
                inference,
            },
        );
        Ok(Some(id))
    }

    #[wasm_bindgen(js_name = nextInference)]
    pub fn next_inference(&mut self, id: u64) -> Result<JsValue, JsValue> {
        let generation = self.ports.lock().stream_generation;
        let Some(issued) = self.issued.get_mut(&id) else {
            return Err(js_error("unknown recognition request"));
        };
        if !issued.is_current(generation) {
            return Ok(JsValue::NULL);
        }
        let command = Object::new();
        let transfer = Array::new();
        match &mut issued.inference {
            PendingInference::Transcribe(features) => {
                let Some(features) = features.take() else {
                    return Ok(JsValue::NULL);
                };
                Reflect::set(&command, &"type".into(), &"transcribe".into())?;
                Reflect::set(
                    &command,
                    &"features".into(),
                    &feature_payload(&features.values, features.frames, &transfer)?,
                )?;
            }
            PendingInference::Stream { id, windows } => {
                let Some(window) = windows.pop_front() else {
                    return Ok(JsValue::NULL);
                };
                Reflect::set(&command, &"type".into(), &"stream".into())?;
                Reflect::set(&command, &"streamId".into(), &JsValue::from(*id))?;
                if let Some(window) = window {
                    Reflect::set(
                        &command,
                        &"window".into(),
                        &feature_payload(&window.values, window.frames, &transfer)?,
                    )?;
                }
            }
        }
        let step = Object::new();
        Reflect::set(&step, &"command".into(), &command)?;
        Reflect::set(&step, &"transfer".into(), &transfer)?;
        Ok(step.into())
    }

    pub fn finish(
        &mut self,
        id: u64,
        pieces: Array,
        timestamps: &[f32],
        durations: &[f32],
        elapsed_ms: u32,
    ) -> Result<(), JsValue> {
        let Some(issued) = self.issued.remove(&id) else {
            return Err(JsValue::from_str("unknown recognition request"));
        };
        let status = if issued.is_current(self.ports.lock().stream_generation) {
            let pieces = pieces
                .iter()
                .map(|piece| piece.as_string())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| JsValue::from_str("invalid recognition tokens"))?;
            let mut transcript = AsrTranscript::from_parts(
                pieces.concat(),
                pieces,
                Some(timestamps),
                Some(durations),
            );
            for token in &mut transcript.tokens {
                token.duration_sec = token.duration_sec.filter(|duration| duration.is_finite());
            }
            maybe_shift_transcript_timestamps_for_leading_padding(
                &mut transcript,
                issued.leading_padding,
            );
            AsrResultStatus::Ok(transcript)
        } else {
            AsrResultStatus::Cancelled
        };
        self.complete_issued(issued.request, status, elapsed_ms);
        Ok(())
    }

    /// Returns whether the request failed while still current.
    #[wasm_bindgen(js_name = failRequest)]
    pub fn fail_request(&mut self, id: u64, detail: String) -> Result<bool, JsValue> {
        let Some(issued) = self.issued.remove(&id) else {
            return Err(js_error("unknown recognition request"));
        };
        let failed = issued.is_current(self.ports.lock().stream_generation);
        let status = if failed {
            if issued.request.route.model().is_nemotron() {
                self.stream = None;
            }
            AsrResultStatus::Failed(detail)
        } else {
            AsrResultStatus::Cancelled
        };
        self.complete_issued(issued.request, status, 0);
        Ok(failed)
    }

    fn complete_issued(&mut self, request: AsrRequest, status: AsrResultStatus, elapsed_ms: u32) {
        self.ports.lock().completed.push_back(AsrResult {
            request_id: request.request_id,
            kind: request.kind,
            target: request.target,
            route: request.route,
            status,
            completed_at_frame: request.created_at_frame,
            elapsed_millis: u128::from(elapsed_ms),
        });
        self.pump();
    }

    #[wasm_bindgen(js_name = takeResult)]
    pub fn take_result(&mut self) -> Result<Option<String>, JsValue> {
        self.ports
            .lock()
            .results
            .pop_front()
            .map(|turn| {
                let detected_language = turn.detected_language.as_deref().or_else(|| {
                    match turn.source_asr_model.supported_language_codes() {
                        [language] => Some(*language),
                        _ => None,
                    }
                });
                let mut result = serde_json::json!({
                    "text": turn.text,
                    "is_final": turn.meta.is_final,
                    "source": turn.meta.source,
                    "source_asr_model": turn.source_asr_model,
                    "source_asr_latency_ms": turn.source_asr_latency_ms,
                    "source_language": turn.source_language,
                    "detected_language": detected_language,
                    "elapsed_millis": turn.elapsed_millis,
                    "audio_frames": turn.phrase.len(),
                });
                if let Some(export) = NemotronExport::for_model(turn.source_asr_model) {
                    result["source_asr_model_export"] = export.id().into();
                }
                serde_json::to_string(&result).map_err(js_error)
            })
            .transpose()
    }

    pub fn flush(&mut self) {
        if self.shutdown != Shutdown::Listening {
            return;
        }
        self.shutdown = Shutdown::Draining;
        self.driver.flush_input();
        self.pump();
    }

    fn stream_windows(
        &mut self,
        request: &AsrRequest,
    ) -> Result<(u32, Vec<NemoStreamingWindow>, usize), JsValue> {
        let generation = self.ports.lock().stream_generation;
        let key = request.streaming_session_key();
        let delta = is_nemotron_streaming_interim_request(request);
        if !delta
            || self
                .stream
                .as_ref()
                .is_none_or(|stream| stream.key != key || stream.generation != generation)
        {
            self.stream_id += 1;
            let latency = self
                .nemo_latency
                .ok_or_else(|| js_error("missing Nemotron latency"))?;
            let mut adapter = NemoStreamingAdapter::for_nemotron(latency);
            let source = if request.source_audio.is_empty() {
                &request.audio
            } else {
                &request.source_audio
            };
            let vads = if request.source_vad_results.is_empty() {
                &request.vad_results
            } else {
                &request.source_vad_results
            };
            adapter.start(asr_stream_config_for_source_audio(source, vads));
            self.stream = Some(BrowserStream {
                id: self.stream_id,
                generation,
                key,
                adapter,
            });
        }
        let stream = self.stream.as_mut().expect("stream is initialized");
        let id = stream.id;
        let mut windows = stream.adapter.push(&request.audio).map_err(js_error)?;
        if !delta {
            windows.extend(stream.adapter.finish().map_err(js_error)?);
        }
        let padding = stream.adapter.leading_padding_samples();
        if !delta {
            self.stream = None;
        }
        Ok((id, windows, padding))
    }

    fn pump(&mut self) {
        loop {
            self.driver.step();
            let (completed, queued) = {
                let ports = self.ports.lock();
                (!ports.completed.is_empty(), !ports.requests.is_empty())
            };
            if completed {
                continue;
            }
            if queued || !self.issued.is_empty() {
                break;
            }
            if !self.driver.has_pending_work() {
                if self.shutdown == Shutdown::Draining {
                    self.shutdown = Shutdown::Finished;
                    self.driver.finalize_open_turn_after_drain();
                    continue;
                }
                break;
            }
        }
    }
}

pub(crate) fn js_error(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

fn feature_payload(values: &[f32], frames: usize, transfer: &Array) -> Result<JsValue, JsValue> {
    let value = Object::new();
    let features = Float32Array::from(values);
    transfer.push(&features.buffer());
    Reflect::set(&value, &"frames".into(), &JsValue::from(frames as u32))?;
    Reflect::set(&value, &"features".into(), &features)?;
    Ok(value.into())
}
