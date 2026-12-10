// Audio-sized tensor dimensions fit i64, and transcript timestamps use f32 seconds.
#![allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]

use std::{collections::HashMap, fs, path::Path};

use anyhow::{Context, Result, anyhow, bail};
use ort::{
    session::Session,
    value::{Tensor, TensorElementType, TensorRef, ValueType},
};
use protobuf::Message;

use super::onnx_proto::onnx::{GraphProto, ModelProto, TensorProto};

use crate::{
    AsrEngine, AsrLanguage, AsrModelConfig, AsrPrecision, AsrStreamConfig, AsrTranscript,
    StreamingSessionId,
    asr::contracts::{
        JAPANESE_NEMOTRON_LATENCIES_METADATA_KEY, JAPANESE_NEMOTRON_WINDOW_DIMENSION, NEMOTRON,
        NEMOTRON_ENCODER_SUBSAMPLING, NemotronContract, NemotronExport, NemotronPromptInput,
        OFFICIAL_NEMOTRON_BASE_LATENCY_MS, RNNT_BLANK_TOKEN,
    },
    decoder::{
        nemotron,
        rnnt::{RnntHypothesis, RnntNetwork, greedy_rnnt},
    },
    frontend::{NemoStreamingAdapter, NemoStreamingWindow},
    init_onnx_runtime,
};

const PREDICTOR_STATE_ELEMENTS: usize = NEMOTRON.predictor_layers * NEMOTRON.predictor_width;
const CACHE_TIME_ELEMENTS: usize =
    NEMOTRON.cache_layers * NEMOTRON.encoder_width * NEMOTRON.cache_time_frames;

#[derive(Debug, Clone, Copy)]
struct NemotronPromptIds {
    auto: i64,
    japanese: i64,
}

impl NemotronPromptIds {
    fn for_language(self, language_hint: Option<AsrLanguage>) -> i64 {
        match language_hint {
            Some(AsrLanguage::Japanese) => self.japanese,
            _ => self.auto,
        }
    }
}

pub struct NemotronOrtAsrEngine {
    encoder: Session,
    decoder: Session,
    joiner: Session,
    contract: NemotronContract,
    prompt_ids: Option<NemotronPromptIds>,
    tokens: Vec<String>,
    streams: HashMap<StreamingSessionId, StreamState>,
}

struct StreamState {
    adapter: NemoStreamingAdapter,
    cache_channel: Vec<f32>,
    cache_time: Vec<f32>,
    cache_channel_len: i64,
    prompt_id: Option<i64>,
    hypothesis: Option<RnntHypothesis<PredictorState>>,
}

impl StreamState {
    fn new(
        contract: NemotronContract,
        prompt_ids: Option<NemotronPromptIds>,
        config: AsrStreamConfig,
    ) -> Self {
        let mut adapter = NemoStreamingAdapter::for_nemotron(contract.latency);
        adapter.start(config);
        Self {
            adapter,
            cache_channel: vec![0.0; contract.cache_channel_shape().into_iter().product()],
            cache_time: vec![0.0; CACHE_TIME_ELEMENTS],
            cache_channel_len: 0,
            prompt_id: prompt_ids.map(|ids| ids.for_language(config.language_hint)),
            hypothesis: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct PredictorState {
    hidden: Vec<f32>,
    cell: Vec<f32>,
}

impl NemotronOrtAsrEngine {
    /// Loads a pinned streaming Nemotron export.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported model configuration, missing or invalid model
    /// artifacts, or an ONNX Runtime session initialization failure.
    pub fn new(
        model_dir: &Path,
        model_config: AsrModelConfig,
        precision: AsrPrecision,
        num_threads: i32,
    ) -> Result<Self> {
        let contract = NemotronContract::for_model_config(model_config)
            .ok_or_else(|| anyhow!("direct Nemotron backend does not support {model_config:?}"))?;
        if precision != AsrPrecision::Int8 {
            bail!("direct Nemotron backend only supports int8 exports");
        }
        let threads = usize::try_from(num_threads)
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| anyhow!("ASR thread count must be greater than zero"))?;
        let spec = contract.export.spec();
        let tokens = load_tokens(
            &model_dir.join(spec.files.tokens),
            spec.blank_id,
            spec.vocabulary_size,
        )?;
        init_onnx_runtime();
        let encoder = load_encoder_session(
            &model_dir.join(spec.files.encoder),
            threads,
            "Nemotron encoder",
            contract,
        )?;
        let decoder = load_session(&model_dir.join(spec.files.decoder), 1, "Nemotron predictor")?;
        let joiner = load_session(&model_dir.join(spec.files.joiner), 1, "Nemotron joiner")?;
        let prompt_ids = validate_contract(&encoder, &decoder, &joiner, contract, tokens.len())?;
        Ok(Self {
            encoder,
            decoder,
            joiner,
            contract,
            prompt_ids,
            tokens,
            streams: HashMap::new(),
        })
    }

    fn decode_windows(
        &mut self,
        state: &mut StreamState,
        windows: Vec<NemoStreamingWindow>,
    ) -> Result<()> {
        for window in windows {
            let signal = Tensor::from_array((
                vec![1_i64, NEMOTRON.feature_bins as i64, window.frames as i64],
                window.values,
            ))?;
            let length = Tensor::from_array((vec![1_i64], vec![window.frames as i64]))?;
            let channel = TensorRef::from_array_view((
                self.contract.cache_channel_shape(),
                state.cache_channel.as_slice(),
            ))?;
            let time = TensorRef::from_array_view((
                [
                    1_usize,
                    NEMOTRON.cache_layers,
                    NEMOTRON.encoder_width,
                    NEMOTRON.cache_time_frames,
                ],
                state.cache_time.as_slice(),
            ))?;
            let channel_len = Tensor::from_array((vec![1_i64], vec![state.cache_channel_len]))?;
            let outputs = if let Some(prompt_id) = state.prompt_id {
                let prompt = Tensor::from_array((vec![1_i64], vec![prompt_id]))?;
                self.encoder.run(ort::inputs![
                    NEMOTRON.encoder.features => signal,
                    NEMOTRON.encoder.length => length,
                    NEMOTRON.encoder.channel_cache => channel,
                    NEMOTRON.encoder.time_cache => time,
                    NEMOTRON.encoder.channel_cache_length => channel_len,
                    NEMOTRON.encoder.prompt => prompt,
                ])?
            } else {
                self.encoder.run(ort::inputs![
                    NEMOTRON.encoder.features => signal,
                    NEMOTRON.encoder.length => length,
                    NEMOTRON.encoder.channel_cache => channel,
                    NEMOTRON.encoder.time_cache => time,
                    NEMOTRON.encoder.channel_cache_length => channel_len,
                ])?
            };
            let (shape, encoded) = outputs
                .get(NEMOTRON.encoder.encoded)
                .ok_or_else(|| anyhow!("Nemotron encoder did not return outputs"))?
                .try_extract_tensor::<f32>()?;
            if shape.len() != 3 || shape[0] != 1 || shape[1] != NEMOTRON.encoder_width as i64 {
                bail!("unexpected Nemotron encoder output shape: {shape:?}");
            }
            let all_frames = usize::try_from(shape[2]).context("invalid Nemotron output frames")?;
            let frames = extract_i64(&outputs, NEMOTRON.encoder.encoded_length)?
                .first()
                .copied()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| anyhow!("invalid Nemotron encoded length"))?;
            if frames == 0 || frames > all_frames {
                bail!("Nemotron encoded length {frames} exceeds {all_frames}");
            }
            let mut trimmed = vec![0.0; NEMOTRON.encoder_width * frames];
            for feature in 0..NEMOTRON.encoder_width {
                trimmed[feature * frames..(feature + 1) * frames]
                    .copy_from_slice(&encoded[feature * all_frames..feature * all_frames + frames]);
            }
            let next_channel = extract_f32(
                &outputs,
                NEMOTRON.encoder.next_channel_cache,
                self.contract.cache_channel_shape().into_iter().product(),
            )?;
            let next_time = extract_f32(
                &outputs,
                NEMOTRON.encoder.next_time_cache,
                CACHE_TIME_ELEMENTS,
            )?;
            let next_channel_len =
                extract_i64(&outputs, NEMOTRON.encoder.next_channel_cache_length)?
                    .first()
                    .copied()
                    .ok_or_else(|| anyhow!("empty Nemotron cache length"))?;
            drop(outputs);
            state.cache_channel = next_channel;
            state.cache_time = next_time;
            state.cache_channel_len = next_channel_len;

            let mut network = OrtRnntNetwork {
                decoder: &mut self.decoder,
                joiner: &mut self.joiner,
                vocabulary_size: self.tokens.len(),
            };
            state.hypothesis = Some(greedy_rnnt(
                &mut network,
                &trimmed,
                frames,
                NEMOTRON.encoder_width,
                self.contract.export.spec().blank_id,
                NEMOTRON.max_symbols_per_frame,
                state.hypothesis.take(),
            )?);
        }
        Ok(())
    }

    fn transcript(&self, state: &StreamState) -> Result<AsrTranscript> {
        let Some(hypothesis) = &state.hypothesis else {
            return Ok(AsrTranscript::from_text(""));
        };
        let mut transcript = nemotron::transcript(&self.tokens, hypothesis)?;
        // Preserve the host's historical guard: some model exports already
        // report source-relative timestamps, so only compensate a transcript
        // whose first token is plausibly still on the synthetic prefix.
        let leading_padding_sec = state.adapter.leading_padding_samples() as f32 / 16_000.0;
        if leading_padding_sec > 0.0
            && transcript
                .tokens
                .first()
                .and_then(|token| token.start_sec)
                .is_some_and(|first| first >= leading_padding_sec * 0.8)
        {
            for token in &mut transcript.tokens {
                if let Some(timestamp) = &mut token.start_sec {
                    *timestamp = (*timestamp - leading_padding_sec).max(0.0);
                }
            }
        }
        Ok(transcript)
    }
}

impl AsrEngine for NemotronOrtAsrEngine {
    fn recognize(&mut self, samples: &[f32]) -> Result<AsrTranscript> {
        let session = StreamingSessionId::new(u64::MAX, None);
        self.start_stream(session, AsrStreamConfig::default())?;
        let result = self.push_stream(session, samples);
        if result.is_err() {
            self.cancel_stream(session);
            return result;
        }
        self.finish_stream(session)
    }

    fn start_stream(&mut self, session: StreamingSessionId, config: AsrStreamConfig) -> Result<()> {
        if self.streams.contains_key(&session) {
            bail!("Nemotron stream {session:?} is already started");
        }
        self.streams.insert(
            session,
            StreamState::new(self.contract, self.prompt_ids, config),
        );
        Ok(())
    }

    fn push_stream(
        &mut self,
        session: StreamingSessionId,
        samples: &[f32],
    ) -> Result<AsrTranscript> {
        let mut state = self
            .streams
            .remove(&session)
            .ok_or_else(|| anyhow!("Nemotron stream {session:?} is not started"))?;
        let result = (|| {
            let windows = state.adapter.push(samples)?;
            self.decode_windows(&mut state, windows)?;
            self.transcript(&state)
        })();
        self.streams.insert(session, state);
        result
    }

    fn finish_stream(&mut self, session: StreamingSessionId) -> Result<AsrTranscript> {
        let state = self
            .streams
            .remove(&session)
            .ok_or_else(|| anyhow!("Nemotron stream {session:?} is not started"))?;
        let mut state = state;
        let windows = state.adapter.finish()?;
        self.decode_windows(&mut state, windows)?;
        self.transcript(&state)
    }

    fn cancel_stream(&mut self, session: StreamingSessionId) {
        self.streams.remove(&session);
    }

    fn cancel_all_streams(&mut self) {
        self.streams.clear();
    }
}

struct OrtRnntNetwork<'a> {
    decoder: &'a mut Session,
    joiner: &'a mut Session,
    vocabulary_size: usize,
}

impl RnntNetwork for OrtRnntNetwork<'_> {
    type State = PredictorState;

    fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    fn initial_state(&self) -> Self::State {
        PredictorState {
            hidden: vec![0.0; PREDICTOR_STATE_ELEMENTS],
            cell: vec![0.0; PREDICTOR_STATE_ELEMENTS],
        }
    }

    fn predictor(&mut self, token: usize, state: &Self::State) -> Result<(Vec<f32>, Self::State)> {
        let targets = Tensor::from_array((
            vec![1_i64, 1],
            vec![i32::try_from(token).context("Nemotron token exceeds i32")?],
        ))?;
        let target_length = Tensor::from_array((vec![1_i64], vec![1_i32]))?;
        let hidden = Tensor::from_array((
            vec![
                NEMOTRON.predictor_layers as i64,
                1,
                NEMOTRON.predictor_width as i64,
            ],
            state.hidden.clone(),
        ))?;
        let cell = Tensor::from_array((
            vec![
                NEMOTRON.predictor_layers as i64,
                1,
                NEMOTRON.predictor_width as i64,
            ],
            state.cell.clone(),
        ))?;
        let outputs = self.decoder.run(ort::inputs![
            NEMOTRON.predictor.token => targets,
            NEMOTRON.predictor.length => target_length,
            NEMOTRON.predictor.hidden => hidden,
            NEMOTRON.predictor.cell => cell,
        ])?;
        Ok((
            extract_f32(
                &outputs,
                NEMOTRON.predictor.prediction,
                NEMOTRON.predictor_width,
            )?,
            PredictorState {
                hidden: extract_f32(
                    &outputs,
                    NEMOTRON.predictor.next_hidden,
                    PREDICTOR_STATE_ELEMENTS,
                )?,
                cell: extract_f32(
                    &outputs,
                    NEMOTRON.predictor.next_cell,
                    PREDICTOR_STATE_ELEMENTS,
                )?,
            },
        ))
    }

    fn joiner(&mut self, encoder_frame: &[f32], predictor: &[f32]) -> Result<Vec<f32>> {
        let encoder = Tensor::from_array((
            vec![1_i64, NEMOTRON.encoder_width as i64, 1],
            encoder_frame.to_vec(),
        ))?;
        let decoder = Tensor::from_array((
            vec![1_i64, NEMOTRON.predictor_width as i64, 1],
            predictor.to_vec(),
        ))?;
        let outputs = self.joiner.run(ort::inputs![
            NEMOTRON.joiner.encoded => encoder,
            NEMOTRON.joiner.prediction => decoder,
        ])?;
        extract_f32(&outputs, NEMOTRON.joiner.logits, self.vocabulary_size)
    }
}

fn extract_f32(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    elements: usize,
) -> Result<Vec<f32>> {
    let (_, values) = outputs
        .get(name)
        .ok_or_else(|| anyhow!("Nemotron session did not return {name}"))?
        .try_extract_tensor::<f32>()?;
    if values.len() != elements {
        bail!(
            "Nemotron output {name} has {} elements, expected {elements}",
            values.len()
        );
    }
    Ok(values.to_vec())
}

fn extract_i64(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> Result<Vec<i64>> {
    Ok(outputs
        .get(name)
        .ok_or_else(|| anyhow!("Nemotron session did not return {name}"))?
        .try_extract_tensor::<i64>()?
        .1
        .to_vec())
}

fn load_session(path: &Path, threads: usize, label: &str) -> Result<Session> {
    if !path.is_file() {
        bail!("{label} file not found: {}", path.display());
    }
    Session::builder()
        .map_err(|error| anyhow!("failed to create {label} builder: {error}"))?
        .with_intra_threads(threads)
        .map_err(|error| anyhow!("failed to configure {label} threads: {error}"))?
        .with_inter_threads(1)
        .map_err(|error| anyhow!("failed to configure {label} inter-op threads: {error}"))?
        .commit_from_file(path)
        .map_err(|error| anyhow!("failed to load {label} {}: {error}", path.display()))
}

fn load_encoder_session(
    path: &Path,
    threads: usize,
    label: &str,
    contract: NemotronContract,
) -> Result<Session> {
    if !path.is_file() {
        bail!("{label} file not found: {}", path.display());
    }
    let mut builder = Session::builder()
        .map_err(|error| anyhow!("failed to create {label} builder: {error}"))?
        .with_intra_threads(threads)
        .map_err(|error| anyhow!("failed to configure {label} threads: {error}"))?
        .with_inter_threads(1)
        .map_err(|error| anyhow!("failed to configure {label} inter-op threads: {error}"))?;
    if contract.export == NemotronExport::JapaneseFineTuned {
        // Specialize the graph before ORT optimizes it. Every encoder window in
        // this session uses the width selected by the ASR configuration.
        builder = builder
            .with_dimension_override(
                JAPANESE_NEMOTRON_WINDOW_DIMENSION,
                i64::try_from(contract.latency.window_frames)?,
            )
            .map_err(|error| anyhow!("failed to specialize {label} input width: {error}"))?;
    }
    if contract.export == NemotronExport::JapaneseFineTuned
        || contract.latency.milliseconds == OFFICIAL_NEMOTRON_BASE_LATENCY_MS
    {
        return builder
            .commit_from_file(path)
            .map_err(|error| anyhow!("failed to load {label} {}: {error}", path.display()));
    }

    // Every latency in a family deliberately shares its 560 ms distribution.
    // Only NeMo's four latency-derived constants and descriptive metadata differ,
    // so patch those values in memory instead of downloading duplicate archives.
    let bytes = fs::read(path).with_context(|| {
        format!(
            "failed to read {label} for latency selection: {}",
            path.display()
        )
    })?;
    let mut model = ModelProto::parse_from_bytes(&bytes)
        .with_context(|| format!("failed to parse {label} ONNX: {}", path.display()))?;
    patch_encoder_latency(&mut model, contract)?;
    let bytes = model
        .write_to_bytes()
        .context("failed to serialize latency-adjusted Nemotron encoder")?;
    builder.commit_from_memory(&bytes).map_err(|error| {
        anyhow!(
            "failed to load latency-adjusted {label} {}: {error}",
            path.display()
        )
    })
}

fn patch_encoder_latency(model: &mut ModelProto, contract: NemotronContract) -> Result<()> {
    let chunk_frames = contract.latency.shift_frames / NEMOTRON_ENCODER_SUBSAMPLING;
    let left_chunks = contract.export.spec().cache_channel_frames / chunk_frames;
    let graph = model
        .graph
        .as_mut()
        .context("Nemotron encoder ONNX has no graph")?;

    set_constant_input_i32(graph, "/Div", 1, i32::try_from(chunk_frames)?)?;
    set_constant_input_i64(graph, "/LessOrEqual", 1, i64::try_from(left_chunks)?)?;
    set_constant_input_i64(graph, "/Clip_2", 2, i64::try_from(chunk_frames)?)?;
    set_constant_input_i64(graph, "/Slice_6", 2, i64::try_from(chunk_frames)?)?;

    for (key, value) in [
        ("window_size", contract.latency.window_frames.to_string()),
        ("chunk_size_ms", contract.latency.milliseconds.to_string()),
        ("chunk_shift", contract.latency.shift_frames.to_string()),
    ] {
        let property = model
            .metadata_props
            .iter_mut()
            .find(|property| property.key == key)
            .with_context(|| format!("Nemotron encoder metadata {key} is missing"))?;
        property.value = value;
    }
    Ok(())
}

fn set_constant_input_i32(
    graph: &mut GraphProto,
    consumer_name: &str,
    input_index: usize,
    value: i32,
) -> Result<()> {
    let tensor = constant_input_tensor(graph, consumer_name, input_index)?;
    if tensor.data_type != 6 {
        bail!("Nemotron constant for {consumer_name} is not int32");
    }
    tensor.raw_data = value.to_le_bytes().to_vec();
    tensor.int32_data.clear();
    Ok(())
}

fn set_constant_input_i64(
    graph: &mut GraphProto,
    consumer_name: &str,
    input_index: usize,
    value: i64,
) -> Result<()> {
    let tensor = constant_input_tensor(graph, consumer_name, input_index)?;
    if tensor.data_type != 7 {
        bail!("Nemotron constant for {consumer_name} is not int64");
    }
    tensor.raw_data = value.to_le_bytes().to_vec();
    tensor.int64_data.clear();
    Ok(())
}

fn constant_input_tensor<'a>(
    graph: &'a mut GraphProto,
    consumer_name: &str,
    input_index: usize,
) -> Result<&'a mut TensorProto> {
    let input = graph
        .node
        .iter()
        .find(|node| node.name == consumer_name)
        .with_context(|| format!("Nemotron encoder node {consumer_name} is missing"))?
        .input
        .get(input_index)
        .with_context(|| format!("Nemotron encoder node {consumer_name} input changed"))?
        .clone();
    let producer = graph
        .node
        .iter_mut()
        .find(|node| node.output.iter().any(|output| output == &input))
        .with_context(|| format!("Nemotron constant producer for {consumer_name} is missing"))?;
    if producer.op_type != "Constant" {
        bail!("Nemotron producer for {consumer_name} is not Constant");
    }
    producer
        .attribute
        .iter_mut()
        .find(|attribute| attribute.name == "value")
        .and_then(|attribute| attribute.t.as_mut())
        .with_context(|| format!("Nemotron constant tensor for {consumer_name} is missing"))
}

fn load_tokens(
    path: &Path,
    blank_id: usize,
    vocabulary_size: Option<usize>,
) -> Result<Vec<String>> {
    let contents = fs::read_to_string(path)
        .with_context(|| format!("failed to read Nemotron tokens: {}", path.display()))?;
    let mut tokens = vec![None; vocabulary_size.unwrap_or_else(|| contents.lines().count())];
    for line in contents.lines() {
        let (token, raw_id) = line
            .rsplit_once(' ')
            .ok_or_else(|| anyhow!("invalid Nemotron token line"))?;
        let id = raw_id.parse::<usize>()?;
        let slot = tokens
            .get_mut(id)
            .ok_or_else(|| anyhow!("Nemotron token id {id} exceeds vocabulary"))?;
        if slot.replace(token.to_string()).is_some() {
            bail!("duplicate Nemotron token id {id}");
        }
    }
    if tokens.iter().any(Option::is_none) {
        bail!("Nemotron token table is not contiguous");
    }
    let tokens = tokens.into_iter().flatten().collect::<Vec<_>>();
    if tokens.get(blank_id).map(String::as_str) != Some(RNNT_BLANK_TOKEN) {
        bail!("Nemotron blank token must be <blk> at id {blank_id}");
    }
    Ok(tokens)
}

fn validate_contract(
    encoder: &Session,
    decoder: &Session,
    joiner: &Session,
    contract: NemotronContract,
    vocabulary_size: usize,
) -> Result<Option<NemotronPromptIds>> {
    let expects_prompt = contract.export.spec().prompt_input == NemotronPromptInput::Required;
    let expected_encoder_inputs = if expects_prompt { 6 } else { 5 };
    if encoder.inputs().len() != expected_encoder_inputs
        || encoder.outputs().len() != 5
        || decoder.inputs().len() != 4
        || decoder.outputs().len()
            != 3 + usize::from(contract.export.spec().predictor_length_output.is_some())
        || joiner.inputs().len() != 2
        || joiner.outputs().len() != 1
    {
        bail!("Nemotron ONNX I/O contract changed");
    }
    let metadata = encoder.metadata()?;
    if contract.export == NemotronExport::JapaneseFineTuned {
        validate_japanese_encoder(encoder, &metadata, contract, vocabulary_size)?;
        return Ok(None);
    }
    for (key, expected) in [
        ("window_size", contract.latency.window_frames.to_string()),
        ("chunk_shift", contract.latency.shift_frames.to_string()),
        (
            "subsampling_factor",
            NEMOTRON_ENCODER_SUBSAMPLING.to_string(),
        ),
        ("feat_dim", NEMOTRON.feature_bins.to_string()),
        ("pred_hidden", NEMOTRON.predictor_width.to_string()),
        ("cache_last_channel_dim1", NEMOTRON.cache_layers.to_string()),
        (
            "cache_last_channel_dim2",
            contract.export.spec().cache_channel_frames.to_string(),
        ),
        (
            "cache_last_channel_dim3",
            NEMOTRON.encoder_width.to_string(),
        ),
        ("cache_last_time_dim1", NEMOTRON.cache_layers.to_string()),
        ("cache_last_time_dim2", NEMOTRON.encoder_width.to_string()),
        (
            "cache_last_time_dim3",
            NEMOTRON.cache_time_frames.to_string(),
        ),
    ] {
        let actual = metadata.custom(key);
        if actual.as_deref() != Some(expected.as_str()) {
            bail!("Nemotron metadata {key} changed: expected {expected}, got {actual:?}");
        }
    }
    if expects_prompt {
        let auto = metadata
            .custom("auto_prompt_id")
            .context("Nemotron auto prompt metadata is missing")?
            .parse::<i64>()
            .context("Nemotron auto prompt metadata is invalid")?;
        let prompt_dictionary = metadata
            .custom("prompt_dictionary")
            .context("Nemotron prompt dictionary metadata is missing")?;
        let prompt_dictionary = serde_json::from_str::<HashMap<String, i64>>(&prompt_dictionary)
            .context("Nemotron prompt dictionary metadata is invalid")?;
        let dictionary_auto = prompt_dictionary
            .get("auto")
            .copied()
            .context("Nemotron prompt dictionary has no auto entry")?;
        if auto != dictionary_auto {
            bail!("Nemotron auto prompt metadata disagrees with its prompt dictionary");
        }
        let japanese = ["ja", "ja-JP", "ja-JA"]
            .into_iter()
            .find_map(|key| prompt_dictionary.get(key).copied())
            .context("Nemotron prompt dictionary has no Japanese entry")?;
        return Ok(Some(NemotronPromptIds { auto, japanese }));
    }
    Ok(None)
}

fn validate_japanese_encoder(
    encoder: &Session,
    metadata: &ort::session::ModelMetadata<'_>,
    contract: NemotronContract,
    vocabulary_size: usize,
) -> Result<()> {
    if let Some(supported) = metadata
        .custom(JAPANESE_NEMOTRON_LATENCIES_METADATA_KEY)
        .filter(|value| !value.is_empty())
    {
        let milliseconds = contract.latency.milliseconds;
        if !supported
            .split(',')
            .any(|value| value.parse::<u32>() == Ok(milliseconds))
        {
            bail!("Japanese Nemotron encoder does not support {milliseconds} ms");
        }
    } else {
        // Older Japanese exports are valid at the latency baked into the model.
        for (key, expected) in [
            ("chunk_size_ms", contract.latency.milliseconds.to_string()),
            ("window_size", contract.latency.window_frames.to_string()),
            ("chunk_shift", contract.latency.shift_frames.to_string()),
        ] {
            let actual = metadata.custom(key);
            if actual.as_deref() != Some(expected.as_str()) {
                bail!(
                    "Japanese Nemotron metadata {key} changed: expected {expected}, got {actual:?}"
                );
            }
        }
    }
    for (key, expected) in [
        ("blank_id", contract.export.spec().blank_id.to_string()),
        ("vocab_size", vocabulary_size.to_string()),
        ("prompt", "ja-JP".to_owned()),
    ] {
        let actual = metadata.custom(key);
        if actual.as_deref() != Some(expected.as_str()) {
            bail!("Japanese Nemotron metadata {key} changed: expected {expected}, got {actual:?}");
        }
    }
    for (name, expected) in [
        (
            NEMOTRON.encoder.features,
            vec![
                1,
                NEMOTRON.feature_bins as i64,
                contract.latency.window_frames as i64,
            ],
        ),
        (
            NEMOTRON.encoder.channel_cache,
            contract
                .cache_channel_shape()
                .map(|dimension| dimension as i64)
                .to_vec(),
        ),
        (
            NEMOTRON.encoder.time_cache,
            vec![
                1,
                NEMOTRON.cache_layers as i64,
                NEMOTRON.encoder_width as i64,
                NEMOTRON.cache_time_frames as i64,
            ],
        ),
    ] {
        let input = encoder
            .inputs()
            .iter()
            .find(|input| input.name() == name)
            .with_context(|| format!("Japanese Nemotron tensor {name} is missing"))?;
        if !matches!(
            input.dtype(),
            ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                if shape.as_ref() == expected.as_slice()
        ) {
            bail!("Japanese Nemotron tensor {name} must be float32 with shape {expected:?}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{AsrLanguage, AsrModel, AsrModelConfig};

    use super::{NemotronContract, NemotronPromptIds};

    #[test]
    fn local_japanese_nemotron_accepts_the_trained_vocabulary_with_blank_at_zero() {
        let tokens = std::env::temp_dir().join(format!(
            "parapper-nemotron-ja-tokens-{}.txt",
            std::process::id()
        ));
        std::fs::write(&tokens, "東京 2\n<blk> 0\nこんにちは 1\n").unwrap();
        let parsed = super::load_tokens(&tokens, 0, None);
        std::fs::remove_file(&tokens).unwrap();
        assert_eq!(parsed.unwrap(), ["<blk>", "こんにちは", "東京"]);
    }

    #[test]
    fn every_nemotron_family_supports_the_full_80_to_1120ms_latency_grid() {
        let cases = [
            (
                AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 80).unwrap(),
                17,
                8,
                false,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 160).unwrap(),
                25,
                16,
                false,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 320).unwrap(),
                41,
                32,
                false,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 560).unwrap(),
                65,
                56,
                false,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::NemotronSpeechStreamingEn0_6BInt8, 1120)
                    .unwrap(),
                121,
                112,
                false,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 80).unwrap(),
                17,
                8,
                true,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 160).unwrap(),
                25,
                16,
                true,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 320).unwrap(),
                41,
                32,
                true,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 560).unwrap(),
                65,
                56,
                true,
            ),
            (
                AsrModelConfig::nemotron(AsrModel::Nemotron3_5AsrStreaming0_6BInt8, 1120).unwrap(),
                121,
                112,
                true,
            ),
        ];

        for (model, window_frames, shift_frames, multilingual) in cases {
            let contract = NemotronContract::for_model_config(model).unwrap();
            assert_eq!(
                (
                    contract.latency.window_frames,
                    contract.latency.shift_frames
                ),
                (window_frames, shift_frames)
            );
            assert_eq!(
                contract.export.spec().cache_channel_frames,
                if multilingual { 56 } else { 70 }
            );
        }
    }

    #[test]
    fn multilingual_prompt_contract_uses_japanese_hint_and_defaults_to_auto() {
        let ids = NemotronPromptIds {
            auto: 101,
            japanese: 10,
        };
        assert_eq!(ids.for_language(None), 101);
        assert_eq!(ids.for_language(Some(AsrLanguage::Japanese)), 10);
        assert_eq!(ids.for_language(Some(AsrLanguage::English)), 101);
    }
}
