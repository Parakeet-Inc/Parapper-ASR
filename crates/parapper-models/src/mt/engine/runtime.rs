use std::{borrow::Cow, collections::HashMap, path::Path};

use anyhow::{Context, Result, anyhow};
use ort::{
    memory::Allocator,
    session::{Session, SessionInputValue, SessionOutputs},
    value::{DynTensor, DynValue, Tensor, TensorElementType, ValueType},
};
use tokenizers::Tokenizer;

use crate::init_onnx_runtime;

use super::prompt::{
    local_translation_eos_token_id, local_translation_max_input_tokens, local_translation_prompt,
    trim_local_translation_output,
};
use crate::mt::{LocalTranslationModel, TranslationLanguage};

pub(super) const TOKENIZER_FILE_NAME: &str = "tokenizer.json";
const MAX_NEW_TOKENS: usize = 256;

pub(in crate::mt) struct LocalTranslationEngine {
    local_model: LocalTranslationModel,
    tokenizer: Tokenizer,
    session: Session,
    input_specs: Vec<OnnxInputSpec>,
}

#[derive(Clone)]
struct OnnxInputSpec {
    name: String,
    element_type: TensorElementType,
    shape: Vec<i64>,
}

pub(super) struct DecoderState {
    pub(super) past_values: HashMap<String, DynValue>,
    pub(super) total_sequence_len: usize,
}

struct DecoderStep {
    next_token: u32,
    state: DecoderState,
}

impl LocalTranslationEngine {
    pub(in crate::mt) fn load(
        model_dir: &Path,
        local_model: LocalTranslationModel,
    ) -> Result<Self> {
        Self::load_with_intra_threads(model_dir, local_model, 4)
    }

    pub(super) fn load_with_intra_threads(
        model_dir: &Path,
        local_model: LocalTranslationModel,
        intra_threads: usize,
    ) -> Result<Self> {
        init_onnx_runtime();
        let tokenizer_path = model_dir.join(TOKENIZER_FILE_NAME);
        let model_path = model_dir.join(local_model.onnx_file_name());
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|err| anyhow!("{err}"))
            .with_context(|| {
                format!(
                    "Failed to load local translation tokenizer: {}",
                    tokenizer_path.display()
                )
            })?;
        let session = Session::builder()
            .map_err(|err| anyhow!("Failed to create local translation session builder: {err}"))?
            .with_intra_threads(intra_threads)
            .map_err(|err| anyhow!("Failed to configure local translation session: {err}"))?
            .commit_from_file(&model_path)
            .map_err(|err| {
                anyhow!(
                    "Failed to load local translation ONNX model {}: {err}",
                    model_path.display()
                )
            })
            .with_context(|| {
                format!(
                    "Failed to load local translation ONNX model: {}",
                    model_path.display()
                )
            })?;
        let input_specs = session
            .inputs()
            .iter()
            .map(|input| {
                let ValueType::Tensor { ty, shape, .. } = input.dtype() else {
                    anyhow::bail!("Unsupported local translation input type: {}", input.name());
                };
                Ok(OnnxInputSpec {
                    name: input.name().to_string(),
                    element_type: *ty,
                    shape: shape.iter().copied().collect(),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        if !input_specs.iter().any(|input| input.name == "input_ids")
            || !input_specs
                .iter()
                .any(|input| input.name == "attention_mask")
        {
            anyhow::bail!("Local translation model is missing input_ids or attention_mask");
        }

        Ok(Self {
            local_model,
            tokenizer,
            session,
            input_specs,
        })
    }

    pub(in crate::mt) fn translate(
        &mut self,
        source_lang: TranslationLanguage,
        target_lang: TranslationLanguage,
        text: &str,
    ) -> Result<String> {
        if source_lang == target_lang {
            return Ok(text.to_string());
        }

        let prompt = local_translation_prompt(self.local_model, source_lang, target_lang, text);
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|err| anyhow!("{err}"))
            .context("Failed to tokenize local translation prompt")?;
        let prompt_token_ids = encoding.get_ids().to_vec();
        let max_input_tokens = local_translation_max_input_tokens(self.local_model);
        if prompt_token_ids.len() > max_input_tokens {
            anyhow::bail!(
                "Local translation prompt is too long: {} tokens > {}",
                prompt_token_ids.len(),
                max_input_tokens
            );
        }

        let mut generated_token_ids = Vec::new();
        let mut decoder_state = None;
        for _ in 0..MAX_NEW_TOKENS {
            let step = self.next_token(
                decoder_input_tokens(&prompt_token_ids, &generated_token_ids),
                decoder_state.as_ref(),
            )?;
            decoder_state = Some(step.state);
            if step.next_token == local_translation_eos_token_id(self.local_model) {
                break;
            }
            generated_token_ids.push(step.next_token);
        }

        let decoded = self
            .tokenizer
            .decode(&generated_token_ids, true)
            .map_err(|err| anyhow!("{err}"))
            .context("Failed to decode local translation output")?;
        Ok(trim_local_translation_output(self.local_model, &decoded))
    }

    fn next_token(
        &mut self,
        input_token_ids: &[u32],
        decoder_state: Option<&DecoderState>,
    ) -> Result<DecoderStep> {
        let total_sequence_len = decoder_total_sequence_len(input_token_ids.len(), decoder_state);
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(self.input_specs.len());
        for spec in &self.input_specs {
            let value =
                build_input_value(spec, input_token_ids, total_sequence_len, decoder_state)?;
            inputs.push((Cow::Owned(spec.name.clone()), value));
        }

        let mut outputs = self.session.run(inputs)?;
        if outputs.len() == 0 {
            anyhow::bail!("Local translation model did not return logits");
        }
        let next_token = {
            let logits = outputs.get("logits").unwrap_or(&outputs[0]);
            let (shape, values) = logits
                .try_extract_tensor::<f32>()
                .context("Failed to extract local translation logits")?;
            greedy_next_token(shape, values)?
        };
        let state =
            decoder_state_from_outputs(&mut outputs, &self.input_specs, total_sequence_len)?;
        Ok(DecoderStep { next_token, state })
    }
}

fn build_input_value<'a>(
    spec: &OnnxInputSpec,
    input_token_ids: &[u32],
    total_sequence_len: usize,
    decoder_state: Option<&'a DecoderState>,
) -> Result<SessionInputValue<'a>> {
    match spec.name.as_str() {
        "input_ids" => {
            let ids = input_token_ids
                .iter()
                .map(|token_id| i64::from(*token_id))
                .collect::<Vec<_>>();
            Ok(Tensor::from_array((vec![1_i64, input_token_ids.len() as i64], ids))?.into())
        }
        "attention_mask" => {
            let mask = vec![1_i64; total_sequence_len];
            Ok(Tensor::from_array((vec![1_i64, total_sequence_len as i64], mask))?.into())
        }
        name if name.starts_with("past_conv.") => {
            if let Some(state) = decoder_state {
                let value = state.past_values.get(name).ok_or_else(|| {
                    anyhow!("Local translation decoder cache is missing input {name}")
                })?;
                return Ok(value.into());
            }
            let shape = concrete_past_shape(&spec.shape, total_sequence_len, false);
            build_zero_tensor(spec.element_type, shape)
        }
        name if name.starts_with("past_key_values.") => {
            if let Some(state) = decoder_state {
                let value = state.past_values.get(name).ok_or_else(|| {
                    anyhow!("Local translation decoder cache is missing input {name}")
                })?;
                return Ok(value.into());
            }
            let shape = concrete_past_shape(&spec.shape, total_sequence_len, true);
            build_zero_tensor(spec.element_type, shape)
        }
        _ => anyhow::bail!("Unsupported local translation model input: {}", spec.name),
    }
}

pub(super) fn decoder_input_tokens<'a>(
    prompt_token_ids: &'a [u32],
    generated_token_ids: &'a [u32],
) -> &'a [u32] {
    generated_token_ids
        .last()
        .map_or(prompt_token_ids, std::slice::from_ref)
}

pub(super) fn decoder_total_sequence_len(
    input_token_count: usize,
    decoder_state: Option<&DecoderState>,
) -> usize {
    decoder_state.map_or(input_token_count, |state| {
        state.total_sequence_len + input_token_count
    })
}

fn decoder_state_from_outputs(
    outputs: &mut SessionOutputs<'_>,
    input_specs: &[OnnxInputSpec],
    total_sequence_len: usize,
) -> Result<DecoderState> {
    let mut past_values = HashMap::new();
    for spec in input_specs {
        let Some(output_name) = present_output_name_for_past_input(&spec.name) else {
            continue;
        };
        let value = outputs.remove(&output_name).ok_or_else(|| {
            anyhow!(
                "Local translation model did not return cache output {} for input {}; outputs: {}",
                output_name,
                spec.name,
                output_names(outputs)
            )
        })?;
        past_values.insert(spec.name.clone(), value);
    }

    if past_values.is_empty() {
        anyhow::bail!("Local translation model did not return any decoder cache outputs");
    }

    Ok(DecoderState {
        past_values,
        total_sequence_len,
    })
}

pub(super) fn present_output_name_for_past_input(input_name: &str) -> Option<String> {
    input_name
        .strip_prefix("past_conv.")
        .map(|rest| format!("present_conv.{rest}"))
        .or_else(|| {
            input_name
                .strip_prefix("past_key_values.")
                .map(|rest| format!("present.{rest}"))
        })
}

fn output_names(outputs: &SessionOutputs<'_>) -> String {
    outputs.keys().collect::<Vec<_>>().join(", ")
}

fn concrete_past_shape(template: &[i64], seq_len: usize, empty_sequence_dim: bool) -> Vec<i64> {
    template
        .iter()
        .enumerate()
        .map(|(index, dim)| {
            if *dim > 0 {
                *dim
            } else if index == 0 {
                1
            } else if empty_sequence_dim && index == 2 {
                0
            } else if !empty_sequence_dim && index == 2 {
                3
            } else {
                seq_len as i64
            }
        })
        .collect()
}

fn build_zero_tensor(
    element_type: TensorElementType,
    shape: Vec<i64>,
) -> Result<SessionInputValue<'static>> {
    match element_type {
        TensorElementType::Float16 | TensorElementType::Float32 => {
            Ok(DynTensor::new(&Allocator::default(), element_type, shape)?.into())
        }
        _ => anyhow::bail!("Unsupported local translation past tensor type: {element_type}"),
    }
}

pub(super) fn greedy_next_token(shape: &[i64], values: &[f32]) -> Result<u32> {
    let [_, sequence_len, vocab_size] = shape else {
        anyhow::bail!("Unexpected local translation logits shape: {shape:?}");
    };
    let sequence_len = usize::try_from(*sequence_len)
        .ok()
        .filter(|len| *len > 0)
        .ok_or_else(|| anyhow!("Unexpected local translation sequence length: {sequence_len}"))?;
    let vocab_size = usize::try_from(*vocab_size)
        .ok()
        .filter(|len| *len > 0)
        .ok_or_else(|| anyhow!("Unexpected local translation vocab size: {vocab_size}"))?;
    let start = (sequence_len - 1) * vocab_size;
    let logits = values
        .get(start..start + vocab_size)
        .ok_or_else(|| anyhow!("Local translation logits buffer is shorter than its shape"))?;
    logits
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(token_id, _)| token_id as u32)
        .ok_or_else(|| anyhow!("Local translation logits were empty"))
}
