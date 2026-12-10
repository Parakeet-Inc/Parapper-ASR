use crate::{
    AsrPrecision,
    asr::contracts::{KANARIA, REAZONSPEECH_INT8, RNNT_BLANK_TOKEN},
    decoder::reazon_hotword::FRAME_SHIFT_MS,
};
use anyhow::{Context, Result, anyhow, bail};
use ort::{session::Session, value::Outlet};
use std::{fs, path::Path};

/// `<blk>` is token 0 in every k2 stateless-transducer token table.
pub(super) const BLANK_ID: usize = KANARIA.blank_id;

const BLANK_TOKEN: &str = RNNT_BLANK_TOKEN;
const UNKNOWN_TOKEN: &str = "<unk>";
const SOS_EOS_TOKEN: &str = "<sos/eos>";

/// Artifact and vocabulary contract of one k2 stateless-transducer export.
///
/// `ReazonSpeech` K2 V2 and Kanaria share the tensor layout (`x`/`x_lens`
/// Kaldi fbank in, 512-wide encoder/decoder/joiner rows, a two-token predictor
/// context and 40 ms encoder frames). They differ in file names, token table
/// and the encoder outputs they declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TransducerContract {
    /// Model name used in every error message.
    pub(crate) label: &'static str,
    pub(crate) encoder_file: &'static str,
    pub(crate) decoder_file: &'static str,
    pub(crate) joiner_file: &'static str,
    pub(crate) tokens_file: &'static str,
    allow_encoder_features: bool,
    pub(super) initial_context: [i64; 2],
    /// `Some` pins the token table exactly; `None` takes its size and special
    /// token ids from the table itself.
    pub(crate) pinned_vocabulary: Option<PinnedVocabulary>,
}

/// Token table size and special ids a pinned release must reproduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PinnedVocabulary {
    pub(crate) size: usize,
    pub(crate) unknown_id: usize,
    pub(crate) sos_eos_id: usize,
}

/// The pinned `ReazonSpeech` K2 V2 export at one precision.
pub(super) fn reazon_contract(precision: AsrPrecision) -> TransducerContract {
    let (encoder_file, decoder_file, joiner_file) = model_files(precision);
    TransducerContract {
        label: "ReazonSpeech",
        encoder_file,
        decoder_file,
        joiner_file,
        tokens_file: "tokens.txt",
        allow_encoder_features: false,
        initial_context: REAZONSPEECH_INT8.initial_context,
        pinned_vocabulary: Some(PinnedVocabulary {
            size: 5_224,
            unknown_id: 5_222,
            sos_eos_id: 5_223,
        }),
    }
}

pub(crate) const KANARIA_REQUIRED_FILES: &[&str] = &KANARIA.files.required();

pub(super) fn kanaria_contract() -> TransducerContract {
    TransducerContract {
        label: "Kanaria",
        encoder_file: KANARIA.files.encoder,
        decoder_file: KANARIA.files.decoder,
        joiner_file: KANARIA.files.joiner,
        tokens_file: KANARIA.files.tokens,
        allow_encoder_features: true,
        initial_context: KANARIA.initial_context,
        pinned_vocabulary: None,
    }
}

/// A loaded `tokens.txt`, with the special ids found by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TokenTable {
    pub(super) tokens: Vec<String>,
    pub(super) unknown_id: usize,
}

#[must_use]
pub fn required_model_file_names(precision: AsrPrecision) -> &'static [&'static str] {
    match precision {
        AsrPrecision::Int8 => const { &REAZONSPEECH_INT8.files.required() },
        AsrPrecision::Int8Float32 => &[
            "encoder-epoch-99-avg-1.int8.onnx",
            "decoder-epoch-99-avg-1.onnx",
            "joiner-epoch-99-avg-1.int8.onnx",
            "tokens.txt",
        ],
        AsrPrecision::Float32 => &[
            "encoder-epoch-99-avg-1.onnx",
            "decoder-epoch-99-avg-1.onnx",
            "joiner-epoch-99-avg-1.onnx",
            "tokens.txt",
        ],
    }
}

fn model_files(precision: AsrPrecision) -> (&'static str, &'static str, &'static str) {
    let files = required_model_file_names(precision);
    (files[0], files[1], files[2])
}

pub(super) fn load_tokens(path: &Path, contract: TransducerContract) -> Result<TokenTable> {
    let label = contract.label;
    let contents = fs::read_to_string(path)
        .with_context(|| format!("failed to read {label} tokens: {}", path.display()))?;
    parse_tokens(&contents, contract)
}

/// Parses `<token> <id>` lines (tab or space separated) into a contiguous
/// table. `<blk>` must be id 0; `<unk>` and `<sos/eos>` are found by name and
/// must each appear once. A pinned contract additionally fixes the table size
/// and where those two special tokens sit.
pub(super) fn parse_tokens(contents: &str, contract: TransducerContract) -> Result<TokenTable> {
    let label = contract.label;
    let pinned = contract.pinned_vocabulary;
    let mut tokens =
        vec![None; pinned.map_or_else(|| contents.lines().count(), |pinned| pinned.size)];
    for line in contents.lines() {
        let (token, raw_id) = line
            .rsplit_once('\t')
            .or_else(|| line.rsplit_once(' '))
            .ok_or_else(|| anyhow!("invalid {label} token line"))?;
        let id = raw_id.parse::<usize>()?;
        let slot = tokens
            .get_mut(id)
            .ok_or_else(|| anyhow!("{label} token id {id} exceeds vocabulary"))?;
        if slot.replace(token.to_string()).is_some() {
            bail!("duplicate {label} token id {id}");
        }
    }
    if tokens.is_empty() || tokens.iter().any(Option::is_none) {
        bail!("{label} token table is not contiguous");
    }
    let tokens = tokens.into_iter().flatten().collect::<Vec<_>>();
    let unique_id = |name: &str| {
        let mut ids = tokens
            .iter()
            .enumerate()
            .filter(|(_, token)| token.as_str() == name)
            .map(|(id, _)| id);
        match (ids.next(), ids.next()) {
            (Some(id), None) => Some(id),
            _ => None,
        }
    };
    let (Some(unknown_id), Some(sos_eos_id)) = (unique_id(UNKNOWN_TOKEN), unique_id(SOS_EOS_TOKEN))
    else {
        bail!("{label} special-token contract changed");
    };
    if tokens[BLANK_ID] != BLANK_TOKEN
        || unique_id(BLANK_TOKEN).is_none()
        || pinned.is_some_and(|pinned| {
            pinned.unknown_id != unknown_id || pinned.sos_eos_id != sos_eos_id
        })
    {
        bail!("{label} special-token contract changed");
    }
    Ok(TokenTable { tokens, unknown_id })
}

pub(super) fn validate_frame_shift_metadata(
    label: &str,
    frame_shift_ms: Option<&str>,
) -> Result<()> {
    match frame_shift_ms {
        None | Some("") => Ok(()),
        Some(value) if value.trim().parse::<u32>().ok() == Some(FRAME_SHIFT_MS) => Ok(()),
        Some(value) => {
            bail!("{label} encoder metadata frame_shift_ms is {value:?}, expected {FRAME_SHIFT_MS}")
        }
    }
}

pub(super) fn validate_contract(
    encoder: &Session,
    decoder: &Session,
    joiner: &Session,
    joiner_output_name: &str,
    contract: TransducerContract,
    vocab_size: usize,
) -> Result<()> {
    let label = contract.label;
    let encoder_inputs = encoder
        .inputs()
        .iter()
        .map(ort::value::Outlet::name)
        .collect::<Vec<_>>();
    let encoder_outputs = encoder
        .outputs()
        .iter()
        .map(ort::value::Outlet::name)
        .collect::<Vec<_>>();
    let joiner_inputs = joiner
        .inputs()
        .iter()
        .map(ort::value::Outlet::name)
        .collect::<Vec<_>>();
    let joiner_outputs = joiner
        .outputs()
        .iter()
        .map(ort::value::Outlet::name)
        .collect::<Vec<_>>();
    let decoder_inputs = decoder
        .inputs()
        .iter()
        .map(Outlet::name)
        .collect::<Vec<_>>();
    let decoder_outputs = decoder
        .outputs()
        .iter()
        .map(Outlet::name)
        .collect::<Vec<_>>();
    let recognized_encoder_outputs = encoder_outputs
        == [KANARIA.encoder_output, KANARIA.encoder_length_output]
        || (contract.allow_encoder_features
            && encoder_outputs
                == [
                    KANARIA.encoder_output,
                    KANARIA.encoder_length_output,
                    KANARIA.encoder_features_output,
                ]);
    if encoder_inputs != [KANARIA.feature_input, KANARIA.feature_length_input]
        || !recognized_encoder_outputs
        || decoder_inputs != [KANARIA.predictor_input]
        || decoder_outputs != [KANARIA.predictor_output]
        || joiner_inputs != [KANARIA.encoder_output, KANARIA.predictor_output]
        || joiner_outputs != [joiner_output_name]
    {
        bail!(
            "{label} ONNX I/O contract changed: encoder={encoder_inputs:?}->{encoder_outputs:?}, decoder={decoder_inputs:?}->{decoder_outputs:?}, joiner={joiner_inputs:?}->{joiner_outputs:?}"
        );
    }
    validate_frame_shift_metadata(
        label,
        encoder.metadata()?.custom("frame_shift_ms").as_deref(),
    )?;
    let decoder_metadata = decoder.metadata()?;
    let context_size = decoder_metadata.custom("context_size");
    let declared_vocab_size = decoder_metadata.custom("vocab_size");
    if context_size.as_deref() != Some("2")
        || declared_vocab_size.as_deref() != Some(vocab_size.to_string().as_str())
    {
        bail!(
            "{label} decoder metadata changed: context_size={context_size:?}, vocab_size={declared_vocab_size:?} (tokens: {vocab_size})"
        );
    }
    Ok(())
}
