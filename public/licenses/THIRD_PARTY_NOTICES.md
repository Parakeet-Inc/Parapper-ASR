# Third-party notices

Parapper is licensed under the MIT License. The following notices cover upstream
software, reference implementations, and model artifacts used by or associated
with Parapper's ASR implementation. These notices do not change the license of
Parapper itself.

## Kanaria v1.0

[Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria) is distributed under
Apache-2.0. It was fine-tuned from
[ReazonSpeech k2 v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2)
(Reazon Human Interaction Lab, Apache-2.0), and an encoder branch was initialized
from [ModernBERT-Ja-70M](https://huggingface.co/sbintuitions/modernbert-ja-70m)
(Copyright (c) 2025 SB Intuitions, MIT). Kanaria is distributed in ONNX format.
The license texts are included at `hotword-reading/LICENSE-APACHE-2.0.txt` and
`asr/MIT-ModernBERT-Ja-70M.txt`.

## Nemotron 3.5 ASR Streaming Japanese

[Nemotron 3.5 ASR Streaming Japanese](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese)
is a Japanese fine-tune and ONNX conversion of
[NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
originally provided by NVIDIA Corporation. The OpenMDW-1.1 license is included
at `asr/OpenMDW-1.1.txt`.

## NVIDIA Parakeet TDT CTC 0.6B Ja

Parapper's Japanese Parakeet ONNX distribution is a modified export of
[NVIDIA Parakeet TDT CTC 0.6B Ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja),
licensed under CC-BY-4.0. Parapper re-exported the model to ONNX, separated and
shared the encoder between its CTC and TDT decoding paths, and quantized selected
weights for CPU inference.

## NVIDIA NeMo

[NVIDIA NeMo](https://github.com/NVIDIA/NeMo), licensed under Apache-2.0, is used
as the pinned behavioral reference for Parapper's independently implemented CTC,
TDT, and cache-aware streaming ASR paths. NeMo source code is not embedded in the
application.

## sherpa-onnx

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), licensed under Apache-2.0,
is the source of several model distributions used by Parapper and remains a
compatibility reference. Parapper executes ASR models directly with ONNX Runtime
and does not include sherpa-onnx as a runtime dependency.

## ONNX schema

Parapper generates its Rust protobuf bindings from the
[ONNX v1.20.1 schema](https://github.com/onnx/onnx/blob/v1.20.1/onnx/onnx.proto3),
licensed under Apache-2.0. The license is included at `onnx-schema/LICENSE`.

## static-embedding-japanese

[static-embedding-japanese](https://huggingface.co/hotchpotch/static-embedding-japanese),
licensed under MIT, is downloaded when the ReazonSpeech high-accuracy reranker is
used.
