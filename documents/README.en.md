[日本語](../README.md) | English | [Documentation index](./README.md)

# Parapper

<!-- cspell:words parapper Silero ReazonSpeech OSCQuery UNAS Supertonic CTC SpeechBrain VoxLingua Vibrato UniDic Nemotron ENJP OpenMDW ECAPA TDNN Paravo Zundamon VSeeFace VRSNS -->

Parapper is a desktop application that bundles voice AI running in real time on CPU and connects to a variety of other applications.

It supports [Yukarinette Connector NEO](https://nmori.github.io/yncneo-Docs/) ("YNC NEO" below) and helps you communicate in video streaming and VR social platforms.

## Demo

<https://github.com/user-attachments/assets/57383500-09a9-4668-953c-41a956db6971>

- [Paravo](https://parakeet-inc.com/paravo): recorded in real time while converting the voice to Zundamon.
- GPT5.4 nano is used for translation.
- Subtitles are displayed in OBS via [Yukarinette Connector NEO](https://nmori.github.io/yncneo-Docs/).
- The 3D model is the [official Mini Zundamon VRM avatar](https://tohozunko.booth.pm/items/7304529).
- [VSeeFace](https://www.vseeface.icu/) captures the 3D model's motion.

### Browser demo

Transcribe microphone audio on a PC or smartphone in a supported browser without downloading the app. Kanaria v1.0 produces final Japanese captions. Nemotron 3.5 Japanese produces interim captions in streaming mode with a default latency setting of 320 ms. [Parapper Browser on Hugging Face](https://huggingface.co/spaces/Parakeet-Inc/parapper-browser)

For microphone access or LAN captions, open the app directly using the link in the Space description.

## Features

Parapper aims to be easy to use in situations where it runs alongside other software on the same PC, such as streaming or VRChat.

- **Runs on CPU only**: Speech recognition, translation, and text-to-speech all work without a GPU, so it never competes for graphics performance with streaming software, games, or VRChat on the same PC.
- **Lightweight**: Memory and CPU usage are kept modest, so it stays out of the way of other software even when running in the background.
- **Works offline**: Once the models are downloaded, recognition and workflows that use local translation and local TTS run without a network connection.
- **Fast response**: The delay from the end of an utterance to the subtitle is short, making it easy to keep up the tempo of conversations and streams.
- **Subtitles flow while you speak**: Assign a streaming ASR model (Nemotron) for interim display, and captions update continuously while you are speaking, without waiting for silence.
- **Flexible turn detection**: In addition to silence detection (VAD), Turn Detectors can decide utterance completion from Japanese grammatical boundaries (Morph) or with an AI model (Namo), so subtitles are less likely to be cut off mid-sentence even if you pause briefly while speaking.
- **Multilingual**: ASR supports Japanese, English, and other languages including European ones. The UI is available in Japanese and English.
- **Ready-to-use presets**: Choose lightweight or streaming captions in Japanese or English, accurate Japanese captions, or local Japanese-to-English / English-to-Japanese translation captions.

The Japanese onboarding presets use Kanaria for final captions. All Japanese presets except Lightweight use Nemotron 3.5 Japanese for interim captions. The translation presets use CAT-Translate in both directions between Japanese and English.

## What it can do

- **Connect**: Send recognition, translation, and speech results to YNC NEO for stream subtitles and integration with other tools. Sending can be toggled automatically based on your VRChat mute state.
- **NC (noise cancellation)**: Suppresses noise from your microphone environment so recognition works on clean audio.
- **VAD / Turn Detector**: Detects whether you are speaking and decides where utterances end.
- **ASR (speech recognition)**: Transcribes your speech from the microphone in real time. A dedicated streaming ASR model can be combined for interim display.
- **MT (translation)**: Translates recognized sentences between Japanese and English. On desktop, you can choose the input profile and source language for each mapping. Each mapping can use either the YNC NEO translation plugin or a local model. Local translation can also be exposed to other apps through YNC Custom JSON and OpenAI-compatible localhost endpoints.
- **TTS (text-to-speech)**: Reads out recognition and translation results. On desktop, you can choose the input profile and language to read aloud.
- **LAN captions**: Receive captions on the desktop app from a browser or Android device on the same LAN. Generate the pairing QR code from the desktop app. [Pairing instructions](./developer/browser-release.md#pcへ字幕を送る)
- **More**: Save and switch per-use-case setting presets, keep recognition history, and review captured audio with the logging features.

## Supported models

When you pick a preset on first launch, the required models are downloaded automatically. Models are stored in the app's data directory and can be used offline afterwards.

- **ASR**: Japanese (Kanaria, ReazonSpeech K2 v2, NeMo Parakeet TDT CTC), English, and European multilingual models
- **Streaming ASR (for interim display)**: Nemotron 3.5 Japanese, Nemotron 3.5 Multilingual, and Nemotron English (optional)
- **VAD**: Speech segment detection
- **Turn Detector**: Utterance-completion models for Japanese / English / multilingual (optional)
- **Japanese morphological dictionary**: Japanese grammar boundary detection for Morph / Namo
- **Local translation**: Japanese⇔English models (LFM2-350M-ENJP-MT ONNX Community Q4 / CAT-Translate 0.8B ONNX Q4 block16) (optional)
- **Noise cancellation**: Lightweight NC model (optional)
- **Local TTS**: Multilingual speech synthesis models including Japanese and English (optional)

For model names and supported languages, see [how-to-use.md](./how-to-use.md) (Japanese).

## Installation

### Windows

Published Windows x64 `.msi` installers are available on the [Releases](https://github.com/Parakeet-Inc/Parapper-ASR/releases) page.

### Android

You can build an APK for arm64 devices running Android 14 (API 34) or later. Once you start microphone recognition in Parapper, it can continue while you use another app. [Android APK build instructions](./developer/development-help.md#android-apkのローカルビルド) (Japanese)

### macOS

The current release workflow does not publish a prebuilt macOS archive. macOS users must build the app from source; see the [development guide](./developer/development-help.md) (Japanese) for the supported toolchain and build boundary.

> YNC NEO integration (subtitle sending, translation plugin, speech plugin) is Windows-only. On macOS, use local translation and local TTS for translation and speech output.

### Upgrading from v0.5.1 to v0.6.0

Translation and text-to-speech mappings from v0.5.1 have an unassigned input source after upgrading. To use a mapping, select a profile or **All input sources** under **Input source (STT profile)** and save. The same applies to saved presets from v0.5.1.

Input gain settings above +20 dB are reduced to +20 dB on upgrade. If the settings file cannot be loaded at startup, Parapper backs it up and opens with default settings after showing a warning.

## Usage

1. Launch the app. The onboarding screen opens on first launch.
2. Choose the display language in `UIの使用言語 / UI language`.
3. Pick your first workflow in `Config preset` and press "Apply and download models".
   - Parapper downloads every asset required by the selected preset. Depending on its settings, this can include ASR, interim ASR, VAD, Turn Detector, the Japanese morphological dictionary, noise cancellation, local translation, and local TTS models.
   - Download size depends on the selected models. Japanese streaming captions download both Kanaria and Nemotron 3.5 Japanese on first use.
4. Select the input device on the main screen and check the input level.
5. Open the settings panel as needed and adjust `Connect` / `NC` / `VAD` / `ASR` / `MT` / `TTS` / `Other` / `License`.
6. Press "Start" to begin recognition.

For details on the Turn Detector, local translation server, YNC NEO, and VRChat integration, see [how-to-use.md](./how-to-use.md) (Japanese).

## For developers

For build instructions, distribution steps, and model details, see the [development guide](./developer/development-help.md) (Japanese).

For external integrations, see the [developer documentation](./developer/README.md), [Streaming Recognition Protocol v1](./developer/streaming-recognition-protocol-v1.md), and [security notes](./developer/security.md).

## Credits in streams and videos

This software is released under the MIT License.

If you use it in streams, videos, and similar content, a credit mention would be greatly appreciated and keeps us motivated.

## Related product: Paravo

[Paravo](https://parakeet-inc.com/paravo) is a lightweight, high-quality real-time AI voice changer developed by Parakeet Inc. Like Parapper, it runs on CPU only, with a focus on low latency and easy integration into streaming, gaming, and VRChat.

Combine them — "subtitles by Parapper, voice by Paravo" — to build a real-time streaming setup that runs entirely on CPU. See the [Paravo official page](https://parakeet-inc.com/paravo) for details.

## Licenses

- [Parapper](../LICENSE): MIT
- [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria): Apache-2.0
- [Nemotron 3.5 ASR Streaming Japanese v0.1](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese): OpenMDW-1.1
- [ReazonSpeech K2 v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2): Apache-2.0
- [Parapper NeMo Parakeet TDT CTC 0.6B Ja ONNX](https://huggingface.co/nadare/parakeet-tdt_ctc-0.6b-ja-onnx-dynamic-int8): CC-BY-4.0. Derived from [NVIDIA Parakeet TDT CTC 0.6B Ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja), with ONNX re-export, a shared encoder, and selected weight quantization.
- [NeMo Parakeet TDT 0.6B v2 int8](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8): CC-BY-4.0
- [NeMo Parakeet TDT 0.6B v3 int8](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8): CC-BY-4.0
- [NVIDIA NeMo](https://github.com/NVIDIA/NeMo): Apache-2.0 (behavioral reference for ASR; its source code is not embedded in the application)
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): Apache-2.0 (model distribution source and compatibility reference; not a runtime dependency)
- [Nemotron Speech Streaming 0.6B English](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b): NVIDIA Open Model License
- [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b): OpenMDW-1.1
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): MIT
- [Silero VAD](https://github.com/snakers4/silero-vad): MIT
- [Namo Turn Detector v1 Japanese](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Japanese): Apache-2.0
- [Namo Turn Detector v1 English](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-English): Apache-2.0
- [Namo Turn Detector v1 Multilingual](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Multilingual): Apache-2.0
- [SpeechBrain ECAPA-TDNN VoxLingua107](https://huggingface.co/drakulavich/SpeechBrain-coreml): Apache-2.0
- [Vibrato UniDic CWJ 3.1.1 dictionary](https://clrd.ninjal.ac.jp/unidic_archive/cwj/3.1.1/): BSD-3-Clause
- [UL-UNAS](https://github.com/Xiaobin-Rong/ul-unas): MIT
- [static-embedding-japanese](https://huggingface.co/hotchpotch/static-embedding-japanese): MIT
- [LFM2-350M-ENJP-MT ONNX (ONNX Community conversion)](https://huggingface.co/onnx-community/LFM2-350M-ENJP-MT-ONNX): LFM Open License v1.0 (base model: `LiquidAI/LFM2-350M-ENJP-MT`; annual revenue above US$10M requires a separate commercial license)
- [CAT-Translate 0.8B ONNX Q4 block16](https://huggingface.co/nadare/CAT-Translate-0.8b-onnx-q4-k-quant): MIT (base model: `cyberagent/CAT-Translate-0.8b`)
- [Supertonic 2](https://huggingface.co/Supertone/supertonic-2): OpenRAIL-M
- [Supertonic 3](https://huggingface.co/Supertone/supertonic-3): OpenRAIL-M
- [Supertonic 3 ONNX Q4](https://huggingface.co/nadare/supertonic-3-onnx-q4): OpenRAIL-M (unofficial quantized derivative)
- Built-in hotword reading dictionaries (SudachiDict Full/UniDic/NEologd and CMUdict): [NOTICE](../src-tauri/resources/hotword-reading/NOTICE.md), including Apache-2.0 and upstream attributions. The complete Apache-2.0 text is bundled with the application and available from Settings > Licenses.
- [JSUT corpus BASIC5000 text](https://sites.google.com/site/shinnosuketakamichi/publication/jsut): selected diagnostic references are attributed to Ryosuke Sonobe, Shinnosuke Takamichi, and Hiroshi Saruwatari under [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They are reproduced unmodified; no JSUT audio is included.
- See the [third-party notices](../public/licenses/THIRD_PARTY_NOTICES.md) for detailed upstream attribution and modification information.
