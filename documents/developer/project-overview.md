# プロジェクト全体像

<!-- cspell:words parapper YNC ASR SLI TD -->

Parapper は Rust + TypeScript + Tauri で構成されています。
TypeScript の UI から Tauri command を呼び、Rust backend が音声入力、認識、翻訳、読み上げ、外部連携を処理します。

UI は設定と実行状態の表示に集中し、認識後の配送やキュー方針は Rust 側の各モジュールが持ちます。

## 全体像

```text
フロントエンド
  SettingsPanel
    ├─ 接続 / モデル設定 ───────────────┐
    ├─ VAD / ASR / ノイズ除去設定 ──────┼─ Tauri commands -> config / model / state
    ├─ 翻訳設定 ────────────────────────┤
    └─ 読み上げ設定 ────────────────────┘

  RuntimePanel
    ├─ 音声デバイス / 開始停止 ───────── commands -> state -> recognition
    ├─ RecognitionLog <──────────────── delivery::sinks::ui_event
    └─ TranslationSidePanel <─────────── translation::event

バックエンド
  音声入力
    -> recognition
    -> delivery
       ├─ UI への認識結果 event
       ├─ YNC text input
       ├─ 開発者向け HTTP event
       ├─ translation
       │   ├─ YNC plugin または local model
       │   ├─ 翻訳結果 event
       │   └─ 翻訳結果の読み上げを synthesis へ依頼
       └─ 認識結果の読み上げを synthesis へ依頼
           ├─ YNC speech
           └─ local TTS -> playback
```

バックエンドモジュールの詳細地図は [src-tauri/src/README.md](../../src-tauri/src/README.md) に置きます。
大きい領域の詳細は [recognition/README.md](../../src-tauri/src/recognition/README.md) と [synthesis/README.md](../../src-tauri/src/synthesis/README.md) を参照します。

## UI とバックエンドの対応

### アプリ全体

| フロントエンド    | ユーザーから見た役割                                 | バックエンド側の対応                                                 |
| ----------------- | ---------------------------------------------------- | -------------------------------------------------------------------- |
| `src/app.tsx`     | 画面全体の構成、表示言語、モデル状態に応じた開始可否 | `commands::get_config_presets`、設定とモデル状態を扱う hook          |
| `StatusBadges`    | 実行状態、接続状態、モデル状態の表示                 | `parapper://status`、`parapper://connection-state`、モデル状態       |
| `OnboardingModal` | 初回プリセット選択とモデルダウンロード               | `config/preset.rs`、command 経由の `model::ensure_models_downloaded` |

### 設定パネル

| UI tab / component          | 設定または操作                                                    | バックエンドの責務                                                     |
| --------------------------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `ConnectionSettings`        | YNC text input / plugin port、開発者向けHTTP・WebSocket接続       | `connect::ync::discovery`, `recognition::streaming`, `commands.rs`     |
| `ModelAssetsSettings`       | 必要なモデルの状態表示とダウンロード                              | `model/`, `commands.rs`                                                |
| `NoiseCancellationSettings` | ノイズ除去モデルと有効/無効                                       | `config/`, `audio::noise_cancellation`                                 |
| `VadSettings`               | VAD 閾値、Turn Detector の途中経過表示 / 完了判定タイミング       | `config/`, `parapper-stt-engine::{segmentation, turn}`                 |
| `AsrSettings`               | 確定用 / 途中表示用 ASR model、多言語 ASR、full ASR の再実行      | `config/`, `parapper-stt-engine::{asr, transcription, turn}`, `model/` |
| `TranslationSettings`       | YNC / local翻訳mapping、local翻訳HTTP listener                    | `config/`, `delivery::common::mapping`, `translation/`, `state/`       |
| `SpeechSettings`            | 読み上げ mapping、YNC talker、local TTS voice、出力デバイス、音量 | `config/`, `synthesis/{request,local}.rs`, `playback/`                 |
| `OtherSettings`             | preset、log 上限、reset                                           | `commands.rs`, `config/preset.rs`, `config/settings/`                  |
| `LicenseSettings`           | license 表示                                                      | フロントエンド側の表示データと bundled license metadata                |

### 実行パネル

| UI 領域                | バックエンドとのやり取り                 | イベント / コマンド                                               |
| ---------------------- | ---------------------------------------- | ----------------------------------------------------------------- |
| 入力デバイス選択       | 入力デバイス設定を保存                   | `save_config`                                                     |
| 認識の開始 / 停止      | 音声入力と認識 pipeline を開始または停止 | `start_recognition`, `stop_recognition`, `get_recognition_status` |
| 入力レベル表示         | 現在の入力音量                           | `parapper://input-level`                                          |
| VAD 状態表示           | 現在の speech/silence state              | `parapper://vad-state`                                            |
| `RecognitionLog`       | 認識結果の interim/final upsert          | `parapper://recognized-text`                                      |
| `TranslationSidePanel` | 翻訳結果の target-language upsert        | `parapper://translated-text`                                      |
| 読み上げ停止ボタン     | YNC plugin の speech queue を停止        | `neo_speech_stop`                                                 |
| 音声デバイス更新       | 入出力デバイス一覧を再取得               | `commands.rs` の audio device commands                            |

## 実行時の流れ

### 認識結果を UI に表示する流れ

```text
start_recognition command
  -> state/
  -> recognition::RunningRecognitionInput
     -> audio/input/ が PCM を取得
     -> control::input::RecognitionOuterLoop
        -> AudioInputProcessor / VAD
        -> control::driver::RecognitionDriver
        -> segmentation::flow::SegmentationFlow
        -> control::session::RecognitionSession
        -> transcription::flow / turn::flow
  -> delivery::dispatch_recognized_text
  -> parapper://recognized-text
```

### 認識結果を外部出力へ配送する流れ

```text
delivery::dispatch_recognized_text
  -> translation::submit_recognized_text
  -> synthesis::submit_recognized_text
  -> delivery::sinks::ui_event
  -> connect::YncTextInputTransport
  -> delivery::sinks::developer_http
```

`delivery` は配送先への fan-out を持ちますが、翻訳キュー、読み上げキュー、PCM 再生は持ちません。

### 翻訳と読み上げの流れ

```text
translation
  ├─ YNC translate provider
  └─ local translation provider
  -> parapper://translated-text
  -> synthesis for translated speech

synthesis
  ├─ YNC speech client
  └─ local TTS generation -> playback
```

YNC speech は外部プラグイン側にキューがあるため、Parapper 側では送信順を守ります。
ローカル TTS は voice 別に生成キューを持ち、PCM 再生だけを `playback/` で直列化します。

## Tauri 境界

### イベント

| イベント                             | 発行元                                 | UI の受け取り先             | 目的                                                                                        |
| ------------------------------------ | -------------------------------------- | --------------------------- | ------------------------------------------------------------------------------------------- |
| `parapper://status`                  | `commands.rs` / WebSocket backend      | runtime state               | idle / waiting / listening / draining / stopped / error                                     |
| `parapper://input-level`             | `audio/input/processing/capture_processor.rs` | `RuntimePanel`              | 入力レベル表示                                                                              |
| `parapper://vad-state`               | `recognition/input/source_loop.rs`             | runtime state               | speech/silence state                                                                        |
| `parapper://recognized-text`         | `delivery/sinks/ui_event.rs`           | `RecognitionLog`            | ASR text upsert。payload は `RecognitionSourceMeta` で turn / segment / revision を識別する |
| `parapper://translated-text`         | `translation/pipeline.rs`              | `TranslationSidePanel`      | translated text upsert                                                                      |
| `parapper://speech-request`          | `synthesis/dispatch.rs`                | runtime state               | speech accepted/failure、delay warning                                                      |
| `parapper://connection-state`        | delivery/connect checks                | `StatusBadges`              | 外部接続の availability                                                                     |
| `parapper://osc-mute-state`          | `delivery/sinks/vrchat_mute.rs`        | runtime state               | YNC送信前に確認したVRChat mute状態                                                          |
| `parapper://model-download-progress` | `model/manager/transfer.rs`             | onboarding/settings         | モデルダウンロード進捗                                                                      |
| `parapper://asr-missing`             | `recognition/events.rs`                | `RecognitionLog` warning    | `kind` で ASR / SLI / TD の missing model を区別する                                        |
| `parapper://error`                   | `error_event.rs`                       | notifications/runtime state | structured warning/error                                                                    |

### コマンド

| コマンド分類       | 例                                                                  | バックエンドの責務                        |
| ------------------ | ------------------------------------------------------------------- | ----------------------------------------- |
| 設定               | `get_config`, `save_config`, `reset_config`, preset commands        | `config/`, `commands.rs`                  |
| 実行状態           | `start_recognition`, `stop_recognition`, `get_recognition_status`   | `state/`, `recognition/`                  |
| モデル             | `get_model_status`, `download_models`, local model commands         | `model/`                                  |
| 翻訳HTTP listener  | `start_translation_http_listener`, `stop_translation_http_listener` | `state/`, `translation/http_server/`     |
| 音声ファイル / log | `save_recognition_csv`, `save_asr_input_wav`                        | `commands.rs`, `audio/`                   |
| YNC plugin         | `fetch_neo_voice_list`, `neo_speech_stop`, `neo_speech_test`        | `connect::ync`, `synthesis` config values |

Commands は UI と backend の薄い境界です。
認識、翻訳、読み上げ、外部連携の業務方針は `commands.rs` ではなく、それぞれの責務を持つ module に置きます。
