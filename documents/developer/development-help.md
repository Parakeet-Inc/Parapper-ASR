# 開発補助

<!-- cspell:words corpus dataset ENJP FLEURS getvoicelist ja_jp jvs parapper ReazonSpeech reqwest rustup Silero sherpa OSCQuery CTC UniDic vibrato rkyv Nemotron cargo-about -->

Parapper の開発手順、再現テスト、モック、lint、配布、モデル仕様をまとめます。
アプリ全体像は [project-overview.md](project-overview.md) を参照します。

## 開発環境

基準となるtoolchainは、Node.js 22.18以上、pnpm 9、Rust 1.90です。Node.jsの下限はcspell 10の実行条件です。Rustのversionはリポジトリ直下の [`rust-toolchain.toml`](../../rust-toolchain.toml) と `Cargo.toml` を正とします。OSごとのsystem dependencyは [Tauri v2 prerequisites](https://v2.tauri.app/start/prerequisites/) を導入してください。

`pnpm build`はRust依存licenseも生成するため、先に`cargo-about` 0.6.6を導入します。CIは公式Releaseからビルド済みバイナリを取得します。以下のローカル開発用コマンドはリポジトリrootで実行します。

```powershell
rustup toolchain install 1.90.0 --component rustfmt,clippy
cargo install cargo-about --version 0.6.6 --locked
pnpm install --frozen-lockfile
pnpm build
cargo test -p parapper
cargo check -p parapper
```

フロントエンドだけを起動する場合は`pnpm dev`、Tauriアプリを開発起動する場合は次を実行します。

```powershell
pnpm tauri dev
```

## 再現テストと診断

不具合を調べるときは、現象を再現できる単体テスト、統合寄りテスト、またはローカル診断コマンドを残しておくとレビューしやすくなります。特にゆかコネNEO連携、翻訳、読み上げ、ASR 入力のように外部プロセスやタイミングが絡む不具合は、外部アプリの設定不備と Parapper 側の遅延・キュー詰まりを切り分けられる形にします。

### ローカル dataset path

JVS / FLEURS-R を使う診断テストは、開発者ごとのローカル dataset path を git に含めないため、環境変数から参照します。リポジトリ root の [.env.example](../../.env.example) を `.env` にコピーし、自分の環境に合わせて書き換えます。`.env` は `.gitignore` の対象です。

```powershell
Copy-Item .env.example .env
```

設定する値:

- `JVS_ROOT`: JVS corpus の root。直下に `jvs001`, `jvs002`, ... があるディレクトリを指定する。
- `FLEURS_R_ROOT`: FLEURS-R の root。直下に `ja_jp`, `en_us`, ... があるディレクトリを指定する。
- `PARAPPER_MODELS_ROOT`: 任意。診断コマンドや real ASR test が参照するモデル root。未指定なら通常の app data 配下を使う。
- `PARAPPER_ASR_MODEL_DIR`: 任意。`verify_jvs_asr` で使う ReazonSpeech ASR model directory を明示したい場合だけ指定する。
- `PARAPPER_VAD_MODEL`: 任意。`verify_jvs_asr` で使う Silero VAD ONNX file を明示したい場合だけ指定する。

`src-tauri/src/recognition/tests` 配下の診断テストは、プロセス環境変数を優先し、未設定なら root `.env` または `src-tauri/.env` を読みます。`src-tauri/tests/jvs_asr.rs` と `verify_jvs_asr` は `real-asr-tests` feature が必要です。`verify_jvs_asr` はプロセス環境変数の `JVS_ROOT` を読むか、CLI の `--jvs-root PATH` で指定します。

```powershell
$env:JVS_ROOT = ".\datasets\jvs\jvs_ver1"
$env:FLEURS_R_ROOT = ".\datasets\fleurs-r"
cargo test -p parapper --features real-asr-tests -- --ignored --nocapture
cargo run -p parapper-diagnostics --features real-asr-tests --bin verify_jvs_asr -- --jvs-root $env:JVS_ROOT --max-speakers 1
```

## テスト用モック

Rust の単体テストで HTTP 連携を確認するときは [src-tauri/src/connect/test_support.rs](../../src-tauri/src/connect/test_support.rs) のモックを使います。

- `MockHttpServer`: ローカルの空きポートで HTTP サーバーを立て、受信したリクエスト本文を検証する。
- `TimedMockHttpServer`: 受信時刻つきでリクエストを記録する。遅いレスポンスを返しても、Parapper が次の翻訳・読み上げ POST を先に投げられているかを検証する。
- `json_response` / `text_response`: YNC プラグイン API や NEO text input API の簡易レスポンスを返す。
- `request_id_from_plugin_request`: YNC プラグイン形式の JSON から `id` を取り出し、連続リクエストの順序や取り違えを確認する。

期待したリクエスト数が重要なテストでは、受信できた 1 件だけで判断せず、`start_until_idle` や `try_recv_request` で余分な request が来ないことも確認します。Turn や翻訳/読み上げの順序を見るときは、表示用 id 文字列だけでなく `turn_id`、`turn_revision`、`segment_id` などの source metadata も検証対象にします。

外部プロセスとして手元で再現したい場合は、以下の診断用 bin を使います。

```powershell
cargo run -p parapper-diagnostics --bin mock_ync_server -- --port 18080 --translate-delay-ms 0 --speech-delay-ms 4000
cargo run -p parapper-diagnostics --bin replay_mock_recognition -- --port 18080 --count 4 --interval-ms 0
```

- `mock_ync_server`: YNC プラグイン API の簡易サーバー。`translate`, `translates`, `speech`, `speech.stop`, `speech.getvoicelist`, `version` を受け、受信時刻と operation/id/text/talker を標準出力に出す。`--translate-delay-ms` と `--speech-delay-ms` で遅いレスポンスを再現できる。
- `replay_mock_recognition`: 音声入力から ASR が返る前提をモックし、認識文、翻訳、読み上げ送信までをローカルで再生する。`--count` で連続発話、`--send-neo-text` で NEO text input API 送信、`--skip-translate` で翻訳なし読み上げを確認できる。
- `measure_ync_audio_latency`: 実際の YNC/読み上げ API に対して、送信から応答までの時間を測るための補助コマンド。

テストの配置目安:

- YNC プラグイン HTTP の送信形式、フォールバック禁止、遅い読み上げレスポンスの切り分け: [src-tauri/src/connect/ync/tests.rs](../../src-tauri/src/connect/ync/tests.rs)
- 認識結果から NEO/翻訳/読み上げへ配送する条件、連続発話、Namo 中途確定の回帰: [src-tauri/src/delivery/tests/](../../src-tauri/src/delivery/tests/)
- ASR入力、request/result workflow、streaming lifecycle: [crates/parapper-stt-engine/src](../../crates/parapper-stt-engine/src)
- VAD/Turn Detectorの区切り、完了、再開時のevent順序: [core_regression_tests](../../crates/parapper-stt-engine/src/core_regression_tests)
- desktopのmodel構築、worker、shutdown、Tauri event接続: [src-tauri/src/recognition](../../src-tauri/src/recognition)

## 整形 / 静的解析

TypeScript 側と Rust 側でそれぞれ用意してあります。CI でも format check を走らせているので、コミット前に通しておくのが無難です。

TypeScript / フロントエンド:

```powershell
pnpm format     # Prettier で src 配下と root の JSON を整形
pnpm lint       # ESLint (typescript-eslint, import, unused-imports)
pnpm spell      # cspell によるスペルチェック
```

Rust:

```powershell
pnpm rust:fmt   # cargo fmt -p parapper -- --check
pnpm rust:lint  # cargo clippy --all-targets --all-features -p parapper -- -D warnings
```

workspace の `[lints.clippy]` で `pedantic = "warn"` を有効化しているため、pedantic 系の指摘も `-D warnings` によりエラーになります。

設定ファイルは以下にあります。

- ESLint: [eslint.config.mjs](../../eslint.config.mjs)
- Prettier: `package.json` の `prettier` 既定設定 + `.prettierignore` 等(必要に応じて追加)
- cspell: [cspell.json](../../cspell.json)
- rustfmt / clippy: `cargo` 既定設定([rust-toolchain.toml](../../rust-toolchain.toml) でツールチェインを固定)

## ビルドと配布

GitHub Releaseに添付する配布物はWindows x64 MSIです。ローカルでMSIを作る前に、CIと同じMicrosoft公式ONNX Runtime 1.24.4のDLLを配置します。

```powershell
$runtimeDir = "onnxruntime-win-x64-1.24.4"
$runtimeRoot = "target/onnxruntime-prebuilt"
$archivePath = Join-Path $env:TEMP "parapper-onnxruntime.zip"
New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
curl.exe -L -f -o $archivePath "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/$runtimeDir.zip"
Expand-Archive -LiteralPath $archivePath -DestinationPath $runtimeRoot -Force
pnpm build:msi
```

`target/onnxruntime-prebuilt/onnxruntime-win-x64-1.24.4/lib`が存在しないままbundleすると、実行に必要なDLLがMSIへ含まれません。公開workflowでは公式release assetのsizeとSHA-256に加え、`onnxruntime.dll`と`onnxruntime_providers_shared.dll`も個別に検証します。

GitHub Actionsの`Build` workflowは、pull requestを開いたとき、再オープンしたとき、またはオープン中のpull requestのブランチを更新したときにMSIを作り、ActionsのArtifactsに保存します。Actionsの「Run workflow」から対象ブランチを選び、手動でも実行できます。配布時は対象バージョンのMSIをGitHub Releaseに添付します。

macOS向けのコードと`.app` bundle設定はありますが、公開workflowはmacOS artifactを生成しません。Apple Siliconでは、Microsoft公式ONNX Runtime 1.24.4のarm64 dylibを取得してから次の順でsource buildします。

```sh
export ONNXRUNTIME_PREBUILT_DIR="onnxruntime-osx-arm64-1.24.4"
mkdir -p target/onnxruntime-prebuilt
curl -L --fail -o /tmp/parapper-onnxruntime.tgz \
  "https://github.com/microsoft/onnxruntime/releases/download/v1.24.4/${ONNXRUNTIME_PREBUILT_DIR}.tgz"
tar -xzf /tmp/parapper-onnxruntime.tgz -C target/onnxruntime-prebuilt
./scripts/prepare-macos-runtime.sh
pnpm tauri build --config src-tauri/tauri.macos.conf.json
```

`ONNXRUNTIME_PREBUILT_DIR`は[`scripts/prepare-macos-runtime.sh`](../../scripts/prepare-macos-runtime.sh)に公式packageの配置先を伝えます。最後のコマンドは[`src-tauri/tauri.macos.conf.json`](../../src-tauri/tauri.macos.conf.json)に従って`.app`を生成します。署名とnotarizationはこの手順に含みません。YNC本体・pluginとVRChat OSCQueryの連携はmacOSでは無効で、翻訳と読み上げにはローカルbackendを使用します。

### Android APKのローカルビルド

WindowsでJDK、Android SDK、NDKを用意し、以下を実行します。SDKの場所は `ANDROID_HOME`、NDKの場所は `NDK_HOME` で指定できます。対応端末はAndroid 14（API 34）以降のarm64です。 [TauriのAndroid開発環境](https://v2.tauri.app/start/prerequisites/#android)

```powershell
pnpm install --frozen-lockfile
pnpm android:init --ci
pnpm android:check --locked
pnpm android:apk
```

APKは `src-tauri/gen/android/app/build/outputs/apk/` 以下に生成されます。

| コマンド | APK | 出力ファイル |
| --- | --- | --- |
| `pnpm android:apk` | 署名済みデバッグ版 | `universal/debug/app-universal-debug.apk` |
| `pnpm android:apk:release` | デバッグ鍵で署名した検証用リリース版 | `universal/release/app-universal-release-local.apk` |
| `pnpm android:build` | 未署名のリリース版 | `universal/release/app-universal-release-unsigned.apk` |

初回は `pnpm android:apk` でローカルのデバッグ鍵を作成します。署名済みのAPKを端末に転送して開くと、インストールできます。端末に求められたら、ファイルを開くアプリに「この提供元からのアプリを許可」を設定します。同じアプリを上書き更新するには、既存のAPKと同じ鍵で署名してください。一般配布用のAPKには配布用の署名鍵を使います。 [Androidの署名仕様](https://developer.android.com/studio/publish/app-signing)

スマートフォン、タブレット、Android TVでは、同じスマートフォン向け画面を表示します。認識の「スタート」を押すたびにマイク権限を確認します。Androidが許可ダイアログを表示できない場合は、「アプリの設定を開く」からマイクを許可して、もう一度スタートを押してください。

モデルとログはクラウドバックアップと端末間転送の対象外です。Androidではアプリ画面で認識を開始すると、マイク用フォアグラウンドサービスにより、ホームや別のアプリに移動しても認識が続きます。Android 13以降では通知の要否を確認し、「送る」を選んだ場合にAndroidの通知許可を求めます。許可されると通知欄に認識中の状態と最新の確定文の冒頭を表示し、ロック画面では状態だけを表示します。通知を拒否した場合も認識は続きます。認識を停止するか、履歴からParapperのタスクを閉じるとサービスも終了します。

### GitHub ActionsでAndroid APKを作る

`Android APK` workflowも`Build`と同じpull requestイベントで実行します。Ubuntuでarm64の署名済みデバッグAPKをビルドし、実行結果のArtifactsに保存します。Actionsの「Run workflow」から手動実行する場合は、`debug`（署名済みデバッグAPK）か`release`（未署名リリースAPK）を選べます。

GitHubホストのデバッグ鍵は実行ごとに変わり得ます。インストール済みAPKを上書きする場合は、そのAPKと同じ鍵で署名したものを使ってください。

## モデル仕様

モデルはアプリの初回ダウンロード機能で、Tauri の app data 配下に保存します。

- VAD: Silero VAD ONNX / ONNX Runtime
- ASR: ReazonSpeech K2 v2 / ONNX Runtime
- ASR: NeMo Parakeet TDT CTC 0.6B Ja 35000 int8 / ONNX Runtime
- ASR: NeMo Parakeet TDT 0.6B v2 int8 / ONNX Runtime
- ASR: NeMo Parakeet TDT 0.6B v3 int8 / ONNX Runtime
- interim ASR: Nemotron Speech Streaming 0.6B English 160 ms / 560 ms int8 / ONNX Runtime
- interim ASR: Nemotron 3.5 ASR Streaming 0.6B Multilingual 160 ms / 560 ms int8 / ONNX Runtime
- Turn Detector: Namo Turn Detector v1 (Japanese / English / Multilingual) / ONNX Runtime
- Japanese morph dictionary: UniDic CWJ 3.1.1 を vibrato rkyv 形式へ変換して grammar boundary 判定に使う
- local translation: LFM2-350M-ENJP-MT ONNX Community Q4 / CAT-Translate 0.8B ONNX Q4 block16 / ort
- noise cancellation: UL-UNAS / ort
- local TTS: Supertonic 2 / Supertonic 3 / Supertonic3 (quantized) / ONNX Runtime

ReazonSpeech K2 v2 は `int8`, `int8-fp32`, `float32` を選択できます。デフォルトは `int8-fp32` です。
NeMo Parakeet TDT / TDT CTC は `int8` のみを使用します。
Nemotronは途中表示専用で、確定用の`ASRモデル`とは別に選択します。
Turn Detector は `simple`, `morph`, `namo` から選択できます。`simple` は調整可能な無音時間で完了を判定します。`morph` は grammar boundary のみで判定します。`namo` は grammar boundary を優先し、`NormalEnd` や候補なしのときだけ Namo に最終判断させます。

## ライセンス生成

Rust 依存クレートのライセンス一覧は `pnpm generate-license` で `licenses/rust.json` に生成します。
