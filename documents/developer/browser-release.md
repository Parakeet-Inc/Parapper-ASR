# ブラウザ版の静的配信

ブラウザ版はHugging Face Static Spaceで配信し、マイクの音声をブラウザ内で認識します。「設定 → モデル」ではダウンロード前に残りの容量が表示されます。一度取得したモデルは同じ配信元で再利用されます。

「設定 → VAD」で分割（無音またはMorph）、途中表示のオン・オフ、発話開始と確定判定の時間を指定できます。シンプルモードでは、途中表示の無音時間も指定できます。「設定 → NC」でノイズキャンセリングのオン・オフと適用先を選べます。

「設定 → ASR」で高速・軽量（greedy）と高精度（幅4のビームサーチ）を選べます。高精度モードでは、表記・読み・スコアを登録したホットワードを使えます。日本語Nemotronの遅延は80、160、320、560、1120 msから選べます。既定値は320 msです。設定はブラウザに保存され、次回の認識開始時に反映されます。

音声入力側のWorkerは、NC・VADとPC版と共通の認識コアを進めます。推論は別のWorkerに1件ずつ渡します。発話が完了した場合、処理中のNemotronは現在のウィンドウまでで止め、確定の処理に進みます。

| 認識モード | 途中表示 | 確定 | 初回のモデル容量の目安 |
| --- | --- | --- | --- |
| 日本語シンプル | Kanaria v1.0 | Kanaria v1.0 | 約287 MB |
| 日本語ストリーミング | 日本語Nemotron v0.1 | Kanaria v1.0 | 約956 MB |

モデル公開後はログインなしで取得できます。表の容量には共通ランタイムを含みません。 [Kanaria](https://huggingface.co/Parakeet-Inc/kanaria) · [日本語Nemotron](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese)

初期設定はUL-UNASでノイズ抑制した音声をSilero VADへ、同じ時刻の元の音声をASRへ渡します。VADによる途中表示はONで、無音96 msを途中表示、無音320 msを確定判定、発話96 msを認識開始に使います。共有STTコアのMorph分割を有効にし、認識モデルが返すトークン時刻に基づいて分割します。

## ビルド

Node.js、pnpm、リポジトリで指定したRustツールチェーンを用意します。

```sh
pnpm install --frozen-lockfile
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.105 --locked
cargo install cargo-about --version 0.6.6 --locked
pnpm build:browser
node scripts/test-browser-core.mjs
```

- `VITE_PARAPPER_KANARIA_URL` に下記のKanaria RNN-Tファイルを配置したHugging Face `resolve/<revision>/<directory>/` URLを設定します。リポジトリ直下に配置した場合は `resolve/<revision>/` を指定します。`VITE_PARAPPER_KANARIA_BYTES` は4ファイルのバイト数の合計です。
- `VITE_PARAPPER_NEMOTRON_JA_URL` に、日本語チューニング版Nemotron 3.5の160 msキャッシュ付きRNNT書き出しを配置したHugging Face `resolve/<revision>/<directory>/` URLを設定します。`VITE_PARAPPER_NEMOTRON_JA_BYTES` は以下の4ファイルのバイト数の合計です。日本語プロンプトを入力として残したエクスポートには `VITE_PARAPPER_NEMOTRON_JA_PROMPT` で日本語のプロンプトIDを指定します。日本語固定のグラフではこの値は不要です。
- モデルURLを指定しない場合は、Kanaria v1.0 と日本語Nemotron v0.1 の固定リビジョンを使います。

日本語チューニング版Nemotronの配布版は `encoder.q8.onnx` と、FP32の `decoder.onnx`、`joiner.onnx` を使います。学習時の語彙とIDを保存し、`<blk>` のIDを含む `tokens.txt` とRNN-Tグラフを書き出します。

公式配布のKanariaと日本語Nemotronは、各リリースのディレクトリ直下から次のファイルを取得します。カスタムURLを指定する場合、Kanariaでは `tokens.txt` を直下に、3つのONNXファイルを `onnx/` に置きます。日本語Nemotronのカスタムエンコーダーは `encoder.int8.onnx` を使います。

- `tokens.txt`
- `encoder.q8.onnx`
- `decoder.onnx`
- `joiner.onnx`

## Hugging Faceへの配置

公開用の `Parakeet-Inc/parapper-browser` は `pnpm build:browser:public-space`
でビルドします。出力は `target/browser-public-space-dist/` です。公開用ビルドは
Kanaria v1.0 の配布重みで確定し、日本語ストリーミングの途中字幕を日本語
Nemotron v0.1 で表示します。各モデルは固定リビジョンの配布先から取得します。

1. 対象ビルドの出力ディレクトリの中身をStatic Spaceのルートに配置します。出力の `README.md` に、エントリーポイントとクロスオリジン分離のヘッダーを設定済みです。 [Hugging Face Static Spaces](https://huggingface.co/docs/hub/spaces-sdks-static)
2. マイクとLAN字幕連携を使うときは、SpaceのアプリURLを直接開きます。クロスオリジン分離が有効ならONNX Runtime Webは最大4スレッドで動作し、分離が無効なら1スレッドで動作します。 [Hugging Faceのヘッダー設定](https://huggingface.co/docs/hub/spaces-config-reference#custom_headers)
3. モデル選択、取得したモデルでの認識、停止後のマイク解放、Spaceを開き直したときのモデル再利用を確認します。

日本語Nemotronの共通エンコーダーは、NumPyとONNXが入った環境で `python scripts/export-nemotron-ja-session-encoder.py <160msのONNX> <出力ONNX>` を実行して作れます。ブラウザ版の日本語チューニング版を指定する場合は、出力を `encoder.int8.onnx` として配信します。Windows版とAndroid版は、Hugging Faceに配布する `onnx/v0_1/encoder.q8.onnx` をモデルダウンロードで取得し、`nemotron-ja-v0.1/encoder.int8.onnx` に保存します。各アプリは認識開始時に、選択した遅延の入力窓幅をONNX Runtimeセッションへ指定します。

ブラウザ版では共通エンコーダーで80、160、320、560、1120 msを選択できます。以前の配布モデルを保存している場合は、設定のモデル画面から現行モデルを取得してください。日本語チューニング版Nemotronの認識結果には `source_asr_model_export: "japaneseFineTuned"` が入ります。同じ種類の配布モデルを新しく取得すると、保存に成功した時点で旧版のキャッシュを整理します。

ライセンスページにはWASMとJavaScriptの依存関係、およびONNX Runtime Webの第三者通知が入ります。ONNX Runtimeの更新時は、公式リリースの配布アーカイブに同梱された `ThirdPartyNotices.txt` を gzip で圧縮し、パッケージのバージョンに合わせて `browser/onnxruntime-web-<version>-ThirdPartyNotices.txt.gz` に置きます。ビルド時に元のテキストへ展開されます。 [ONNX Runtime 1.27.0の公式リリース](https://github.com/microsoft/onnxruntime/releases/tag/v1.27.0)

日本語MorphにはVibrato 0.5.2形式のUniDic CWJ 3.1.1 compact-raw辞書 `browser/system.wasm.dic.gz` を使います。出典と使用条件はビルド出力のライセンスページから確認できます。

## PCへ字幕を送る

1. 親機のPC版Parapperで「設定 → STT → 入力」を開き、「子機から受信」を新規追加します。追加したプロファイルの「子機の接続設定」で、接続先に合わせたQRコードを発行します。ブラウザ版のURLにはHugging FaceデモのアプリURLが初期入力されます。非公開Spaceでは子機のブラウザで認証済みのアプリURLが必要です。別の配信先を使う場合はURL欄を編集します。
2. 同じLANの子機で接続します。ブラウザ版は端末のカメラでQRコードのリンクを開きます。Androidアプリは「設定 → 出力 → 接続」の「LAN内のParapperに接続」からQRコードを読み取ります。
3. ブラウザ版では、QRコードから開いた「設定 → 出力 → 接続」で「LAN内のParapperに接続」を押します。ブラウザがローカルネットワークへのアクセスを求めた場合は許可します。 [Chromeのローカルネットワーク接続](https://developer.chrome.com/docs/modern-web-guidance/guides/security/local-network-access)

親機で「スタート」を押すと、対応するSTTプロファイルに子機の字幕が表示されます。「ストップ」を押すと字幕の受信が止まります。子機との接続は維持され、再開後の新しい発話から受信できます。QRコードの有効期限は5分です。
