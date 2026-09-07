# HTTP出力プロファイル: text_event_v1

設定したHTTP出力プロファイルのURLへ、UTF-8 JSONを `POST` します。成功はHTTP 2xxです。接続失敗や非2xx応答では失敗を記録し、別URL・パス・ポートへのfallbackや自動retryは行いません。

これはプロファイル単位の出力契約です。数値の `version: 1` を持つ [WebSocket/旧HTTPの認識イベント](streaming-recognition-protocol-v1.md) とは異なります。

## JSON構造

| field | 型・意味 |
| --- | --- |
| `version` | 文字列 `"text_event_v1"` |
| `delivery_profile_id` | 出力経路のプロファイルID |
| `source.source_id` | 認識ソースID |
| `source.speaker_label` | 表示用話者名 |
| `source.capture_endpoint_id` | 入力エンドポイントID |
| `source.channel_index` | チャンネル番号、または `null` |
| `turn.turn_session_id` | 認識セッション番号 |
| `turn.turn_id` | セッション内のTurn番号 |
| `turn.revision` | Turnの改訂番号 |
| `turn.output_sequence` | 認識出力の発生順 |
| `turn.segment_id` | 対応するSegment番号 |
| `turn.previous_segment_id` | 前のSegment番号、または `null` |
| `turn.source_asr_model` | モデルの設定キー（例: `reazonspeech_k2_v2`） |
| `turn.source_language` | 設定言語の列挙値（例: `japanese`、`english`） |
| `artifact.id` | 出力テキストの識別子 |
| `artifact.kind` | `recognition` または `translation` |
| `artifact.text` | テキスト。空文字も有効 |
| `artifact.target_language` | 翻訳先の言語コード。認識は `null` |
| `artifact.detected_language` | 検出言語コード、または `null`。翻訳は `null` |
| `artifact.is_final` | Turnの確定なら `true` |
| `artifact.update_mode` | `append`（追加）または `replace`（同じ出力の置換）。現在のTurn出力は `replace` |
| `artifact.elapsed_millis` | 処理時間のミリ秒。認識はTurn内のASR実行時間の累計（共有ワーカーの待機を除く） |
| `artifact.source_recognition_id` | 翻訳元の認識出力ID。認識は `null` |
| `artifact.status` | 翻訳のみ `success` または `failure` |
| `artifact.error` | 翻訳失敗時のエラー文字列。エラーがなければ省略 |

Turnは `(source.source_id, turn.turn_session_id, turn.turn_id)` で識別します。話者名や表示用IDだけで状態を共有しないでください。翻訳はさらに翻訳先・出力IDを区別します。プロファイルの送信タイミングと対象種別によって、途中結果や翻訳が省略されます。同じソースの送信はFIFOです。異なるソース間の到着順は保証しません。

## 空文字による確定

最終ASRが空文字・エラーになった既存Turnには、同じTurn identityで `artifact.text: ""`、`artifact.is_final: true`、`artifact.update_mode: "replace"` を送ります。受信側は途中表示を空文字に置き換えてTurnを終了し、次のTurnを受け付けます。`cancel` や `turn.cancelled` は送りません。

空文字の認識結果は翻訳・TTSに渡しません。確定済みTurnを遅延した途中結果で再開しません。一度も有効な文字列が出ずTurnが作られていない場合は、終了通知のためのTurnを新しく作りません。

## NEO連携との区別

NEOへのテキスト入力は、[本体内蔵APIの仕様](https://nmori.github.io/yncneo-Docs/tech/tech_api_neo/) に従って `POST /api/input` に `Text`、`fixedText`、`textID` を送ります。空文字確定は同じ `textID` の `Text: ""`、`fixedText: true` です。複数ソースが交互に送信しても、同じソース・セッション・TurnのIDを保持します。

翻訳・読み上げのYNCプラグインコマンドは、設定されたプラグインHTTPサーバの `POST /` に送ります。本体の `/api/input` とは別の通信先です。

## リリース時の確認状況

左パネルの幅・縦スクロールの目視確認は完了しています。自動テストでは空文字確定、その直後の次発話、遅延更新の拒否、複数ソースのNEO送信IDを検証します。NEO・AIAvatarKit・AITuberKit本体での連続動作は別途実機確認が必要です。
