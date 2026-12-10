---
title: Parapper Browser
sdk: static
app_file: index.html
fullWidth: true
license: mit
models:
  - Parakeet-Inc/kanaria
  - Parakeet-Inc/nemotron-3.5-asr-streaming-japanese
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Parapper Browser

マイクの音声をブラウザ内で文字起こしします。「設定 → モデル」で認識モードを選択できます。

- **日本語シンプル**は [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria) で文字起こしを確定します。
- **日本語ストリーミング**は [日本語 Nemotron v0.1](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese) で途中字幕を表示し、Kanaria で確定します。

モデル公開後は、初回のモデルダウンロードからログインなしで利用できます。

マイクと LAN 字幕連携を使う場合は [アプリを直接開いてください](https://parakeet-inc-parapper-browser.static.hf.space/index.html)。PC 版 Parapper で、このアプリの URL を子機用に指定して接続用 QR コードを発行できます。
