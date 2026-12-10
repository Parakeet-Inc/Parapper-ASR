# Kanaria RNN-T

Windows版とAndroid版の音声認識設定で「日本語（Kanaria）」を選ぶと、モデルダウンロードからKanaria v1.0を取得できます。取得したファイルは `kanaria-v1.0` に保存され、全STTプロファイルで共用されます。 [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria/tree/v1.0/onnx/v1_0)

## モデルフォルダ

```text
kanaria-v1.0/
  tokens.txt
  onnx/
    encoder.q8.onnx
    decoder.onnx
    joiner.onnx
```

ReazonSpeech K2 v2と同じ80次元のKaldi fbank入力、512次元のtransducer、2トークンのpredictor context、40 msの出力フレームを使います。語彙サイズは `tokens.txt` とdecoderメタデータの一致を検査します。encoderから認識処理に渡すのは `encoder_out` と `encoder_out_lens` です。

高速・軽量はgreedy、高精度は幅4のmodified beam searchを使います。高精度のホットワードはこのbeam searchで扱います。static embeddingの配布ファイルは不要です。

実モデルの検証では `PARAPPER_KANARIA_DIR` に上記のフォルダを指定し、既存のNemotronの日本語テスト音声をモデルフォルダに用意します。

```text
cargo test -p parapper-models --features real-asr-tests --test real_models kanaria_fast_and_accuracy -- --ignored
```
