export const settings = {
  settings: {
    neoHttpEnabled: {
      label: "ゆかコネNEOへ送信",
      description:
        "ONにするとASRテキストをゆかコネNEOのHTTP APIへ送信します。OFFでもASRログには表示されます。",
    },
    neoHttpPort: {
      label: "ゆかコネNEO HTTP API port",
      description:
        "ゆかコネNEO の本体内蔵 API が待ち受けている HTTP ポート番号です。通常は 15520 です。",
    },
    translationPluginHttpPort: {
      label: "翻訳/発話プラグイン HTTP port",
      description:
        "ゆかコネNEOの翻訳/発話連携サーバプラグインが待ち受けるHTTPポートです。通常は 8080 です。",
    },
    neoSendTiming: {
      label: "ゆかコネNEO送信タイミング",
      description: "ASR途中の更新も送るか、確定した結果だけ送るかを選びます。",
    },
    oscQuery: {
      label: "VRChat / OSCQuery設定",
      muteSyncLabel: "VRChatでミュートの時は送信しない(要OSC)",
    },
    turnDetector: {
      label: "Turn Detector",
      description: "発話ターンの完了判定に使う方式です。",
    },
    interimResult: {
      label: "途中経過を表示する",
      description:
        "ON にすると、完了前の短い無音でそこまでの音声をASRに渡し、同じ発話ターンの途中経過として表示します。OFF の場合、短い無音ではASRを実行せず、完了までの無音時間まで待ちます。",
    },
    interimResultSilence: {
      label: "途中表示までの無音時間(ms)",
      description:
        "無音が何 ms 続いたら途中経過表示用に、そこまでの音声をASRへ渡すかを指定します。",
    },
    turnCheckSilence: {
      label: "完了までの無音時間(ms)",
      description:
        "無音が何 ms 続いたら発話完了判定に進むかを指定します。Namo が継続と判断した場合は同じ発話ターンとして保持します。",
    },
    segmentStartSpeech: {
      label: "発話判定までの時間(ms)",
      description:
        "音声検知が何 ms 続いたら発話として扱うかを指定します。小さいほど短い声にも反応します。",
    },
    vadInterval: {
      label: "判定間隔",
      description:
        "VAD を実行する間隔です。短いほど反応は速くなりますが CPU 負荷が増えます。",
    },
    vadThreshold: {
      label: "VAD threshold",
      description:
        "音声と判定する確信度のしきい値です。高いほど誤検知は減りますが、小さい声を拾いにくくなります。",
    },
    inputVolume: {
      label: "マイク入力音量 (dB)",
      description:
        "VAD と ASR に渡すマイク入力音声のゲインです。0 dB は入力をそのまま使います。",
    },
    asrNormalizeInput: {
      label: "入力前に音量を正規化する",
      description:
        "ON にすると、VAD・発話終了判定で区切った通常 ASR の認識単位と、言語判定用の音声をピーク基準で正規化します。Nemotron のストリーミング途中認識には適用しません。VAD の判定には影響しません。",
    },
    namoTurnConfidence: {
      label: "Namo confidence threshold",
      description: "Namo が発話完了と判定するために必要な信頼度です。",
    },
    namoContextMaxTokens: {
      label: "Namo context max tokens",
      description:
        "Namo に渡す蓄積テキスト末尾の最大トークン数です。0 の場合は全文を渡します。",
    },
    turnRerecognizeFull: {
      label: "完了時に全体を再ASRする",
      description:
        "長無音で発話が完了したとき、全体音声をもう一度 ASR にかけて結果を上書きします。Morph / Namo では完了判定時に全体を再ASRします。",
    },
    asrModel: {
      label: "ASRモデル",
      description:
        "使用するASRモデルを選びます。日本語モデルでは推論モードも選択できます。",
    },
    asrMode: {
      label: "ASRモード",
      description:
        "高速・軽量はgreedy、高精度はビームサーチなどの追加探索を使います。対応していないモデルでは高速・軽量のみ選べます。",
      options: {
        fast: "高速・軽量",
        accurate: "高精度",
      },
    },
    interimAsrModel: {
      label: "途中表示ASRモデル",
      description:
        "途中表示だけに使うASRモデルです。デフォルトではASRモデルと同じモデルを使います。",
      primary: "ASRモデルと同じ",
      nemotronEnglish: "Nemotron（英語）",
      nemotronMultilingual: "Nemotron 3.5（多言語）",
      nemotronJapanese: "Nemotron 3.5（日本語）",
      latencyLabel: "Nemotronの遅延",
      latencyDescription:
        "途中表示の応答性と認識精度のバランスを選びます。音声認識中は変更できません。",
      latency80: "80 ms",
      latency160: "160 ms",
      latency320: "320 ms",
      latency560: "560 ms",
      latency1120: "1120 ms",
    },
    asrPrecision: {
      label: "ASR precision",
      description:
        "ASR モデルの量子化設定です。int8-fp32 は encoder/joiner を int8、decoder を fp32 で使います。",
    },
    asrThreads: {
      label: "CPUスレッド数",
      description:
        "ASR 推論で使う intra CPU スレッド数です。max はランタイムに任せます。",
      max: "max",
    },
    hotwords: {
      label: "Hotword",
      count: "{{count}}件",
      manage: "Hotwordを管理",
      enable: "Hotwordを有効にする",
      enableDescription:
        "高精度モードのビーム探索で登録したHotwordを候補選択に反映します。登録内容は無効時も保持されます。",
      accurateOnly: "Hotwordは高精度モードでのみ有効にできます。",
      title: "Hotword管理",
      description:
        "高精度モードで優先したい表記と読みを登録します。\n読みは1行に1つひらがなで入力してください。\n優先倍率は未指定でx100、x1は中立、1未満は抑制です。",
      entry: "Hotword {{number}}",
      surfaceColumn: "表記",
      readingsColumn: "読み",
      scoreColumn: "優先倍率",
      surface: "表記（必須）",
      surfacePlaceholder: "例: 斎藤",
      surfaceRequired: "表記を入力してください。",
      duplicateSurface: "同じ表記のHotwordが複数あります。",
      pathCollision:
        "表記または読みが別のHotwordと同じトークン経路になります。",
      readings: "読み（任意）",
      readingsDescription:
        "複数の読みは改行で区切ります。未指定でも登録できます。",
      readingsPlaceholder: "ぱらっぱー",
      autofill: "自動入力",
      autofillHelp:
        "英字表記を完全一致辞書で検索し、見つからない場合は英語の発音から読みを推定します。",
      autofillEmpty: "読み候補が見つかりませんでした。",
      autofillFailed: "読み候補を生成できませんでした。",
      blankReading: "空の読みを削除するか入力してください。",
      duplicateReading: "同じ読みが複数あります。",
      score: "優先倍率（任意）",
      invalidScore: "優先倍率は0より大きい有限値を入力してください。",
      scorePlaceholder: "100（未指定時）",
      add: "Hotwordを追加",
      delete: "Hotwordを削除",
      empty: "Hotwordはまだ登録されていません。",
      cancel: "キャンセル",
      save: "保存",
    },
    multilingualAsr: {
      label: "多言語ASRを使い分ける",
      description:
        "発話確定候補で言語判定し、有効化したASRモデルの範囲内でモデルとturn detectorを切り替えます。",
    },
    enabledAsrModels: {
      label: "使用するASRモデル",
      description:
        "言語判定後に使用してよいASRモデルです。未選択の言語に判定された場合は現在のASRモデルに戻します。",
    },
    modelDir: {
      label: "モデル保存先",
      description:
        "Tauri のアプリデータ領域に作成される固定のモデル保存先です。identifier に紐づきます。",
    },
    downloadModels: {
      button: "モデルをダウンロード",
      openButton: "ダウンロード",
      tooltipReady:
        "選択中の ASRモデル、Silero VAD、必要に応じて Namo Turn Detector、ローカルTTS、ノイズキャンセリングモデルをダウンロードします。",
    },
    debugAudioPlayback: {
      label: "ASR入力音声の再生デバッグ",
      description:
        "ONにすると、ASRへ渡した16kHz mono音声をASRログに保持し、ログ行の再生ボタンで確認できます。メモリ使用量が増えるためデバッグ時だけ使ってください。",
    },
    recognitionLogRetention: {
      label: "ASRログの保持",
      description:
        "ASRログを何件まで画面に保持するかを指定します。上限なしは長時間利用時にメモリ使用量が増えます。",
    },
    debugAudioRetention: {
      label: "Debug音声の保持",
      description:
        "ASR入力音声の再生デバッグがONのとき、音声サンプルを何件分保持するかを指定します。上限なしはメモリ使用量が大きくなります。",
    },
    configPresets: {
      title: "設定プリセット",
      description:
        "現在の設定を名前付きで保存できます。同じ名前は上書きされます。",
      nameLabel: "設定名",
      namePlaceholder: "配信用 日本語字幕",
      saveButton: "保存",
      loadLabel: "設定プリセット",
      loadPlaceholder: "設定を選択",
      applyButton: "反映",
      deleteButton: "削除",
      builtInLabel: "{{name}} (デフォルト)",
      deleteBuiltInTooltip: "デフォルトプリセットは削除できません。",
      emptyName: "設定名を入力してください。",
    },
    resetConfig: {
      button: "設定をリセットする",
      tooltipRunning: "ASR中は設定をリセットできません。先に停止してください。",
      tooltipReady: "設定をデフォルト値に戻し、すぐに反映します。",
    },
    audioDevice: {
      refreshAriaLabel: "デバイス一覧を更新",
      refreshTooltip: "デバイスの一覧を更新する",
    },
    inputAudioDevice: {
      label: "入力デバイス",
      description:
        "このSTTプロファイルに割り当てる入力デバイスとチャンネルです。",
      placeholder: "既定の入力デバイス",
      channelLabel: "入力チャンネル",
      channelPlaceholder: "チャンネルを選択",
      channel: "チャンネル{{number}}",
      loopbackGroup: "スピーカー出力（ループバック）",
      networkGroup: "ネットワーク入力",
      webSocket: "WebSocket (PCM 16 kHz)",
    },
  },
  options: {
    retention: {
      limited: "件数を指定",
      unlimited: "上限なし",
    },
    asrModel: {
      kanariaJaLocal: "日本語（Kanaria）",
      reazonspeechK2V2: "日本語 (ReazonSpeech k2 v2)",
      nemoParakeetTdtCtcJa35000Int8:
        "日本語 (NeMo Parakeet TDT-CTC 0.6B 35000h int8)",
      nemoParakeetTdtV2Int8: "英語 (NeMo Parakeet TDT 0.6B v2 int8)",
      nemoParakeetTdtV3Int8:
        "ヨーロッパ系多言語 (NeMo Parakeet TDT 0.6B v3 int8)",
    },
    turnDetector: {
      simple: "Simple",
      morph: "Morph",
      namo: "Namo",
    },
    noiseCancellationModel: {
      ulUnas: "UL-UNAS",
    },
    noiseCancellationTarget: {
      vadOnly: "VADのみ",
      vadAndAsr: "VADとASR",
    },
    neoSendTiming: {
      interim: "ASR途中も送る",
      final: "確定後に送る",
    },
  },
} as const;
