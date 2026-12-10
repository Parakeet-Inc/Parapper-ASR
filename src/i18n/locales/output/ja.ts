export const output = {
  translationLog: {
    pending: "翻訳中…",
    title: "翻訳ログ",
    empty: "翻訳はまだありません",
    errorBadge: "エラー",
  },
  translationSettings: {
    title: "翻訳",
    enable: {
      label: "翻訳を有効化",
      description:
        "ASRテキストをゆかコネNEOプラグインまたはローカルの日英翻訳モデルで翻訳します。",
    },
    sendTiming: {
      label: "翻訳タイミング",
    },
    localServer: {
      title: "翻訳HTTPサーバーをローカルに立てる",
      start: "起動",
      stop: "停止",
      downloadModel: "モデルをダウンロード",
      status: {
        stopped: "停止中",
        starting: "起動中…",
        running: "127.0.0.1:{{port}} で待受中",
        stopping: "停止中…",
        error: "エラー",
        modelMissing: "サーバーモデルが未ダウンロードです",
      },
      setup: {
        title: "ゆかコネNEOへの設定方法",
        engine:
          "ゆかコネNEOの翻訳設定で、翻訳先言語のエンジンに「ローカル翻訳（個人 / Custom API）」を選びます。",
        url: "URLに http://127.0.0.1:{{port}} を設定します。",
        postMode: "POST modeは「OpenAI Format」を選びます。",
        model:
          "Modelは任意の表示名で構いません。実際に使うモデルは、上の「サーバーモデル」で選択します。",
        avoidInputApi:
          "ゆかコネNEO本体の /api/input やポート15520は指定しないでください。",
      },
      mode: {
        off: "OFF",
        auto: "翻訳ON時",
        on: "サーバーのみ",
      },
      port: {
        label: "受信 port",
        description:
          "外部アプリから POST /v1/chat/completions で翻訳 request を受ける localhost port です。通常は 18081 です。",
      },
      model: {
        label: "サーバーモデル",
        description:
          "外部アプリからの翻訳 request に使うローカル翻訳モデルです。",
      },
    },
    mapping: {
      title: "翻訳マッピング",
      sourceLang: "翻訳元言語",
      targetLang: "翻訳先言語",
      addRow: "翻訳マッピングを追加",
      deleteRow: "翻訳マッピングを削除",
      moveUp: "翻訳マッピングを上へ移動",
      moveDown: "翻訳マッピングを下へ移動",
    },
    backend: {
      label: "翻訳先",
      ync: "ゆかコネNEO",
      local: "ローカル",
    },
    localModel: {
      label: "ローカル翻訳モデル",
    },
  },
  speechSettings: {
    title: "テキスト読み上げ設定",
    talker: {
      label: "話者",
      description: "ゆかコネNEOの話者名です。例: ずんだもん-ノーマル/VOICEVOX",
      refresh: "更新",
      empty: "話者一覧を更新してください",
    },
    backend: {
      label: "読み上げ先",
      ync: "ゆかコネNEO",
      localTts: "ローカルTTS",
    },
    localTtsVoice: {
      label: "モデル",
    },
    localTtsLanguage: {
      label: "言語",
    },
    localTtsSpeaker: {
      label: "話者",
    },
    outputAudioDevice: {
      label: "出力デバイス",
      placeholder: "既定の出力デバイス",
    },
    volume: {
      label: "音量 (dB)",
    },
    neoReadAloudWarning:
      "ゆかコネNEOへ送信とParapperのテキスト読み上げを併用する場合は、ゆかコネNEO側で本文読み上げをスキップしてください。ONのままだと本文読み上げと翻訳読み上げが同じ読み上げキューに入り、翻訳読み上げが遅れることがあります。",
    mapping: {
      sourceLang: "認識言語",
      anyLanguage: "すべての言語",
      title: "テキスト読み上げマッピング",
      targetLang: "翻訳先言語",
      addRow: "テキスト読み上げマッピングを追加",
      deleteRow: "テキスト読み上げマッピングを削除",
      mute: "テキスト読み上げマッピングをミュート",
      unmute: "テキスト読み上げマッピングのミュートを解除",
      moveUp: "テキスト読み上げマッピングを上へ移動",
      moveDown: "テキスト読み上げマッピングを下へ移動",
      sourceKind: {
        recognition: "ASR",
        translation: "MT",
      },
    },
    stopButton: "読み上げ中断",
  },
} as const;
