export const common = {
  app: {
    loading: "Loading",
  },
  language: {
    label: "表示言語",
    description:
      "公式対応は日本語と英語です。将来は locales に対訳ファイルを追加して拡張できます。",
    ja: "日本語",
    en: "English",
  },
  onboarding: {
    title: "初期設定 / Initial setup",
    languageStep: "1. UIの使用言語 / UI language",
    modelStep: "2. モデル",
    presetStep: "2. 設定プリセット",
    presetDescription:
      "最初に使うワークフローを選択します。選んだ設定を反映し、必要なモデルをダウンロードします。",
    next: "次へ",
    back: "戻る",
    downloadAndClose: "反映してモデルをダウンロード",
  },
  tabs: {
    settings: "設定",
    connection: "入力",
    vad: "VAD",
    asr: "ASR",
    noiseCancellation: "NC",
    other: "その他",
    downloads: "ダウンロード",
    licenses: "ライセンス",
    translation: "MT",
    speech: "TTS",
    externalApps: "外部アプリ",
    lanConnection: "接続",
    collapseSettings: "設定を折りたたむ",
    expandSettings: "設定を展開",
  },
  settingsGroups: {
    stt: "STT",
    output: "出力",
    other: "その他",
  },
  licenses: {
    modelLicenses: "モデルライセンス",
    rustLicenses: "Rust依存ライセンス",
    openRustLicenses: "Rust依存ライセンスを開く",
    loadingRustLicenses: "Rust依存ライセンスを読み込み中",
    hotwordReadingNotices: "内蔵辞書のライセンス",
    hotwordReadingNoticesDescription:
      "Morph用UniDic CWJ 3.1.1、SudachiDict Full/UniDic/NEologd、CMUdictの帰属表示とライセンス本文です。",
    openHotwordReadingNotices: "内蔵辞書のライセンスを開く",
    loadingHotwordNotices: "辞書のライセンスを読み込み中",
    failedToLoadHotwordNotices: "辞書のライセンスを読み込めませんでした。",
    thirdPartyNotices: "第三者通知",
    thirdPartyNoticesDescription:
      "ASRの元モデル、参照実装、モデル配布元に対する帰属と、Parapperで行った変更の説明です。",
    openThirdPartyNotices: "第三者通知を開く",
    loadingThirdPartyNotices: "第三者通知を読み込み中",
    failedToLoadThirdPartyNotices: "第三者通知を読み込めませんでした。",
    usedBy: "使用元",
  },
  mobile: {
    browserModes: {
      localInference:
        "モデルを端末に保存してローカル認識します。認識した音声や文章を外部に送信しません。",
      localInferenceWithLan:
        "モデルを端末に保存してローカル認識します。LAN内の親機には認識した文章を送信します。",
      performance:
        "ブラウザ版は音声認識にアプリ版の約2倍の処理時間がかかります。",
      deleteStored: "保存したモデルを削除",
      deleteTitle: "保存したモデルを削除しますか？",
      deleteDescription:
        "このブラウザに保存したモデルと推論用ファイルを削除します。次回の使用時に再ダウンロードが必要です。",
      deleteConfirm: "削除",
      deleteFailed: "保存したモデルを削除できませんでした（{{reason}}）。",
      japaneseSimple: "日本語シンプル",
      japaneseStreaming: "日本語ストリーミング",
      simpleModels: "Kanaria",
      streamingModels: "Kanaria + Nemotron 3.5 ASR Streaming (日本語)",
      size: "約 {{size}} のダウンロード",
      downloaded: "ダウンロード済み（{{size}}）",
      selected: "選択中",
      select: "選択",
      download: "ダウンロード",
      downloading: "モデルをダウンロード中",
      preparing: "モデルを準備中",
      progress: "{{percent}}%（{{received}} / 約 {{total}}）",
      morphRequiresRerecognition: "Morphでは常に全文を再認識します。",
      interimTimingSimpleOnly:
        "シンプルモードで使う設定です。ストリーミングの途中字幕はNemotronの遅延で調整します。",
      vadCompletionSilence:
        "無音が何 ms 続いたら発話の完了判定に進むかを指定します。",
      cancel: "キャンセル",
    },
    browserModelTab: "モデル",
    microphone: "マイク",
    systemDefaultMicrophone: "システム既定",
    microphoneUnavailable:
      "選択したマイクが見つかりません。システム既定に戻しました。認識を開始するには、もう一度スタートを押してください。",
    microphonePermissionDenied:
      "音声認識にはマイクの許可が必要です。スタートを押すと、もう一度許可を求めます。",
    microphonePermissionSettings:
      "アプリの設定で「権限」からマイクを許可し、戻ってスタートを押してください。",
    openMicrophonePermissionSettings: "アプリの設定を開く",
    refreshDevices: "マイク一覧を更新",
    stopSpeech: "読み上げを停止",
  },
  common: {
    startingRecognition: "音声認識を準備中",
    back: "戻る",
    cancel: "キャンセル",
    search: "探す",
    resetLogs: "ログを消去",
    csvExport: "CSV出力",
    start: "スタート",
    stop: "ストップ",
    volume: "音量",
    unset: "未設定",
  },
} as const;
