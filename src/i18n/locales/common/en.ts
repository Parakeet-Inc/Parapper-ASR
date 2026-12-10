export const common = {
  app: {
    loading: "Loading",
  },
  language: {
    label: "Display language",
    description:
      "Japanese and English are officially supported. Additional locale files can be added later.",
    ja: "日本語",
    en: "English",
  },
  onboarding: {
    title: "初期設定 / Initial setup",
    languageStep: "1. UIの使用言語 / UI language",
    modelStep: "2. Model",
    presetStep: "2. Settings preset",
    presetDescription:
      "Choose the workflow you want to start with. Parapper will apply it and download the required models.",
    next: "Next",
    back: "Back",
    downloadAndClose: "Apply, download, and close",
  },
  tabs: {
    settings: "Settings",
    connection: "Input",
    vad: "VAD",
    asr: "ASR",
    noiseCancellation: "NC",
    other: "Other",
    downloads: "Downloads",
    licenses: "Licenses",
    translation: "MT",
    speech: "TTS",
    externalApps: "External apps",
    lanConnection: "Connection",
    collapseSettings: "Collapse settings",
    expandSettings: "Expand settings",
  },
  settingsGroups: {
    stt: "STT",
    output: "Output",
    other: "Other",
  },
  licenses: {
    modelLicenses: "Model licenses",
    rustLicenses: "Rust dependency licenses",
    openRustLicenses: "Open Rust dependency licenses",
    loadingRustLicenses: "Loading Rust dependency licenses",
    hotwordReadingNotices: "Built-in dictionary licenses",
    hotwordReadingNoticesDescription:
      "Attribution and license texts for the Morph UniDic CWJ 3.1.1 dictionary, SudachiDict Full/UniDic/NEologd, and CMUdict.",
    openHotwordReadingNotices: "Open built-in dictionary licenses",
    loadingHotwordNotices: "Loading dictionary licenses",
    failedToLoadHotwordNotices: "Could not load dictionary licenses.",
    thirdPartyNotices: "Third-party notices",
    thirdPartyNoticesDescription:
      "Attribution for upstream ASR models, reference implementations, and model distributions, including a description of Parapper's modifications.",
    openThirdPartyNotices: "Open third-party notices",
    loadingThirdPartyNotices: "Loading third-party notices",
    failedToLoadThirdPartyNotices: "Could not load third-party notices.",
    usedBy: "Used by",
  },
  mobile: {
    browserModes: {
      localInference:
        "Models are saved on this device for local recognition. Audio and recognized text are not sent outside this device.",
      localInferenceWithLan:
        "Models are saved on this device for local recognition. Recognized text is sent to the connected PC on the local network.",
      performance:
        "Speech recognition in the browser takes about twice as long as in the app.",
      deleteStored: "Delete saved models",
      deleteTitle: "Delete saved models?",
      deleteDescription:
        "This removes the models and inference files saved in this browser. To use speech recognition again, download them again.",
      deleteConfirm: "Delete",
      deleteFailed: "Could not delete the saved models ({{reason}}).",
      japaneseSimple: "Japanese Simple",
      japaneseStreaming: "Japanese Streaming",
      simpleModels: "Kanaria",
      streamingModels: "Kanaria + Nemotron 3.5 ASR Streaming (Japanese)",
      size: "About {{size}} to download",
      downloaded: "Downloaded ({{size}})",
      selected: "Selected",
      select: "Select",
      download: "Download",
      downloading: "Downloading model",
      preparing: "Preparing model",
      progress: "{{percent}}% ({{received}} / about {{total}})",
      morphRequiresRerecognition: "Morph always re-recognizes the full turn.",
      interimTimingSimpleOnly:
        "Used in Simple mode. In Streaming mode, adjust Nemotron latency for interim subtitles.",
      vadCompletionSilence:
        "Silence duration before checking whether the turn is complete.",
      cancel: "Cancel",
    },
    browserModelTab: "Model",
    microphone: "Microphone",
    systemDefaultMicrophone: "System default",
    microphoneUnavailable:
      "The selected microphone is unavailable. Input has been reset to the system default. Select Start to begin recognition.",
    microphonePermissionDenied:
      "Speech recognition needs microphone access. Select Start to request it again.",
    microphonePermissionSettings:
      "Allow microphone access under Permissions in the app settings, then return and select Start.",
    openMicrophonePermissionSettings: "Open app settings",
    refreshDevices: "Refresh microphones",
    stopSpeech: "Stop speech",
  },
  common: {
    startingRecognition: "Preparing speech recognition",
    back: "Back",
    cancel: "Cancel",
    search: "Find",
    resetLogs: "Reset logs",
    csvExport: "CSV export",
    start: "Start",
    stop: "Stop",
    volume: "Volume",
    unset: "Not set",
  },
} as const;
