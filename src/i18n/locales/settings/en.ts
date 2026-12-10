export const settings = {
  settings: {
    neoHttpEnabled: {
      label: "Send to YNC",
      description:
        "When enabled, ASR text is sent to the YNC HTTP API. ASR logs are still shown when disabled.",
    },
    neoHttpPort: {
      label: "YNC HTTP API port",
      description:
        "The HTTP port used by the built-in YNC API. The default is usually 15520.",
    },
    translationPluginHttpPort: {
      label: "Translation/speech plugin HTTP port",
      description:
        "HTTP port used by the YNC translation/speech server plugin. The default is usually 8080.",
    },
    neoSendTiming: {
      label: "YNC send timing",
      description:
        "Choose whether interim recognition updates are sent or only finalized results are sent.",
    },
    oscQuery: {
      label: "VRChat / OSCQuery settings",
      muteSyncLabel: "Do not send while muted in VRChat (requires OSC)",
    },
    turnDetector: {
      label: "Turn Detector",
      description: "How Parapper detects completed speech turns.",
    },
    interimResult: {
      label: "Show interim results",
      description:
        "When enabled, short silence before completion sends the audio so far to ASR and updates the same turn as an interim result. When disabled, short silence does not run ASR and Parapper waits for completion silence.",
    },
    interimResultSilence: {
      label: "Silence before interim result (ms)",
      description:
        "Silence duration before the audio so far is sent to ASR for an interim display update.",
    },
    turnCheckSilence: {
      label: "Silence before completion (ms)",
      description:
        "Silence duration before Parapper checks whether the turn is complete. If Namo says continue, the same turn stays open.",
    },
    segmentStartSpeech: {
      label: "Speech duration before phrase (ms)",
      description:
        "Speech duration required before audio is treated as a phrase. Smaller values react to shorter voices.",
    },
    vadInterval: {
      label: "Decision interval",
      description:
        "How often VAD runs. Shorter intervals react faster but increase CPU load.",
    },
    vadThreshold: {
      label: "VAD threshold",
      description:
        "Speech confidence threshold. Higher values reduce false positives but may miss quiet speech.",
    },
    inputVolume: {
      label: "Microphone input volume (dB)",
      description:
        "Gain applied to microphone audio before VAD and ASR. 0 dB keeps the input unchanged.",
    },
    asrNormalizeInput: {
      label: "Normalize volume before ASR input",
      description:
        "Peak-normalizes each complete audio unit passed to regular ASR and language detection. Does not apply to Nemotron streaming interim recognition or affect VAD decisions.",
    },
    namoTurnConfidence: {
      label: "Namo confidence threshold",
      description: "Minimum confidence required for Namo to finalize a turn.",
    },
    namoContextMaxTokens: {
      label: "Namo context max tokens",
      description:
        "Maximum trailing token count passed to Namo. 0 sends the full accumulated text.",
    },
    turnRerecognizeFull: {
      label: "Re-recognize full turn on completion",
      description:
        "When a turn completes after long silence, run ASR again on the full turn audio and replace the combined text. Morph / Namo always re-recognize the full audio for completion decisions.",
    },
    asrModel: {
      label: "ASR model",
      description:
        "Choose the ASR model. Japanese models also provide a separate inference mode.",
    },
    asrMode: {
      label: "ASR mode",
      description:
        "Fast and lightweight uses greedy decoding; Accuracy uses additional beam-search rescoring. Models without an accuracy decoder offer fast mode only.",
      options: {
        fast: "Fast and lightweight",
        accurate: "Accuracy",
      },
    },
    interimAsrModel: {
      label: "Interim ASR model",
      description:
        "ASR model used only for interim display. By default, this uses the primary ASR model.",
      primary: "Same as ASR model",
      nemotronEnglish: "Nemotron (English)",
      nemotronMultilingual: "Nemotron 3.5 (multilingual)",
      nemotronJapanese: "Nemotron 3.5 (Japanese)",
      latencyLabel: "Nemotron latency",
      latencyDescription:
        "Choose the balance between interim responsiveness and recognition accuracy. This cannot be changed while recognition is running.",
      latency80: "80 ms",
      latency160: "160 ms",
      latency320: "320 ms",
      latency560: "560 ms",
      latency1120: "1120 ms",
    },
    asrPrecision: {
      label: "ASR precision",
      description:
        "Quantization mode for the ASR model. int8-fp32 uses int8 encoder/joiner and fp32 decoder.",
    },
    asrThreads: {
      label: "CPU threads",
      description:
        "Intra CPU thread count used for ASR inference. max lets the runtime choose.",
      max: "max",
    },
    hotwords: {
      label: "Hotwords",
      count: "{{count}} entries",
      manage: "Manage hotwords",
      enable: "Enable hotwords",
      enableDescription:
        "Apply registered hotwords during candidate selection in accuracy mode. Registered entries are kept when disabled.",
      accurateOnly: "Hotwords can only be enabled in accuracy mode.",
      title: "Hotword management",
      description:
        "Register surface forms and hiragana readings to prioritize in accuracy mode.\nEnter one hiragana reading per line.\nThe priority multiplier defaults to x100; x1 is neutral and values below 1 suppress a phrase.",
      entry: "Hotword {{number}}",
      surfaceColumn: "Surface form",
      readingsColumn: "Readings",
      scoreColumn: "Priority multiplier",
      surface: "Surface form (required)",
      surfacePlaceholder: "Example: 斎藤",
      surfaceRequired: "Enter a surface form.",
      duplicateSurface: "More than one hotword uses this surface form.",
      pathCollision:
        "This surface or reading has the same token path as another hotword.",
      readings: "Readings (optional)",
      readingsDescription:
        "Enter multiple readings on separate lines. You may leave this blank.",
      readingsPlaceholder: "ぱらっぱー",
      autofill: "Autofill",
      autofillHelp:
        "Look up an exact English spelling, then estimate a reading from its pronunciation if needed.",
      autofillEmpty: "No reading suggestion was found.",
      autofillFailed: "Could not generate reading suggestions.",
      blankReading: "Remove the blank reading or enter a value.",
      duplicateReading: "This reading is duplicated.",
      score: "Priority multiplier (optional)",
      invalidScore: "Enter a finite priority multiplier greater than zero.",
      scorePlaceholder: "100 (default)",
      add: "Add hotword",
      delete: "Delete hotword",
      empty: "No hotwords have been registered.",
      cancel: "Cancel",
      save: "Save",
    },
    multilingualAsr: {
      label: "Use multilingual ASR routing",
      description:
        "Detect language at turn-final candidates and switch ASR model and turn detector only within the enabled model set.",
    },
    enabledAsrModels: {
      label: "Enabled ASR models",
      description:
        "ASR models allowed after language detection. If detection maps to a disabled language, the current ASR model is used instead.",
    },
    modelDir: {
      label: "Model directory",
      description:
        "Fixed model directory under Tauri app data, tied to the app identifier.",
    },
    downloadModels: {
      button: "Download models",
      openButton: "Download",
      tooltipReady:
        "Downloads the selected ASR model, Silero VAD, Namo Turn Detector, local TTS, and noise cancellation model when required.",
    },
    debugAudioPlayback: {
      label: "ASR input audio playback debug",
      description:
        "When enabled, the 16 kHz mono audio passed to ASR is kept in the ASR log and can be played from log rows. Use this only while debugging because it increases memory usage.",
    },
    recognitionLogRetention: {
      label: "ASR log retention",
      description:
        "Maximum number of ASR log rows kept in the UI. Unlimited retention increases memory usage during long sessions.",
    },
    debugAudioRetention: {
      label: "Debug audio retention",
      description:
        "Number of rows that keep audio samples when ASR input audio playback debug is enabled. Unlimited retention can use a large amount of memory.",
    },
    configPresets: {
      title: "Settings presets",
      description:
        "Save the current settings with a name. Existing names are overwritten.",
      nameLabel: "Preset name",
      namePlaceholder: "Streaming Japanese captions",
      saveButton: "Save",
      loadLabel: "Preset",
      loadPlaceholder: "Choose a preset",
      applyButton: "Apply",
      deleteButton: "Delete",
      builtInLabel: "{{name}} (default)",
      deleteBuiltInTooltip: "Default presets cannot be deleted.",
      emptyName: "Enter a preset name.",
    },
    resetConfig: {
      button: "Reset settings",
      tooltipRunning:
        "Settings cannot be reset while ASR is running. Stop ASR first.",
      tooltipReady: "Restore default settings and apply them immediately.",
    },
    audioDevice: {
      refreshAriaLabel: "Refresh device list",
      refreshTooltip: "Refresh the device list.",
    },
    inputAudioDevice: {
      label: "Input device",
      description: "Input device and channel assigned to this STT profile.",
      placeholder: "Default input device",
      channelLabel: "Input channel",
      channelPlaceholder: "Choose a channel",
      channel: "Channel {{number}}",
      loopbackGroup: "Speaker output (loopback)",
      networkGroup: "Network input",
      webSocket: "WebSocket (PCM 16 kHz)",
    },
  },
  options: {
    retention: {
      limited: "Specify count",
      unlimited: "Unlimited",
    },
    asrModel: {
      kanariaJaLocal: "Japanese (Kanaria)",
      reazonspeechK2V2: "Japanese (ReazonSpeech k2 v2)",
      nemoParakeetTdtCtcJa35000Int8:
        "Japanese (NeMo Parakeet TDT-CTC 0.6B 35000h int8)",
      nemoParakeetTdtV2Int8: "English (NeMo Parakeet TDT 0.6B v2 int8)",
      nemoParakeetTdtV3Int8:
        "European multilingual (NeMo Parakeet TDT 0.6B v3 int8)",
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
      vadOnly: "VAD only",
      vadAndAsr: "VAD and ASR",
    },
    neoSendTiming: {
      interim: "Send interim updates",
      final: "Final only",
    },
  },
} as const;
