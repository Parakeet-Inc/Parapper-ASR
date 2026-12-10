export const output = {
  translationLog: {
    pending: "Translating…",
    title: "Translation log",
    empty: "No translated text",
    errorBadge: "error",
  },
  translationSettings: {
    title: "Translation",
    enable: {
      label: "Enable translation",
      description:
        "Translate ASR text with either the YNC plugin or the local Japanese/English model.",
    },
    sendTiming: {
      label: "Translation timing",
    },
    localServer: {
      title: "Run a translation HTTP server locally",
      start: "Start",
      stop: "Stop",
      downloadModel: "Download model",
      status: {
        stopped: "Stopped",
        starting: "Starting…",
        running: "Listening on 127.0.0.1:{{port}}",
        stopping: "Stopping…",
        error: "Error",
        modelMissing: "The server model is not downloaded yet",
      },
      setup: {
        title: "Configure YNC NEO",
        engine:
          'In YNC NEO translation settings, select "Local Translation (Personal / Custom API)" for the target language engine.',
        url: "Set the URL to http://127.0.0.1:{{port}}.",
        postMode: 'Select "OpenAI Format" for POST mode.',
        model:
          'The Model field can contain any display name. Choose the actual model using "Server model" above.',
        avoidInputApi:
          "Do not use the YNC NEO built-in /api/input endpoint or port 15520.",
      },
      mode: {
        off: "Off",
        auto: "With MT",
        on: "Server only",
      },
      port: {
        label: "Listen port",
        description:
          "localhost port that receives translation requests at POST /v1/chat/completions. The usual value is 18081.",
      },
      model: {
        label: "Server model",
        description:
          "Local translation model used for requests from external apps.",
      },
    },
    mapping: {
      title: "Translation mappings",
      sourceLang: "Source language",
      targetLang: "Target language",
      addRow: "Add translation mapping",
      deleteRow: "Delete translation mapping",
      moveUp: "Move translation mapping up",
      moveDown: "Move translation mapping down",
    },
    backend: {
      label: "Translation backend",
      ync: "YNC",
      local: "Local",
    },
    localModel: {
      label: "Local translation model",
    },
  },
  speechSettings: {
    title: "Text-to-speech settings",
    talker: {
      label: "Talker",
      description: "YNC talker name, for example: Zundamon-normal/VOICEVOX.",
      refresh: "Refresh",
      empty: "Refresh the talker list",
    },
    backend: {
      label: "Speech backend",
      ync: "YNC",
      localTts: "Local TTS",
    },
    localTtsVoice: {
      label: "Model",
    },
    localTtsLanguage: {
      label: "Language",
    },
    localTtsSpeaker: {
      label: "Speaker",
    },
    outputAudioDevice: {
      label: "Output device",
      placeholder: "Default output device",
    },
    volume: {
      label: "Volume (dB)",
    },
    neoReadAloudWarning:
      "When sending text to YNC and using Parapper text-to-speech together, configure YNC to skip reading the main text aloud. Otherwise main-text speech and translation speech can enter the same speech queue and delay translation speech.",
    mapping: {
      sourceLang: "Recognition language",
      anyLanguage: "All languages",
      title: "Text-to-speech mappings",
      targetLang: "Translation target",
      addRow: "Add text-to-speech mapping",
      deleteRow: "Delete text-to-speech mapping",
      mute: "Mute text-to-speech mapping",
      unmute: "Unmute text-to-speech mapping",
      moveUp: "Move text-to-speech mapping up",
      moveDown: "Move text-to-speech mapping down",
      sourceKind: {
        recognition: "ASR",
        translation: "MT",
      },
    },
    stopButton: "Interrupt speech",
  },
} as const;
