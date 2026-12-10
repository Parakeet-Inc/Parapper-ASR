export const recognition = {
  status: {
    vad: "VAD {{state}}",
    vrcMic: "VRC mic {{state}}",
    muted: "muted",
    open: "open",
    idle: "idle",
    ready: "ready",
    downloading: "downloading",
    missing: "missing",
    neoNotFound: "NEO not found",
    vrcNotFound: "VRChat not found",
    asrWarning: "ASR warning",
    recognition: {
      idle: "idle",
      waiting_for_client: "waiting for client",
      listening: "listening",
      draining: "draining",
      stopped: "stopped",
      error: "error",
    },
    vadState: {
      speech: "speech",
      silence: "silence",
    },
  },
  sttProfiles: {
    mappingInput: {
      label: "Input source (STT profile)",
      any: "All input sources",
      unassigned: "Unassigned",
    },
    selectorLabel: "STT profile",
    defaultName: "Profile {{number}}",
    add: "Add new",
    addLanInput: "Receive from a child device",
    lanInput: "Captions received from a child device",
    delete: "Delete profile",
    deleteFor: "Delete {{name}}",
    deleteConfirmationTitle: "Delete this profile?",
    deleteConfirmationBody:
      "{{name}} and its related STT settings will be deleted. This cannot be undone.",
    enabledFor: "Enable {{name}}",
    name: "Profile name",
    color: "Display color",
    colors: {
      green: "Green",
      blue: "Blue",
      violet: "Purple",
      red: "Red",
      orange: "Orange",
      yellow: "Yellow",
      white: "White",
    },
    volumeMuted: "Muted",
    volumeLabel: "Profile volume",
    mute: "Mute profile",
    unmute: "Unmute profile",
    inputLevel: "Input level",
    neoHttpEnabled: "Send to YNC NEO",
    neoHttpEnabledDescription:
      "Send recognition results from this STT profile to YNC NEO.",
    neoHttpEnabledFor: "Send {{name}} to YNC NEO",
    developerHttpEnabled: "Send over HTTP",
    developerHttpEnabledDescription:
      "Send recognition results from this STT profile to the developer HTTP connection.",
    developerHttpEnabledFor: "Send {{name}} over HTTP",
  },
  audioInputKind: {
    built_in: "Built-in microphone",
    usb: "USB input",
    bluetooth: "Bluetooth input",
    headset: "Headset",
  },
  audioOutputKind: {
    built_in_speaker: "Built-in speaker",
    earpiece: "Earpiece",
    usb: "USB output",
    bluetooth: "Bluetooth output",
    headset: "Wired headphones or headset",
    hdmi: "HDMI output",
    line: "Line output",
  },
  noiseCancellationSettings: {
    enable: {
      label: "Enable noise cancellation",
      description:
        "Use noise-cancelled audio for VAD. Choose separately whether ASR receives it.",
    },
    target: {
      label: "NC application",
      description:
        "VAD only keeps ASR audio unmodified while suppressing noise-triggered speech detection.",
      disabledTooltip:
        "Enable noise cancellation to choose where it is applied.",
    },
    model: {
      label: "NC model",
      description:
        "Choose the noise cancellation baseline. Additional methods and models can be added here later.",
      disabledTooltip: "Enable noise cancellation to choose a model.",
    },
  },
  recognitionLog: {
    title: "ASR log",
    empty: "No ASR text",
    partial: "pending",
    audioPlayTooltip: "Play the audio passed to ASR.",
    audioUnavailableTooltip:
      "This log row has no debug audio because ASR input audio playback debug was off.",
    audioSaveTooltip: "Save the audio passed to ASR as WAV.",
    playAriaLabel: "Play ASR input audio",
    downloadAriaLabel: "Save ASR input audio as WAV",
    csvHeaderText: "ASR text",
    csvHeaderTime: "Time",
    csvHeaderSeconds: "Seconds",
    csvHeaderElapsedMs: "Elapsed time (ms)",
  },
} as const;
