export const messages = {
  tooltip: {
    runtimeLocked: "This cannot be changed while ASR is running.",
    neoHttpDisabled:
      "YNC sending is off. Enable it in the Connection tab to use this.",
    nativeConnectionsDisabled:
      "External tool connections are not available on this OS.",
    missingModels: "Models are not ready. Download models first.",
    startRecognition: "Start ASR.",
    stopRecognition: "Stop ASR.",
  },
  notifications: {
    configSaved: {
      title: "Changes applied",
      message: "Applied settings will also be used on the next launch.",
    },
    configSaveFailed: {
      title: "Failed to save settings",
    },
    configPresetsLoadFailed: {
      title: "Failed to load saved settings",
    },
    configPresetSaved: {
      title: "Settings saved",
      message: "Saved {{name}}.",
    },
    configPresetSaveFailed: {
      title: "Failed to save settings preset",
    },
    configPresetDeleted: {
      title: "Settings preset deleted",
      message: "Deleted {{name}}.",
    },
    configPresetDeleteFailed: {
      title: "Failed to delete settings preset",
    },
    configPresetApplied: {
      title: "Settings preset applied",
      message: "Applied {{name}}.",
    },
    audioDeviceSaveFailed: {
      title: "Failed to apply device settings",
    },
    sttProfileAddFailed: {
      title: "Could not add STT profile",
      message: "There is no unused input-device channel.",
    },
    audioDeviceRefreshFailed: {
      title: "Failed to refresh device list",
    },
    neoPortNotFound: {
      title: "NEO HTTP API port was not found",
      message: "Check the YNC settings.",
    },
    neoPortDetected: {
      title: "Detected NEO HTTP API port",
      message: "Applied {{port}} to the settings.",
    },
    pluginPortNotFound: {
      title: "Translation/speech plugin HTTP port was not found",
      message: "Check the YNC translation/speech server plugin.",
    },
    pluginPortDetected: {
      title: "Detected translation/speech plugin HTTP port",
      message: "Applied {{port}} to the settings.",
    },
    connectionNotFound: {
      neo: {
        title: "NEO not found",
        message: "Sending to YNC is enabled, but YNC was not found.",
        detectedPortMessage:
          "The configured NEO HTTP API port is {{configuredPort}}, but YNC is running on {{detectedPort}}. Press Search in connection settings or change the port to {{detectedPort}}.",
      },
      vrchat: {
        title: "VRChat not found",
        message:
          "VRChat integration is enabled, but VRChat OSCQuery was not found.",
      },
    },
    csvSaved: {
      title: "CSV saved",
    },
    csvSaveFailed: {
      title: "Failed to save CSV",
    },
    configReset: {
      title: "Settings reset",
      message:
        "Default settings were applied and will be used on the next launch.",
    },
    audioNotPlayable: {
      title: "No playable audio",
      message: "Enable ASR input audio playback debug before ASR.",
    },
    audioNotSavable: {
      title: "No audio to save",
      message: "Enable ASR input audio playback debug before ASR.",
    },
    audioSaved: {
      title: "ASR input audio saved",
    },
    audioSaveFailed: {
      title: "Failed to save ASR input audio",
    },
    modelsPrepared: {
      title: "Models prepared",
    },
    voiceListLoadFailed: {
      title: "Failed to load voice list",
    },
    speechStopFailed: {
      title: "Failed to interrupt speech",
    },
    loopbackPermissionRequired: {
      title: "System Audio Recording permission required",
      message:
        "Allow Parapper to record system audio in System Settings → Privacy & Security → System Audio Recording, otherwise speaker capture stays silent.",
    },
  },
  downloadProgress: {
    downloading: "Downloading",
    verifying: "Verifying file",
    extracting: "Extracting (processed)",
    completed: "Ready",

    label: "{{file}} ({{index}} / {{total}})",
  },
} as const;
