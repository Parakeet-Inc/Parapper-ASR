export const connections = {
  lanConnection: {
    connect: "Connect to Parapper on the LAN",
    disconnect: "Disconnect from Parapper",
    pairing: "Child device pairing",
    pairingConnected: "Child device connected · Pairing settings",
    receiveTitle: "Receive captions from a child device",
    receiveHelp: "The PC receives captions between Start and Stop.",
    childType: "Child device type",
    androidApp: "Android app",
    browser: "Browser",
    browserUrl: "Browser app URL",
    bindIp: "This PC’s LAN IPv4 address",
    automaticAddress: "Leave blank to select automatically",
    scanFromAndroid:
      "On Android, go to Settings > Output > Connection and select “Connect to Parapper on the LAN” to scan this code.",
    scanFromBrowser:
      "Open this QR code on a device on the same LAN to connect. Multiple devices can use the same code.",
    qrValidity_one: "This code is valid for {{count}} minute.",
    qrValidity_other: "This code is valid for {{count}} minutes.",
    qrLabel: "Child device pairing QR code",
    childConnected: "Child device connected",
    waiting: "Waiting for a connection",
    stopReceiving: "End child device connection",
    reissueQr: "Generate a new QR code",
    showQr: "Show QR code",
    closePairing: "Close pairing settings",
    childName: "Child device name",
    childNamePlaceholder: "Example: My phone",
    scanPrompt: "Scan the pairing QR code from Parapper on your PC.",
    pcConnected: "Connected to the PC",
    localNetworkPermission: "Allow local network access if your browser asks.",
    profileCompatibility:
      "Update the PC app and issue a new QR code to change the device name and color while connected.",
    errors: {
      receiverNotAvailable: "LAN caption reception is available on the PC app.",
      receiverStartFailed: "Could not start LAN caption reception.",
      statusFailed: "Could not read the LAN connection status.",
      disconnectFailed: "Could not close the LAN connection.",
      invalidLanAddress: "Enter a valid LAN IPv4 address.",
      addressUnavailable:
        "Could not select a LAN IPv4 address automatically. Enter this PC’s LAN IPv4 address.",
      invalidBrowserUrl:
        "Enter the browser app’s HTTPS URL. HTTP is available for local tests on localhost.",
      profileDisabled:
        "Enable the LAN STT profile before opening pairing settings.",
      addressInUse:
        "End the child device connection before changing the LAN address.",
      qrTooLong: "The pairing URL is too long to fit in a QR code.",
      invalidChildName:
        "Use up to 32 characters for the child device name and omit control characters.",
      invalidNativeQr:
        "Scan the Android app pairing QR code from Parapper on the PC.",
      invalidQr:
        "This pairing QR code is invalid. Generate a new one on the PC.",
      expiredQr:
        "The pairing QR code has expired. Generate a new one on the PC.",
      unsupportedWebTransport: "This browser does not support WebTransport.",
      connectTimeout:
        "The connection to the PC timed out. Check that both devices are on the same LAN and the QR code is still valid.",
      connectFailed:
        "Could not connect to the PC. Check that both devices are on the same LAN and the QR code is still valid. If prompted, allow local network access.",
      alreadyConnected: "This device is already connected to the PC.",
      profileUpdateFailed: "Could not update the device name and color.",
      scannerUnavailable: "Could not open the camera to scan the QR code.",
      cameraPermissionDenied: "Allow camera access to scan the QR code.",
    },
  },
  connectionSettings: {
    streamingEnabled: "Enable HTTP / WebSocket connection (Developers)",
    connectionMode: "Connection mode",
    neoProfiles: "STT profiles sent to YNC NEO",
    httpUrl: "HTTP destination URL",
    httpProfiles: "STT profiles sent over HTTP",
    httpPayloadExample: "Example HTTP payload",
    bindAddress: "Bind address",
    port: "WebSocket port",
    apiKey: "API key",
    apiKeyPlaceholder: "Optional for local connections",
    outputMode: "Recognition output",
    webSocketOnly: "WebSocket only",
    webSocketAndDesktop: "WebSocket + desktop integrations",
    endpoint: "Endpoint: ws://{{address}}:{{port}}/ws/recognition",
  },
  externalAppSettings: {
    yncEnabled: "Connect to YNC",
    yncPlugin: "YNC translation plugin",
  },
} as const;
