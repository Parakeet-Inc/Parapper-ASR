export const connections = {
  lanConnection: {
    connect: "LAN内のParapperに接続",
    disconnect: "Parapperから切断",
    pairing: "子機の接続設定",
    pairingConnected: "子機接続中・接続設定",
    receiveTitle: "子機から字幕を受信",
    receiveHelp: "子機からの字幕は、PC版のスタートからストップまで受信します。",
    childType: "接続する子機",
    androidApp: "Androidアプリ",
    browser: "ブラウザ",
    browserUrl: "ブラウザ版のURL",
    bindIp: "このPCのLAN IPv4アドレス",
    automaticAddress: "空欄で自動選択",
    scanFromAndroid:
      "Android版Parapperの「設定 > 出力 > 接続」で「LAN内のParapperに接続」を選び、読み取ってください。",
    scanFromBrowser:
      "同じLANの端末でこのQRコードを開くと接続が始まります。同じコードで複数台を接続できます。",
    qrValidity_other: "有効期限は{{count}}分です。",
    qrLabel: "子機接続用QRコード",
    childConnected: "子機接続中",
    waiting: "接続待機中",
    stopReceiving: "子機との接続を終了",
    reissueQr: "QRコードを再発行",
    showQr: "QRコードを表示",
    closePairing: "子機の接続設定を閉じる",
    childName: "子機名",
    childNamePlaceholder: "例：手元のスマホ",
    scanPrompt: "PC版Parapperの接続用QRコードを読み取ってください。",
    pcConnected: "PCに接続済み",
    localNetworkPermission:
      "ローカルネットワークへのアクセスを求められた場合は許可してください。",
    profileCompatibility:
      "接続中に子機名と表示色を変更するには、PC版を更新して新しいQRコードを発行してください。",
    errors: {
      receiverNotAvailable: "LAN字幕の受信はPC版で利用できます。",
      receiverStartFailed: "LAN字幕の受信を開始できませんでした。",
      statusFailed: "LAN接続の状態を取得できませんでした。",
      disconnectFailed: "LAN接続を終了できませんでした。",
      invalidLanAddress: "有効なLAN IPv4アドレスを入力してください。",
      addressUnavailable:
        "LAN IPv4アドレスを自動選択できませんでした。このPCのLAN IPv4アドレスを入力してください。",
      invalidBrowserUrl:
        "ブラウザ版のHTTPS URLを入力してください。localhostでのテストにはHTTPを使用できます。",
      profileDisabled: "LAN受信用のSTTプロファイルを有効にしてください。",
      addressInUse:
        "LANアドレスを変更する前に、子機との接続を終了してください。",
      qrTooLong: "接続用URLが長すぎてQRコードに収まりません。",
      invalidChildName:
        "子機名は制御文字を含めず、32文字以内で入力してください。",
      invalidNativeQr:
        "PC版ParapperのAndroidアプリ用QRコードを読み取ってください。",
      invalidQr: "接続用QRコードが無効です。PC版で再発行してください。",
      expiredQr:
        "接続用QRコードの有効期限が切れました。PC版で再発行してください。",
      unsupportedWebTransport: "このブラウザはWebTransportに対応していません。",
      connectTimeout:
        "PCとの接続がタイムアウトしました。同じLANに接続していることと、QRコードの有効期限を確認してください。",
      connectFailed:
        "PCに接続できませんでした。同じLANに接続していることと、QRコードの有効期限を確認してください。ローカルネットワークへのアクセスを求められた場合は許可してください。",
      alreadyConnected: "すでにPCと接続しています。",
      profileUpdateFailed: "子機名と表示色を更新できませんでした。",
      scannerUnavailable: "QRコードを読み取るカメラを起動できませんでした。",
      cameraPermissionDenied:
        "QRコードを読み取るにはカメラへのアクセスを許可してください。",
    },
  },
  connectionSettings: {
    streamingEnabled: "HTTP / WebSocket接続をする（開発者向け）",
    connectionMode: "接続モード",
    neoProfiles: "ゆかコネNEOへ送信するSTTプロファイル",
    httpUrl: "HTTP送信先URL",
    httpProfiles: "HTTPで送信するSTTプロファイル",
    httpPayloadExample: "HTTPで送信する値の例",
    bindAddress: "待受アドレス",
    port: "WebSocket port",
    apiKey: "API key",
    apiKeyPlaceholder: "ローカル接続では省略可",
    outputMode: "認識結果の出力先",
    webSocketOnly: "WebSocketのみ",
    webSocketAndDesktop: "WebSocket + 画面/連携",
    endpoint: "接続先: ws://{{address}}:{{port}}/ws/recognition",
  },
  externalAppSettings: {
    yncEnabled: "ゆかコネNEOに接続する",
    yncPlugin: "ゆかコネ翻訳プラグイン",
  },
} as const;
