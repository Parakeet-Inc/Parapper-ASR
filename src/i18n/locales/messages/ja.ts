export const messages = {
  tooltip: {
    runtimeLocked: "ASR中は変更できません。",
    neoHttpDisabled:
      "ゆかコネNEOへの送信がOFFのため利用できません。接続タブでONにしてください。",
    nativeConnectionsDisabled: "このOSでは外部ツール連携を利用できません。",
    missingModels: "モデルが未準備です。先にモデルをダウンロードしてください。",
    startRecognition: "ASRを開始します。",
    stopRecognition: "ASRを停止します。",
  },
  notifications: {
    configSaved: {
      title: "変更を反映しました",
      message: "反映した設定は次回起動時にも使われます。",
    },
    configSaveFailed: {
      title: "設定の保存に失敗しました",
    },
    configPresetsLoadFailed: {
      title: "保存済み設定の読み込みに失敗しました",
    },
    configPresetSaved: {
      title: "設定を保存しました",
      message: "{{name}} を保存しました。",
    },
    configPresetSaveFailed: {
      title: "設定プリセットの保存に失敗しました",
    },
    configPresetDeleted: {
      title: "設定プリセットを削除しました",
      message: "{{name}} を削除しました。",
    },
    configPresetDeleteFailed: {
      title: "設定プリセットの削除に失敗しました",
    },
    configPresetApplied: {
      title: "設定プリセットを反映しました",
      message: "{{name}} を反映しました。",
    },
    audioDeviceSaveFailed: {
      title: "デバイス設定の反映に失敗しました",
    },
    sttProfileAddFailed: {
      title: "STTプロファイルを追加できません",
      message: "未使用の入力デバイスチャンネルがありません。",
    },
    audioDeviceRefreshFailed: {
      title: "デバイス一覧の更新に失敗しました",
    },
    neoPortNotFound: {
      title: "NEO HTTP API portが見つかりません",
      message: "ゆかコネNEOの設定を確認してください。",
    },
    neoPortDetected: {
      title: "NEO HTTP API portを検出しました",
      message: "{{port}} を設定に反映しました。",
    },
    pluginPortNotFound: {
      title: "翻訳/発話プラグイン HTTP portが見つかりません",
      message: "ゆかコネNEOの翻訳/発話連携サーバプラグインを確認してください。",
    },
    pluginPortDetected: {
      title: "翻訳/発話プラグイン HTTP portを検出しました",
      message: "{{port}} を設定に反映しました。",
    },
    connectionNotFound: {
      neo: {
        title: "NEO not found",
        message: "ゆかコネNEOへの送信がONですが、ゆかコネNEOが見つかりません。",
        detectedPortMessage:
          "設定されているNEO HTTP API portは {{configuredPort}} ですが、ゆかコネNEOは {{detectedPort}} で起動しています。接続設定で検索を押すか、portを {{detectedPort}} に変更してください。",
      },
      vrchat: {
        title: "VRChat not found",
        message: "VRChat連携がONですが、VRChat OSCQueryが見つかりません。",
      },
    },
    csvSaved: {
      title: "CSVを保存しました",
    },
    csvSaveFailed: {
      title: "CSV保存に失敗しました",
    },
    configReset: {
      title: "設定をリセットしました",
      message: "デフォルト設定を反映し、次回起動時にも使われます。",
    },
    audioNotPlayable: {
      title: "再生できる音声がありません",
      message: "ASR入力音声の再生デバッグをONにしてからASRしてください。",
    },
    audioNotSavable: {
      title: "保存できる音声がありません",
      message: "ASR入力音声の再生デバッグをONにしてからASRしてください。",
    },
    audioSaved: {
      title: "ASR入力音声を保存しました",
    },
    audioSaveFailed: {
      title: "ASR入力音声の保存に失敗しました",
    },
    modelsPrepared: {
      title: "モデルを準備しました",
    },
    voiceListLoadFailed: {
      title: "話者リストの取得に失敗しました",
    },
    speechStopFailed: {
      title: "読み上げ中断に失敗しました",
    },
    loopbackPermissionRequired: {
      title: "システム音声録音の許可が必要です",
      message:
        "システム設定 →「プライバシーとセキュリティ」→「システム音声の録音」で Parapper を許可してください。許可しないとスピーカー音声は無音のままになります。",
    },
  },
  downloadProgress: {
    downloading: "ダウンロード中",
    verifying: "ファイルを検証中",
    extracting: "展開中（処理済み）",
    completed: "準備完了",

    label: "{{file}} ({{index}} / {{total}})",
  },
} as const;
