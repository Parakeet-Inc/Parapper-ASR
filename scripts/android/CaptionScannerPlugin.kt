package com.parakeet_inc.parapper

import android.app.Activity
import androidx.activity.result.ActivityResult
import app.tauri.annotation.ActivityCallback
import app.tauri.annotation.Command
import app.tauri.annotation.InvokeArg
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import com.google.zxing.client.android.Intents
import com.journeyapps.barcodescanner.ScanContract
import com.journeyapps.barcodescanner.ScanOptions

@InvokeArg
class CaptionScanArgs {
  lateinit var prompt: String
}

@TauriPlugin
class CaptionScannerPlugin(private val activity: Activity) : Plugin(activity) {
  @Command
  fun scan(invoke: Invoke) {
    val args = invoke.parseArgs(CaptionScanArgs::class.java)
    val options = ScanOptions()
      .setDesiredBarcodeFormats(ScanOptions.QR_CODE)
      .setPrompt(args.prompt)
      .setBeepEnabled(false)
      .setOrientationLocked(false)
      .addExtra(Intents.Scan.SHOW_MISSING_CAMERA_PERMISSION_DIALOG, false)
    try {
      startActivityForResult(invoke, ScanContract().createIntent(activity, options), "scanResult")
    } catch (error: Exception) {
      invoke.reject("Could not launch QR scanner", error)
    }
  }

  @ActivityCallback
  fun scanResult(invoke: Invoke, result: ActivityResult) {
    val scan = ScanContract().parseResult(result.resultCode, result.data)
    val permissionDenied = scan.originalIntent?.getBooleanExtra(
      Intents.Scan.MISSING_CAMERA_PERMISSION,
      false
    ) ?: false
    invoke.resolve(
      JSObject()
        .put("value", scan.contents)
        .put("cameraPermissionDenied", permissionDenied)
    )
  }
}
