package com.parakeet_inc.parapper

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import app.tauri.PermissionState
import app.tauri.annotation.Command
import app.tauri.annotation.InvokeArg
import app.tauri.annotation.Permission
import app.tauri.annotation.PermissionCallback
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Channel
import app.tauri.plugin.Invoke
import app.tauri.plugin.Plugin

private const val MICROPHONE = "microphone"
private const val NOTIFICATIONS = "notifications"
private const val NOTIFICATION_PREFERENCES = "speech_recognition_notification"
private const val NOTIFICATION_DECLINED = "declined"

@InvokeArg
class RecognitionServiceArgs {
  var generation: Int = 0
  lateinit var onStopped: Channel
}

@InvokeArg
class RecognitionPreviewArgs {
  var generation: Int = 0
  var text: String = ""
}

@TauriPlugin(permissions = [
  Permission(strings = [Manifest.permission.RECORD_AUDIO], alias = MICROPHONE),
  Permission(strings = [Manifest.permission.POST_NOTIFICATIONS], alias = NOTIFICATIONS)
])
class MicrophonePermissionPlugin(private val hostActivity: Activity) : Plugin(hostActivity) {
  @Command
  fun requestMicrophone(invoke: Invoke) {
    if (getPermissionState(MICROPHONE) == PermissionState.GRANTED) {
      invoke.resolveObject("granted")
      return
    }
    requestPermissionForAlias(MICROPHONE, invoke, "onMicrophonePermissionResult")
  }

  @PermissionCallback
  fun onMicrophonePermissionResult(invoke: Invoke) {
    val status = when (getPermissionState(MICROPHONE)) {
      PermissionState.GRANTED -> "granted"
      PermissionState.DENIED -> "settings_required"
      else -> "denied"
    }
    invoke.resolveObject(status)
  }

  @Command
  fun requestNotificationPermission(invoke: Invoke) {
    hostActivity.runOnUiThread {
      val lifecycle = (hostActivity as LifecycleOwner).lifecycle
      if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
        !lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED) ||
        hostActivity.isFinishing ||
        getPermissionState(NOTIFICATIONS) != PermissionState.PROMPT
      ) {
        invoke.resolve()
        return@runOnUiThread
      }

      val preferences = hostActivity.getSharedPreferences(NOTIFICATION_PREFERENCES, Context.MODE_PRIVATE)
      if (preferences.getBoolean(NOTIFICATION_DECLINED, false)) {
        invoke.resolve()
        return@runOnUiThread
      }

      AlertDialog.Builder(hostActivity)
        .setMessage(R.string.recognition_notification_question)
        .setPositiveButton(R.string.recognition_notification_accept) { _, _ ->
          requestPermissionForAlias(NOTIFICATIONS, invoke, "onNotificationPermissionResult")
        }
        .setNegativeButton(R.string.recognition_notification_decline) { _, _ ->
          preferences.edit().putBoolean(NOTIFICATION_DECLINED, true).apply()
          invoke.resolve()
        }
        .setOnCancelListener { invoke.resolve() }
        .show()
    }
  }

  @PermissionCallback
  fun onNotificationPermissionResult(invoke: Invoke) {
    invoke.resolve()
  }

  @Command
  fun startRecognitionService(invoke: Invoke) {
    val args = invoke.parseArgs(RecognitionServiceArgs::class.java)
    hostActivity.runOnUiThread {
      val lifecycle = (hostActivity as LifecycleOwner).lifecycle
      if (!lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
        invoke.reject("Start speech recognition while Parapper is visible")
        return@runOnUiThread
      }
      RecognitionForegroundService.start(hostActivity, args, invoke)
    }
  }

  @Command
  fun updateRecognitionPreview(invoke: Invoke) {
    val args = invoke.parseArgs(RecognitionPreviewArgs::class.java)
    hostActivity.runOnUiThread {
      try {
        RecognitionForegroundService.updatePreview(args)
        invoke.resolve()
      } catch (error: RuntimeException) {
        invoke.reject("Could not update the speech recognition notification", error)
      }
    }
  }

  @Command
  fun stopRecognitionService(invoke: Invoke) {
    hostActivity.runOnUiThread {
      RecognitionForegroundService.stop(hostActivity)
      invoke.resolve()
    }
  }

  @Command
  fun openMicrophoneSettings(invoke: Invoke) {
    val intent = Intent(
      Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
      Uri.fromParts("package", hostActivity.packageName, null)
    )
    hostActivity.startActivity(intent)
    invoke.resolve()
  }
}
