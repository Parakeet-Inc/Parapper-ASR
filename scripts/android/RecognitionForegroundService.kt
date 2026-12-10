package com.parakeet_inc.parapper

import android.app.KeyguardManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.content.ContextCompat
import app.tauri.plugin.Channel
import app.tauri.plugin.Invoke

class RecognitionForegroundService : Service() {
  private data class Session(val generation: Int, val onStopped: Channel)
  private data class StartRequest(val session: Session, val invoke: Invoke)

  companion object {
    private const val CHANNEL_ID = "speech_recognition"
    private const val NOTIFICATION_ID = 7101
    private const val STOP = "com.parakeet_inc.parapper.STOP_RECOGNITION"
    private const val GENERATION = "generation"
    // Requests and service lifecycle callbacks are serialized on Android's main thread.
    private var pending: StartRequest? = null
    private var running: RecognitionForegroundService? = null

    internal fun start(context: Context, args: RecognitionServiceArgs, invoke: Invoke) {
      if (pending != null) {
        invoke.reject("Speech recognition service is already starting")
        return
      }
      pending = StartRequest(Session(args.generation, args.onStopped), invoke)
      try {
        context.startForegroundService(
          Intent(context, RecognitionForegroundService::class.java)
            .putExtra(GENERATION, args.generation)
        )
      } catch (error: RuntimeException) {
        pending = null
        invoke.reject("Could not start the speech recognition service", error)
      }
    }

    internal fun stop(context: Context) {
      val request = pending
      pending = null
      running = null
      request?.invoke?.reject("Speech recognition service startup was cancelled")
      context.stopService(Intent(context, RecognitionForegroundService::class.java))
    }

    internal fun updatePreview(args: RecognitionPreviewArgs) {
      val service = running ?: return
      if (service.active?.generation != args.generation) return
      service.lastPreview = args.text
      service.refreshNotification()
    }
  }

  private var active: Session? = null
  private var lastPreview: String? = null
  private val notifications by lazy { getSystemService(NotificationManager::class.java) }
  private val lockScreenReceiver = object : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
      // Replace the previous text even when the screen locks between utterances.
      refreshNotification(hidePreview = intent.action == Intent.ACTION_SCREEN_OFF)
    }
  }

  override fun onCreate() {
    super.onCreate()
    notifications.createNotificationChannel(
      NotificationChannel(
        CHANNEL_ID,
        getString(R.string.recognition_service_channel),
        NotificationManager.IMPORTANCE_LOW
      )
    )
    val filter = IntentFilter(Intent.ACTION_SCREEN_OFF).apply {
      addAction(Intent.ACTION_SCREEN_ON)
      addAction(Intent.ACTION_USER_PRESENT)
    }
    ContextCompat.registerReceiver(this, lockScreenReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
  }

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    val generation = intent?.getIntExtra(GENERATION, 0)
    if (intent?.action == STOP) {
      active?.takeIf { it.generation == generation }?.let {
        it.onStopped.sendObject(it.generation)
      }
      return START_NOT_STICKY
    }

    val request = pending?.takeIf { it.session.generation == generation }
    if (request == null) {
      if (active == null) stopSelf(startId)
      return START_NOT_STICKY
    }
    pending = null
    try {
      lastPreview = null
      val notification = notification(request.session.generation, null)
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
        startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
      } else {
        startForeground(NOTIFICATION_ID, notification)
      }
      active = request.session
      running = this
      request.invoke.resolve()
    } catch (error: RuntimeException) {
      request.invoke.reject("Could not promote the speech recognition service", error)
      stopSelf(startId)
    }
    return START_NOT_STICKY
  }

  override fun onDestroy() {
    val session = active
    active = null
    lastPreview = null
    if (running === this) running = null
    unregisterReceiver(lockScreenReceiver)
    stopForeground(STOP_FOREGROUND_REMOVE)
    session?.onStopped?.sendObject(session.generation)
    super.onDestroy()
  }

  private fun refreshNotification(hidePreview: Boolean = false) {
    val generation = active?.generation ?: return
    if (running !== this || !notifications.areNotificationsEnabled()) return
    val isInteractive = getSystemService(PowerManager::class.java).isInteractive
    val isLocked = getSystemService(KeyguardManager::class.java).isKeyguardLocked
    val preview = lastPreview.takeIf { !hidePreview && isInteractive && !isLocked }
    notifications.notify(NOTIFICATION_ID, notification(generation, preview))
  }

  private fun notification(generation: Int, preview: String?): Notification {
    val publicVersion = notificationBuilder(generation)
      .setVisibility(Notification.VISIBILITY_PUBLIC)
      .build()
    return notificationBuilder(generation)
      .setVisibility(Notification.VISIBILITY_PRIVATE)
      .setPublicVersion(publicVersion)
      .setContentText(preview)
      .build()
  }

  private fun notificationBuilder(generation: Int): Notification.Builder {
    val flags = PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
    val launch = Intent(this, MainActivity::class.java)
      .setAction(Intent.ACTION_MAIN)
      .addCategory(Intent.CATEGORY_LAUNCHER)
      .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    val stop = Intent(this, RecognitionForegroundService::class.java)
      .setAction(STOP)
      .putExtra(GENERATION, generation)
    return Notification.Builder(this, CHANNEL_ID)
      .setContentTitle(getString(R.string.recognition_service_running))
      .setSmallIcon(android.R.drawable.ic_btn_speak_now)
      .setOngoing(true)
      .setOnlyAlertOnce(true)
      .setContentIntent(PendingIntent.getActivity(this, 0, launch, flags))
      .addAction(
        Notification.Action.Builder(
          null,
          getString(R.string.recognition_service_stop),
          PendingIntent.getService(this, generation, stop, flags)
        ).build()
      )
  }
}
