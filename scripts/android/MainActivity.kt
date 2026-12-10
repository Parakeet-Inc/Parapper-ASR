package com.parakeet_inc.parapper

import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.os.Bundle
import androidx.activity.enableEdgeToEdge

class MainActivity : TauriActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    // Load the AAR's runtime before Rust creates an inference session.
    System.loadLibrary("onnxruntime")
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    val config = resources.configuration
    val isTelevision = (config.uiMode and Configuration.UI_MODE_TYPE_MASK) ==
      Configuration.UI_MODE_TYPE_TELEVISION
    if (!isTelevision && config.smallestScreenWidthDp in 1..599) {
      requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
    }
  }
}
