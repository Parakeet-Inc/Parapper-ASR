use std::sync::Arc;

use anyhow::{Context, Result};
use jni::{
    Executor, JavaVM,
    objects::{JObject, JObjectArray},
};

// Public Android AudioManager and AudioDeviceInfo constants.
const GET_DEVICES_OUTPUTS: i32 = 2;
const TYPE_BUILTIN_SPEAKER_SAFE: i32 = 24;

pub(super) fn notification_speaker_ids() -> Result<Vec<i32>> {
    // CPAL reports both built-in speaker types as Speaker. Read the platform type
    // to exclude notification/alarm routes while keeping ordinary playback speakers.
    let android = ndk_context::android_context();
    // SAFETY: Tauri's Android runtime provides the process VM and a global context reference.
    let vm = unsafe { JavaVM::from_raw(android.vm().cast())? };
    let context = unsafe { JObject::from_raw(android.context().cast()) };

    Executor::new(Arc::new(vm))
        .with_attached(|env| -> jni::errors::Result<_> {
            let audio_service = env.new_string("audio")?;
            let manager = env
                .call_method(
                    &context,
                    "getSystemService",
                    "(Ljava/lang/String;)Ljava/lang/Object;",
                    &[(&audio_service).into()],
                )?
                .l()?;
            let devices = JObjectArray::from(
                env.call_method(
                    &manager,
                    "getDevices",
                    "(I)[Landroid/media/AudioDeviceInfo;",
                    &[GET_DEVICES_OUTPUTS.into()],
                )?
                .l()?,
            );
            let mut ids = Vec::new();
            for index in 0..env.get_array_length(&devices)? {
                let device = env.get_object_array_element(&devices, index)?;
                let device = env.auto_local(device);
                if env.call_method(&device, "getType", "()I", &[])?.i()?
                    == TYPE_BUILTIN_SPEAKER_SAFE
                {
                    ids.push(env.call_method(&device, "getId", "()I", &[])?.i()?);
                }
            }
            Ok(ids)
        })
        .context("Could not identify Android notification speaker routes")
}
