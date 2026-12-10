mod adapter_test;
mod corpus;
mod fixtures;
mod integration_test;
#[cfg(feature = "real-asr-tests")]
mod system_test;

pub(crate) use fixtures::tauri_test_handle;
