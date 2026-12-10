use std::sync::OnceLock;

use ort::execution_providers::CPUExecutionProvider;

static ORT_INIT: OnceLock<()> = OnceLock::new();

/// Initializes the process-wide ONNX Runtime environment once.
///
/// Every session gets the CPU execution provider with ONNX Runtime's CPU
/// memory arena enabled, as in ONNX Runtime's and sherpa-onnx's defaults.
/// `ort`'s `CPUExecutionProvider::default()` disables the arena, and the
/// environment's providers are applied after a session's own ones, so the
/// arena was off for every session: each run allocated its intermediate
/// tensors afresh, and the offline k2-v2 encoder took 1.57 times as
/// long per audio second, more for longer clips (diagnostics
/// `profile_asr_stages`, 2026-12-04). The arena keeps a session's largest
/// allocations for the session's lifetime.
///
/// This operation is idempotent, including when another library constructor
/// initialized the process-wide ONNX Runtime environment first.
pub fn init_onnx_runtime() {
    ORT_INIT.get_or_init(|| {
        let _ = ort::init()
            .with_name("parapper")
            .with_telemetry(false)
            .with_execution_providers([CPUExecutionProvider::default()
                .with_arena_allocator(true)
                .build()])
            .commit();
    });
}

#[cfg(test)]
mod tests {
    use super::init_onnx_runtime;

    #[test]
    fn shared_initializer_accepts_runtime_initialized_by_an_asr_constructor() {
        let _ = ort::init()
            .with_name("direct-asr-constructor")
            .with_telemetry(false)
            .commit();

        init_onnx_runtime();
    }
}
