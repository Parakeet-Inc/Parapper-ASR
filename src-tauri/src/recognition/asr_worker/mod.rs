mod pool;
mod queue;
mod runner;
mod startup;
mod worker;

pub(crate) use pool::{AsrRuntimePool, AsrRuntimePoolHandle};
pub(crate) use runner::EngineAsrRequestRunner;
pub(crate) use startup::{AsrWorkerStartupReport, AsrWorkerStartupResult, AsrWorkerStartupSender};
pub(crate) use worker::emit_asr_warning;

#[cfg(test)]
pub(crate) use parapper_stt_engine::ports::AsrRequestRunner;
#[cfg(test)]
pub(crate) use runner::NoopAsrRequestRunner;
#[cfg(test)]
pub(crate) use worker::run_engine_asr_request;
#[cfg(test)]
mod tests;
