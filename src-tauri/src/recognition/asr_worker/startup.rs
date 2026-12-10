use parapper_stt_engine::SourceId;
use std::sync::mpsc::Sender;

pub(crate) type AsrWorkerStartupResult = Result<(), Vec<String>>;

#[derive(Debug)]
pub(crate) struct AsrWorkerStartupReport {
    pub(crate) source_id: SourceId,
    pub(crate) result: AsrWorkerStartupResult,
}

#[derive(Clone)]
pub(crate) struct AsrWorkerStartupSender {
    source_id: SourceId,
    sender: Sender<AsrWorkerStartupReport>,
}

impl AsrWorkerStartupSender {
    pub(crate) fn new(source_id: SourceId, sender: Sender<AsrWorkerStartupReport>) -> Self {
        Self { source_id, sender }
    }

    pub(crate) fn send(
        &self,
        result: AsrWorkerStartupResult,
    ) -> Result<(), std::sync::mpsc::SendError<AsrWorkerStartupReport>> {
        self.sender.send(AsrWorkerStartupReport {
            source_id: self.source_id.clone(),
            result,
        })
    }
}
