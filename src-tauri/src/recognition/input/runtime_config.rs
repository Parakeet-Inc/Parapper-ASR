use crate::{config::ParapperConfig, recognition::config::stt_runtime_parameters};
use anyhow::{Result, anyhow};
use parapper_stt_engine::SourceId;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, Ordering},
};

pub(crate) struct RuntimeConfigState {
    config: RwLock<Arc<ParapperConfig>>,
    revision: AtomicU64,
}

impl RuntimeConfigState {
    pub(crate) fn new(config: ParapperConfig) -> Self {
        Self {
            config: RwLock::new(Arc::new(config)),
            revision: AtomicU64::new(0),
        }
    }

    pub(crate) fn replace(&self, config: ParapperConfig) {
        if let Ok(mut current) = self.config.write() {
            if **current == config {
                return;
            }
            *current = Arc::new(config);
            // Publish the revision while the write lock still owns the matching Arc. A
            // consumer that observes this revision either blocks on this writer or reads a
            // later complete pair; it cannot pair this revision with the previous config.
            self.revision.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn snapshot(&self) -> Result<ParapperConfig> {
        self.config
            .read()
            .map(|config| (**config).clone())
            .map_err(|_| anyhow!("runtime config lock is poisoned"))
    }

    pub(super) fn take_updated_config(
        &self,
        cursor: &mut RuntimeConfigCursor,
    ) -> Option<RuntimeConfigUpdate> {
        if self.revision.load(Ordering::Acquire) == cursor.revision {
            return None;
        }

        // Writers update the Arc and publish its revision under the same write lock. Reading
        // both while holding the corresponding read lock keeps the snapshot pair coherent,
        // including when several intermediate revisions are coalesced.
        let config = self.config.read().ok()?;
        let revision = self.revision.load(Ordering::Acquire);
        if revision == cursor.revision {
            return None;
        }
        let config = config.clone();
        cursor.revision = revision;
        Some(RuntimeConfigUpdate { revision, config })
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct RuntimeConfigCursor {
    pub(super) revision: u64,
}

#[derive(Debug, Clone)]
pub(super) struct RuntimeConfigUpdate {
    pub(super) revision: u64,
    pub(super) config: Arc<ParapperConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RuntimeConfigDirty {
    pub(super) bits: u8,
}

impl RuntimeConfigDirty {
    pub(super) const AUDIO: u8 = 1 << 0;
    pub(super) const VAD: u8 = 1 << 1;
    const DRIVER: u8 = 1 << 2;

    pub(super) fn between(current: &ParapperConfig, next: &ParapperConfig) -> Self {
        let mut bits = 0;
        if current.input.volume_db.to_bits() != next.input.volume_db.to_bits()
            || current.input.muted != next.input.muted
        {
            bits |= Self::AUDIO;
        }
        if current.segmentation.vad_threshold.to_bits() != next.segmentation.vad_threshold.to_bits()
        {
            bits |= Self::VAD;
        }
        if driver_config_changed(current, next) {
            bits |= Self::DRIVER;
        }
        Self { bits }
    }

    pub(super) fn is_empty(self) -> bool {
        self.bits == 0
    }

    pub(super) fn vad(self) -> bool {
        self.bits & Self::VAD != 0
    }

    pub(super) fn driver(self) -> bool {
        self.bits & Self::DRIVER != 0
    }
}

fn driver_config_changed(current: &ParapperConfig, next: &ParapperConfig) -> bool {
    stt_runtime_parameters(current) != stt_runtime_parameters(next)
}

/// Resolves the configuration owned by a scheduler source.  In profile mode,
/// the shared state intentionally contains every profile, but each lane must
/// only observe the one selected at startup by its source identity.
pub(super) fn resolve_runtime_config_for_source(
    config: &ParapperConfig,
    source_id: &SourceId,
    profile_mode: bool,
) -> Result<ParapperConfig> {
    if profile_mode {
        config.config_for_stt_profile(&source_id.to_string())
    } else {
        Ok(config.clone())
    }
}
