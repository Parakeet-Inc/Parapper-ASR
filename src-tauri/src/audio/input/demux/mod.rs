mod channel_routing;

pub(super) use channel_routing::build_explicit_lanes;
pub(crate) use channel_routing::{
    DemuxControl, DemuxRunError, SourceQueueOverrun, run_demux, validate_explicit_channel_layout,
};

#[cfg(test)]
mod tests;
