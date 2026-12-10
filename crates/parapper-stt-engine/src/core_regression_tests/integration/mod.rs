// These cross-boundary regressions intentionally complement the focused unit tests. They keep
// the production producer sequence (SegmentStarted -> SegmentExtended -> timeout check ->
// SegmentClosed) visible through request scheduling, result application, and final output.

mod corpus_audio;
mod display_audio;
mod driver_steps;
mod request_dispatch;
mod streaming;
mod timeout_and_replay;
mod turn_decision;
