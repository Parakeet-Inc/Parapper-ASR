use super::{
    FusedTdtDurationExpansion,
    dag::{FNV_OFFSET_BASIS, FusedTdtDagNode, merge_and_prune_dag_nodes, tdt_duration_candidates},
};
use std::sync::Arc;

#[test]
fn dag_merges_after_pruning_and_does_not_refill_the_freed_slot() {
    let node = |score, sequence_hash| FusedTdtDagNode {
        score,
        sequence_hash,
        emitted_count: 1,
        last_token: Some(0),
        state: Arc::new(()),
        frame: 1,
        history: None,
        symbols_since_advance: 0,
        hotword_state: 0,
    };
    let merged = merge_and_prune_dag_nodes(
        vec![
            node(-1.0, FNV_OFFSET_BASIS),
            node(-2.0, FNV_OFFSET_BASIS),
            node(-3.0, FNV_OFFSET_BASIS + 1),
        ],
        2,
    );

    assert_eq!(merged.len(), 1, "merge must not refill from the third path");
    let expected = -1.0 + (-1.0_f32).exp().ln_1p();
    assert!((merged[0].score - expected).abs() < 1.0e-6);
}

#[test]
fn duration_argmax_keeps_one_duration_and_blank_falls_back_to_best_positive() {
    let log_probs = vec![0.0, -3.0, -2.0, -1.0, -4.0];

    assert_eq!(
        tdt_duration_candidates(&log_probs, FusedTdtDurationExpansion::Argmax, true),
        vec![(0, 0.0)]
    );
    assert_eq!(
        tdt_duration_candidates(&log_probs, FusedTdtDurationExpansion::Argmax, false),
        vec![(3, -1.0)]
    );
    assert_eq!(
        tdt_duration_candidates(&log_probs, FusedTdtDurationExpansion::All, false),
        vec![(1, -3.0), (2, -2.0), (3, -1.0), (4, -4.0)]
    );
}
