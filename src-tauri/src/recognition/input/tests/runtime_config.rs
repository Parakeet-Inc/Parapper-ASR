use super::super::RuntimeConfigState;
use super::super::runtime_config::{
    RuntimeConfigCursor, RuntimeConfigDirty, resolve_runtime_config_for_source,
};
use super::fixtures::{assert_f32_close, stt_profile};
use crate::config::ParapperConfig;
use parapper_stt_engine::SourceId;
use std::sync::Arc;

#[test]
fn profile_runtime_update_resolves_only_the_source_owned_profile() {
    let profile_a = stt_profile("speaker-a", "Speaker A", None, None, 0);
    let profile_b = stt_profile("speaker-b", "Speaker B", None, None, 1);
    let initial = ParapperConfig {
        stt_profiles: vec![profile_a, profile_b],
        ..ParapperConfig::default()
    };
    let applied_a = resolve_runtime_config_for_source(&initial, &SourceId::from("speaker-a"), true)
        .expect("source A profile must resolve");
    let applied_b = resolve_runtime_config_for_source(&initial, &SourceId::from("speaker-b"), true)
        .expect("source B profile must resolve");

    let mut updated = initial.clone();
    let profile_b = updated
        .stt_profiles
        .iter_mut()
        .find(|profile| profile.id == "speaker-b")
        .expect("profile B must exist");
    profile_b.input.volume_db = -14.0;
    profile_b.input.muted = true;
    profile_b.segmentation.vad_threshold = 0.42;

    let next_a = resolve_runtime_config_for_source(&updated, &SourceId::from("speaker-a"), true)
        .expect("source A must still resolve after B changes");
    let next_b = resolve_runtime_config_for_source(&updated, &SourceId::from("speaker-b"), true)
        .expect("source B must resolve its updated profile");

    assert_eq!(
        RuntimeConfigDirty::between(&applied_a, &next_a),
        RuntimeConfigDirty { bits: 0 },
        "changing B must not reconfigure A's VAD, turn, or input gain"
    );
    assert_eq!(
        RuntimeConfigDirty::between(&applied_b, &next_b),
        RuntimeConfigDirty {
            bits: RuntimeConfigDirty::AUDIO | RuntimeConfigDirty::VAD,
        },
        "B mute and VAD changes must be applied only to B"
    );
    assert!(next_b.input.muted);
    updated
        .stt_profiles
        .retain(|profile| profile.id != "speaker-b");
    assert!(
        resolve_runtime_config_for_source(&updated, &SourceId::from("speaker-b"), true).is_err(),
        "a removed profile must fail closed instead of inheriting another source's config"
    );
}

#[test]
fn runtime_config_state_broadcasts_one_revision_once_to_each_cursor() {
    let initial = ParapperConfig::default();
    let state = RuntimeConfigState::new(initial.clone());
    let mut source_a = RuntimeConfigCursor::default();
    let mut source_b = RuntimeConfigCursor::default();

    assert!(
        state.take_updated_config(&mut source_a).is_none(),
        "initial config is already applied by startup and must not fan out on every loop step"
    );

    let updated = parapper_config! {
        vad_threshold: 0.42,
        ..ParapperConfig::default()
    };
    state.replace(updated.clone());

    let first_observation = state
        .take_updated_config(&mut source_a)
        .expect("source A must observe the frontend update");
    let independent_observation = state
        .take_updated_config(&mut source_b)
        .expect("source B must independently observe the same frontend update");
    assert_eq!(first_observation.revision, independent_observation.revision);
    assert!(Arc::ptr_eq(
        &first_observation.config,
        &independent_observation.config
    ));
    assert_f32_close(
        first_observation.config.segmentation.vad_threshold,
        updated.segmentation.vad_threshold,
    );
    assert_eq!(
        RuntimeConfigDirty::between(&initial, &first_observation.config),
        RuntimeConfigDirty {
            bits: RuntimeConfigDirty::VAD
        }
    );
    assert!(
        state.take_updated_config(&mut source_a).is_none(),
        "the same cursor must not receive one revision twice"
    );
}

#[test]
fn runtime_config_state_coalesces_revisions_to_the_latest_snapshot() {
    let initial = ParapperConfig::default();
    let state = RuntimeConfigState::new(initial.clone());
    let mut cursor = RuntimeConfigCursor::default();
    let intermediate = parapper_config! {
        input_volume_db: 6.0,
        ..initial.clone()
    };
    let latest = parapper_config! {
        vad_threshold: 0.42,
        ..initial.clone()
    };

    state.replace(intermediate);
    state.replace(latest.clone());

    let update = state
        .take_updated_config(&mut cursor)
        .expect("coalesced cursor must receive the latest config");
    assert_eq!(update.revision, 2);
    assert_eq!(update.config.as_ref(), &latest);
    assert_eq!(
        RuntimeConfigDirty::between(&initial, &update.config),
        RuntimeConfigDirty {
            bits: RuntimeConfigDirty::VAD
        },
        "the source-owned runtime must compare its applied config to the latest snapshot, not OR intermediate changes"
    );
}

#[test]
fn runtime_config_state_never_pairs_a_revision_with_another_revisions_snapshot() {
    const REPLACEMENTS: u64 = 64;
    const BASE_PORT: u16 = 15_000;

    let initial = ParapperConfig::default();
    let state = Arc::new(RuntimeConfigState::new(initial.clone()));
    let writer_state = state.clone();
    let writer = std::thread::spawn(move || {
        for revision in 1..=REPLACEMENTS {
            let mut config = ParapperConfig::default();
            config.neo.http_port =
                BASE_PORT + u16::try_from(revision).expect("test revision must fit the HTTP port");
            writer_state.replace(config);
        }
    });
    let mut cursor = RuntimeConfigCursor::default();
    while cursor.revision < REPLACEMENTS {
        if let Some(update) = state.take_updated_config(&mut cursor) {
            assert_eq!(
                update.config.neo.http_port,
                BASE_PORT
                    + u16::try_from(update.revision)
                        .expect("published test revision must fit the HTTP port"),
                "a consumer must observe the config Arc and revision from one publication"
            );
        } else {
            std::thread::yield_now();
        }
    }
    writer.join().expect("config writer must finish");
}

#[test]
fn runtime_config_state_equal_replace_does_not_advance_revision() {
    let initial = ParapperConfig::default();
    let state = RuntimeConfigState::new(initial.clone());
    let mut cursor = RuntimeConfigCursor::default();
    let first = parapper_config! {
        vad_threshold: 0.42,
        ..initial.clone()
    };
    state.replace(first.clone());
    let first_update = state
        .take_updated_config(&mut cursor)
        .expect("first changed config must advance the revision");

    state.replace(first.clone());
    assert!(
        state.take_updated_config(&mut cursor).is_none(),
        "an equal replacement must not publish another revision"
    );

    let second = parapper_config! {
        vad_threshold: 0.55,
        ..initial
    };
    state.replace(second);
    let second_update = state
        .take_updated_config(&mut cursor)
        .expect("the next changed config must still be published");
    assert_eq!(second_update.revision, first_update.revision + 1);
}

#[test]
fn runtime_config_state_marks_input_volume_update_without_driver_or_vad_dirty() {
    let initial = ParapperConfig::default();
    let state = RuntimeConfigState::new(initial.clone());
    let mut cursor = RuntimeConfigCursor::default();
    let updated = parapper_config! {
        input_volume_db: 6.0,
        ..ParapperConfig::default()
    };

    state.replace(updated.clone());

    let update = state
        .take_updated_config(&mut cursor)
        .expect("input volume update should be visible to the audio processor");
    assert_f32_close(update.config.input.volume_db, updated.input.volume_db);
    assert_eq!(
        RuntimeConfigDirty::between(&initial, &update.config),
        RuntimeConfigDirty {
            bits: RuntimeConfigDirty::AUDIO
        },
        "audio-only changes must not fan out to recognition driver or VAD stage"
    );
}

#[test]
fn delivery_only_config_update_replaces_snapshot_without_waking_stt_runtime() {
    let initial = ParapperConfig::default();
    let state = RuntimeConfigState::new(initial.clone());
    let mut cursor = RuntimeConfigCursor::default();
    let mut updated = initial.clone();
    updated.neo.http_port = 15521;

    state.replace(updated.clone());

    assert_eq!(
        state.snapshot().unwrap().neo.http_port,
        15521,
        "delivery config must remain visible through the shared snapshot"
    );
    let update = state
        .take_updated_config(&mut cursor)
        .expect("every consumer cursor must advance to the delivery-only revision");
    assert!(
        RuntimeConfigDirty::between(&initial, &update.config).is_empty(),
        "delivery-only changes must not wake the STT driver, VAD, or audio processor"
    );
}
