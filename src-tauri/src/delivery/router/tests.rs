#[cfg(test)]
static HTTP_PROFILE_WORKER_TEST_LOCK: Mutex<()> = Mutex::new(());

use super::http_worker::{LiveHttpProfileWorkerGuard, fail_http_profile_thread_spawn_after};
use std::{
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

use serde_json::{Value, json};

use super::{DeliveryRouteFailure, TextArtifact, TextEvent, TextEventDeliveryRouter};
use crate::{
    config::{
        AsrLanguage, DeliveryRouteSnapshot, HttpArtifactKind, HttpDeliveryProfileConfig,
        HttpPayloadFormat, NeoSendTiming,
    },
    connect::test_support::{MockHttpServer, json_response},
    recognition::events::{RecognitionSourceMeta, RecognizedTextUpdateMode},
};

fn worker_test_guard() -> std::sync::MutexGuard<'static, ()> {
    HTTP_PROFILE_WORKER_TEST_LOCK
        .lock()
        .expect("HTTP profile worker test lock poisoned")
}

#[test]
fn empty_final_survives_full_queue_preserves_other_turns_and_blocks_late_replay() {
    let _test_guard = worker_test_guard();
    // Receiver boundary: a draft is already being sent when recognition finalizes it with empty text.
    for other_turns in [true, false] {
        let (release, waiting) = mpsc::channel();
        let waiting = Mutex::new(waiting);
        let server = MockHttpServer::start_until_idle(Duration::from_secs(2), move |raw, index| {
            assert!(raw.starts_with("POST /events HTTP/1.1\r\n"));
            if index == 0 || (other_turns && (index == 1 || index == 4)) {
                waiting
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .unwrap();
            }
            json_response("{}")
        });
        let router = TextEventDeliveryRouter::new(3);
        let mut profile = http_profile("cancel", server.port());
        profile.send_timing = NeoSendTiming::Interim;
        let mut draft = recognition_event("source-a", 1, "draft", vec![profile.clone()]);
        if let TextArtifact::Recognition { is_final, .. } = &mut draft.artifact {
            *is_final = false;
        }
        assert_eq!(router.try_enqueue(&draft), vec![]);
        let first = parse_http_json(&server.recv_request());
        for sequence in [2, 3] {
            let mut queued = draft.clone();
            queued.source.output_sequence = sequence;
            if other_turns {
                queued.source.turn_id = sequence;
            }
            assert_eq!(router.try_enqueue(&queued), vec![]);
        }
        let mut cancel = draft.clone();
        cancel.source.output_sequence = 4;
        if let TextArtifact::Recognition { is_final, text, .. } = &mut cancel.artifact {
            *is_final = true;
            text.clear();
        }
        assert_eq!(router.try_enqueue(&cancel), vec![]);
        assert_eq!(router.try_enqueue(&draft), vec![]);
        assert_eq!(router.try_enqueue(&cancel), vec![]);
        let next = recognition_event("source-a", 5, "next", vec![profile.clone()]);
        if other_turns {
            assert_eq!(
                router.try_enqueue(&next),
                vec![DeliveryRouteFailure::QueueFull {
                    profile_id: profile.id.clone(),
                    source: next.source_session_key(),
                }]
            );
        } else {
            assert_eq!(router.try_enqueue(&next), vec![]);
        }
        release.send(()).unwrap();
        let mut received = vec![first];
        if other_turns {
            router.wait_for_profile_completed(&profile, 1);
            assert_eq!(router.try_enqueue(&next), vec![]);
            release.send(()).unwrap();
            router.wait_for_profile_completed(&profile, 4);
            // Cancellation completion must leave the later text reservation intact.
            for sequence in [6, 7] {
                assert_eq!(
                    router.try_enqueue(&recognition_event(
                        "source-a",
                        sequence,
                        "later",
                        vec![profile.clone()],
                    )),
                    vec![]
                );
            }
            let overflow = recognition_event("source-a", 8, "overflow", vec![profile.clone()]);
            assert_eq!(
                router.try_enqueue(&overflow),
                vec![DeliveryRouteFailure::QueueFull {
                    profile_id: profile.id.clone(),
                    source: overflow.source_session_key(),
                }]
            );
            release.send(()).unwrap();
        }
        while let Some(raw) = server.try_recv_request(Duration::from_secs(3)) {
            received.push(parse_http_json(&raw));
        }
        assert_eq!(received, expected_empty_final_draft_flow(other_turns));
        server.join();
    }
}

fn expected_empty_final_draft_flow(other_turns: bool) -> Vec<Value> {
    let mut expected_draft = expected_recognition_payload("source-a", 1, "draft");
    expected_draft["artifact"]["is_final"] = json!(false);
    let mut expected_cancel = expected_draft.clone();
    expected_cancel["turn"]["output_sequence"] = json!(4);
    expected_cancel["artifact"]["text"] = json!("");
    expected_cancel["artifact"]["is_final"] = json!(true);
    let mut expected = vec![expected_draft.clone()];
    if other_turns {
        for sequence in [2, 3] {
            let mut queued = expected_draft.clone();
            queued["turn"]["output_sequence"] = json!(sequence);
            queued["turn"]["turn_id"] = json!(sequence);
            expected.push(queued);
        }
    }
    expected.push(expected_cancel);
    expected.push(expected_recognition_payload("source-a", 5, "next"));
    if other_turns {
        expected.extend(
            [6, 7].map(|sequence| expected_recognition_payload("source-a", sequence, "later")),
        );
    }
    expected
}

#[test]
fn http_profile_preserves_source_fifo_and_ready_source_round_robin_without_extra_requests() {
    let _test_guard = worker_test_guard();
    let (release_a, a_released) = mpsc::channel();
    let a_released = Arc::new(Mutex::new(a_released));
    let (release_b, b_released) = mpsc::channel();
    let b_released = Arc::new(Mutex::new(b_released));
    let server = MockHttpServer::start(4, move |_request, index| {
        if index == 0 {
            a_released.lock().unwrap().recv().unwrap();
        } else if index == 1 {
            b_released.lock().unwrap().recv().unwrap();
        }
        json_response("{}")
    });
    let router = TextEventDeliveryRouter::new(8);
    let profile = http_profile("events", server.port());

    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-a",
                1,
                "A1",
                vec![profile.clone()],
            ))
            .is_empty()
    );
    router.wait_for_profile_in_flight(&profile, &source_session("source-a"));
    let first = parse_http_json(&server.recv_request());
    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-a",
                2,
                "A2",
                vec![profile.clone()],
            ))
            .is_empty()
    );
    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-b",
                1,
                "B1",
                vec![profile.clone()],
            ))
            .is_empty()
    );
    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-b",
                2,
                "B2",
                vec![profile.clone()],
            ))
            .is_empty()
    );
    let second = parse_http_json(&server.recv_request());
    assert_eq!(second["artifact"]["text"], "B1");
    release_a.send(()).unwrap();
    let third = parse_http_json(&server.recv_request());
    assert_eq!(third["artifact"]["text"], "A2");
    release_b.send(()).unwrap();
    let fourth = parse_http_json(&server.recv_request());
    let received = vec![first, second, third, fourth];
    router.wait_for_profile_completed(&profile, 4);
    server.join();

    assert_eq!(
        received
            .iter()
            .map(|body| body["artifact"]["text"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["A1", "B1", "A2", "B2"]
    );
    assert_eq!(
        received,
        vec![
            expected_recognition_payload("source-a", 1, "A1"),
            expected_recognition_payload("source-b", 1, "B1"),
            expected_recognition_payload("source-a", 2, "A2"),
            expected_recognition_payload("source-b", 2, "B2"),
        ]
    );
    assert_eq!(router.metrics("events").unwrap().sent, 4);
}

#[test]
fn same_profile_id_with_a_new_url_keeps_each_source_snapshot_on_its_original_endpoint() {
    let _test_guard = worker_test_guard();
    let old = MockHttpServer::start(1, |_request, _| json_response("{}"));
    let new = MockHttpServer::start(1, |_request, _| json_response("{}"));
    let router = TextEventDeliveryRouter::new(4);
    let old_profile = http_profile("reused-id", old.port());
    let new_profile = http_profile("reused-id", new.port());

    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-old",
                1,
                "old",
                vec![old_profile.clone()]
            ))
            .is_empty()
    );
    router.wait_for_profile_completed(&old_profile, 1);
    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-new",
                1,
                "new",
                vec![new_profile.clone()]
            ))
            .is_empty()
    );
    router.wait_for_profile_completed(&new_profile, 1);

    assert_eq!(
        parse_http_json(&old.recv_request())["artifact"]["text"],
        "old"
    );
    assert_eq!(
        parse_http_json(&new.recv_request())["artifact"]["text"],
        "new"
    );
    old.join();
    new.join();
}

#[test]
fn full_http_profile_queue_returns_structured_failure_without_fallback_or_extra_request() {
    let _test_guard = worker_test_guard();
    let (release_first, first_released) = mpsc::channel();
    let first_released = Arc::new(Mutex::new(first_released));
    let server = MockHttpServer::start(1, move |_request, _| {
        first_released.lock().unwrap().recv().unwrap();
        json_response("{}")
    });
    let router = TextEventDeliveryRouter::new(1);
    let profile = http_profile("bounded", server.port());

    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-a",
                1,
                "A1",
                vec![profile.clone()]
            ))
            .is_empty()
    );
    router.wait_for_profile_in_flight(&profile, &source_session("source-a"));
    let _first = server.recv_request();
    assert_eq!(
        router.try_enqueue(&recognition_event(
            "source-b",
            1,
            "B1",
            vec![profile.clone()],
        )),
        vec![DeliveryRouteFailure::QueueFull {
            profile_id: "bounded".to_owned(),
            source: parapper_stt_engine::SourceSessionKey::new(7, "source-b".into()),
        }]
    );
    release_first.send(()).unwrap();
    router.wait_for_profile_completed(&profile, 1);
    server.join();
    assert_eq!(router.metrics("bounded").unwrap().queue_full, 1);
    assert_eq!(router.metrics("bounded").unwrap().sent, 1);
}

#[test]
fn worker_spawn_failure_is_a_structured_ingress_failure_without_fallback() {
    let _test_guard = worker_test_guard();
    let live_before = LiveHttpProfileWorkerGuard::count();
    let router = TextEventDeliveryRouter::new(1);
    fail_http_profile_thread_spawn_after(0);
    let failures = router.try_enqueue(&recognition_event(
        "source-a",
        1,
        "A1",
        vec![http_profile("unavailable", 1)],
    ));

    assert_eq!(
        failures,
        vec![DeliveryRouteFailure::WorkerUnavailable {
            profile_id: "unavailable".to_owned(),
            message: "spawning HTTP profile worker: injected HTTP profile worker spawn failure"
                .to_owned(),
        }]
    );
    assert_eq!(LiveHttpProfileWorkerGuard::count(), live_before);
}

#[test]
fn second_worker_spawn_failure_leaves_no_live_worker() {
    let _test_guard = worker_test_guard();
    let live_before = LiveHttpProfileWorkerGuard::count();
    let router = TextEventDeliveryRouter::new(1);
    fail_http_profile_thread_spawn_after(1);

    let failures = router.try_enqueue(&recognition_event(
        "source-a",
        1,
        "A1",
        vec![http_profile("second-spawn-failure", 1)],
    ));
    assert!(matches!(
        failures.as_slice(),
        [DeliveryRouteFailure::WorkerUnavailable { profile_id, .. }]
            if profile_id == "second-spawn-failure"
    ));
    assert_eq!(LiveHttpProfileWorkerGuard::count(), live_before);
}

#[test]
fn dropping_router_stops_and_joins_its_profile_workers() {
    let _test_guard = worker_test_guard();
    let live_before = LiveHttpProfileWorkerGuard::count();
    let profile = http_profile("drop", 1);
    let router = TextEventDeliveryRouter::new(1);
    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-a",
                1,
                "A1",
                vec![profile.clone()],
            ))
            .is_empty()
    );
    router.wait_for_profile_in_flight(&profile, &source_session("source-a"));
    router.wait_for_profile_workers(&profile, 2);
    assert_eq!(LiveHttpProfileWorkerGuard::count(), live_before + 2);
    drop(router);
    assert_eq!(LiveHttpProfileWorkerGuard::count(), live_before);
}

#[test]
fn slow_or_failing_http_profile_does_not_block_another_profile() {
    let _test_guard = worker_test_guard();
    let (release_slow, slow_released) = mpsc::channel();
    let slow_released = Arc::new(Mutex::new(slow_released));
    let slow = MockHttpServer::start(1, move |_request, _| {
        slow_released.lock().unwrap().recv().unwrap();
        json_response("{}")
    });
    let failing = MockHttpServer::start(1, |_request, _| {
        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            .to_owned()
    });
    let fast = MockHttpServer::start(1, |_request, _| json_response("{}"));
    let router = TextEventDeliveryRouter::new(4);
    let slow_profile = http_profile("slow", slow.port());
    let failing_profile = http_profile("failing", failing.port());
    let fast_profile = http_profile("fast", fast.port());
    let profiles = vec![
        slow_profile.clone(),
        failing_profile.clone(),
        fast_profile.clone(),
    ];

    assert!(
        router
            .try_enqueue(&recognition_event("source-a", 1, "A1", profiles))
            .is_empty()
    );
    router.wait_for_profile_in_flight(&slow_profile, &source_session("source-a"));
    let _slow = slow.recv_request();
    router.wait_for_profile_completed(&fast_profile, 1);
    router.wait_for_profile_completed(&failing_profile, 1);
    let fast_request = fast.recv_request();
    let failed_request = failing.recv_request();
    assert_eq!(parse_http_json(&fast_request)["artifact"]["text"], "A1");
    assert_eq!(parse_http_json(&failed_request)["artifact"]["text"], "A1");
    release_slow.send(()).unwrap();
    router.wait_for_profile_completed(&slow_profile, 1);
    slow.join();
    failing.join();
    fast.join();
    assert_eq!(router.metrics("fast").unwrap().sent, 1);
    assert_eq!(router.metrics("failing").unwrap().failed, 1);
}

#[test]
fn slow_source_a_does_not_block_source_b_in_the_same_http_profile() {
    let _test_guard = worker_test_guard();
    let (release_a, a_released) = mpsc::channel();
    let a_released = Arc::new(Mutex::new(a_released));
    let server = MockHttpServer::start(2, move |_request, index| {
        if index == 0 {
            a_released.lock().unwrap().recv().unwrap();
        }
        json_response("{}")
    });
    let router = TextEventDeliveryRouter::new(4);
    let profile = http_profile("shared", server.port());

    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-a",
                1,
                "A1",
                vec![profile.clone()]
            ))
            .is_empty()
    );
    router.wait_for_profile_in_flight(&profile, &source_session("source-a"));
    let first = parse_http_json(&server.recv_request());
    assert_eq!(first["artifact"]["text"], "A1");
    assert!(
        router
            .try_enqueue(&recognition_event(
                "source-b",
                1,
                "B1",
                vec![profile.clone()],
            ))
            .is_empty()
    );
    router.wait_for_profile_in_flight(&profile, &source_session("source-b"));
    let second = parse_http_json(&server.recv_request());
    assert_eq!(second["artifact"]["text"], "B1");
    release_a.send(()).unwrap();
    router.wait_for_profile_completed(&profile, 2);
    server.join();
}

fn recognition_event(
    source_id: &str,
    output_sequence: u64,
    text: &str,
    profiles: Vec<HttpDeliveryProfileConfig>,
) -> TextEvent {
    TextEvent {
        source: RecognitionSourceMeta {
            identity: parapper_stt_engine::SourceIdentitySnapshot::new(
                source_id.into(),
                format!("Speaker {source_id}"),
                "capture-1".to_owned(),
                Some(1),
            ),
            turn_session_id: 7,
            turn_id: output_sequence,
            turn_revision: 3,
            output_sequence,
            segment_id: output_sequence + 10,
            previous_segment_id: output_sequence.checked_sub(1).map(|id| id + 10),
        },
        source_asr_model_id: "reazonspeech_k2_v2".to_owned(),
        source_language: AsrLanguage::Japanese,
        route: DeliveryRouteSnapshot {
            profile_id: "profile-a".to_owned(),
            gui_enabled: false,
            translation_mapping_ids: Vec::new(),
            speech_mapping_ids: Vec::new(),
            http_profiles: profiles,
            neo_text_enabled: false,
        },
        artifact: TextArtifact::Recognition {
            id: format!("event-{source_id}-{output_sequence}"),
            text: text.to_owned(),
            detected_language: Some("ja".to_owned()),
            is_final: true,
            update_mode: RecognizedTextUpdateMode::Replace,
            elapsed_millis: 42,
        },
    }
}

fn http_profile(id: &str, port: u16) -> HttpDeliveryProfileConfig {
    HttpDeliveryProfileConfig {
        id: id.to_owned(),
        url: format!("http://127.0.0.1:{port}/events"),
        payload_format: HttpPayloadFormat::TextEventV1,
        artifact_kinds: vec![HttpArtifactKind::Recognition],
        send_timing: NeoSendTiming::Final,
    }
}

fn source_session(source_id: &str) -> parapper_stt_engine::SourceSessionKey {
    parapper_stt_engine::SourceSessionKey::new(7, source_id.into())
}

fn parse_http_json(raw: &str) -> Value {
    let body = raw.split("\r\n\r\n").nth(1).expect("HTTP body");
    serde_json::from_str(body).expect("text_event_v1 JSON body")
}

fn expected_recognition_payload(source_id: &str, output_sequence: u64, text: &str) -> Value {
    json!({
        "version": "text_event_v1",
        "delivery_profile_id": "profile-a",
        "source": {
            "source_id": source_id,
            "speaker_label": format!("Speaker {source_id}"),
            "capture_endpoint_id": "capture-1",
            "channel_index": 1,
        },
        "turn": {
            "turn_session_id": 7,
            "turn_id": output_sequence,
            "revision": 3,
            "output_sequence": output_sequence,
            "segment_id": output_sequence + 10,
            "previous_segment_id": output_sequence.checked_sub(1).map(|id| id + 10),
            "source_asr_model": "reazonspeech_k2_v2",
            "source_language": "japanese",
        },
        "artifact": {
            "id": format!("event-{source_id}-{output_sequence}"),
            "kind": "recognition",
            "text": text,
            "target_language": null,
            "detected_language": "ja",
            "is_final": true,
            "update_mode": "replace",
            "elapsed_millis": 42,
            "source_recognition_id": null,
        }
    })
}
