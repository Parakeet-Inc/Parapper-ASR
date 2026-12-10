use std::{
    collections::{HashMap, HashSet},
    sync::{Mutex, OnceLock, mpsc},
    thread::{self, JoinHandle},
};

use parapper_stt_engine::SourceSessionKey;
use tauri::AppHandle;
use uuid::Uuid;

use super::vrchat_mute::is_vrchat_muted_before_send;
use crate::{
    config::ParapperConfig,
    connect::{TextInputPayload, TextTransport, YncTextInputTransport},
    delivery::{RecognizedTextOutput, sinks::ui_event::emit_connection_state},
    recognition::events::ConnectionTarget,
};

use super::{DispatchContext, RecognizedTextSink};

static TEXT_DELIVERY_QUEUE: OnceLock<mpsc::Sender<TextDeliveryRequest>> = OnceLock::new();
static TEXT_ID_SESSION_CACHE: OnceLock<Mutex<HashMap<SourceSessionKey, String>>> = OnceLock::new();

pub(crate) static SINK: YncTextSink = YncTextSink;

pub(crate) struct YncTextSink;

impl RecognizedTextSink for YncTextSink {
    fn name(&self) -> &'static str {
        "ync_text"
    }

    fn deliver(&self, ctx: &DispatchContext<'_>, output: &RecognizedTextOutput) {
        if !ctx.route.neo_text_enabled
            || !ctx
                .config
                .neo_http_enabled_for_source(output.meta.source().identity.source_id.as_str())
        {
            return;
        }
        if let Some(request) = text_delivery_request(ctx, output)
            && let Err(err) = text_delivery_queue().send(request)
        {
            log::warn!("Failed to queue YNC text input request: {err}");
        }
    }
}

struct TextDeliveryRequest {
    handle: AppHandle,
    config: ParapperConfig,
    mute_check: Option<JoinHandle<bool>>,
    text: String,
    text_id: String,
    is_final: bool,
    source_session: SourceSessionKey,
}

fn text_delivery_request(
    ctx: &DispatchContext<'_>,
    output: &RecognizedTextOutput,
) -> Option<TextDeliveryRequest> {
    if !should_send_to_neo(ctx.config, ctx.is_final_for_ync_delivery) {
        return None;
    }
    let source = output.meta.source();
    let source_session = source.source_session_key();
    let text_id = {
        let mut cache = TEXT_ID_SESSION_CACHE
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("YNC text id cache lock poisoned");
        text_id_for_turn(&mut cache, source_session.clone(), source.turn_id)
    };
    Some(TextDeliveryRequest {
        handle: ctx.handle.clone(),
        config: ctx.config.clone(),
        mute_check: ctx.take_vrchat_mute_check(),
        text: output.text.clone(),
        text_id,
        is_final: ctx.is_final_for_ync_delivery,
        source_session,
    })
}

fn text_id_for_turn(
    cache: &mut HashMap<SourceSessionKey, String>,
    session: SourceSessionKey,
    turn_id: u64,
) -> String {
    // Retain a UUID per structured source/session identity for
    // the process lifetime so interleaved or delayed updates keep their identity.
    let session_uuid = cache
        .entry(session)
        .or_insert_with(|| Uuid::new_v4().to_string());
    format!("{session_uuid}-{turn_id}")
}

fn text_delivery_queue() -> &'static mpsc::Sender<TextDeliveryRequest> {
    TEXT_DELIVERY_QUEUE.get_or_init(|| {
        let (sender, receiver) = mpsc::channel();
        thread::Builder::new()
            .name("parapper-ync-text-delivery".to_string())
            .spawn(move || run_text_delivery_queue(&receiver))
            .expect("failed to spawn YNC text delivery worker");
        sender
    })
}

fn run_text_delivery_queue(receiver: &mpsc::Receiver<TextDeliveryRequest>) {
    let mut text_transport = None;
    let mut last_sent_text_id: Option<String> = None;
    while let Ok(request) = receiver.recv() {
        let requests = drain_text_delivery_requests(request, receiver);
        let selected: HashSet<usize> = {
            let items = requests
                .iter()
                .map(|request| {
                    (
                        &request.source_session,
                        request.text_id.as_str(),
                        request.is_final,
                    )
                })
                .collect::<Vec<_>>();
            select_indices_to_send(&items).into_iter().collect()
        };
        for (index, request) in requests.into_iter().enumerate() {
            if !selected.contains(&index) {
                continue;
            }
            let transport =
                text_transport_for_port(&mut text_transport, request.config.neo.http_port);
            send_text_to_neo_if_needed(request, transport, &mut last_sent_text_id);
        }
    }
}

fn drain_text_delivery_requests(
    first: TextDeliveryRequest,
    receiver: &mpsc::Receiver<TextDeliveryRequest>,
) -> Vec<TextDeliveryRequest> {
    let mut requests = vec![first];
    while let Ok(next) = receiver.try_recv() {
        requests.push(next);
    }
    requests
}

/// Keep the newest eligible update per input session and the last final per
/// text ID, in arrival order. Within the batch a final supersedes all interims
/// for its ID, including any delayed interim that arrived after it.
fn select_indices_to_send<S: std::hash::Hash + Eq>(items: &[(S, &str, bool)]) -> Vec<usize> {
    let last_final_for_id: HashMap<_, _> = items
        .iter()
        .enumerate()
        .filter_map(|(index, (_, id, is_final))| is_final.then_some((*id, index)))
        .collect();
    let mut seen_sources = HashSet::new();
    let mut selected = Vec::new();
    for (index, (source, id, _)) in items.iter().enumerate().rev() {
        if let Some(&final_index) = last_final_for_id.get(id) {
            if index == final_index {
                seen_sources.insert(source);
                selected.push(index);
            }
        } else if seen_sources.insert(source) {
            selected.push(index);
        }
    }
    selected.reverse();
    selected
}

fn text_transport_for_port(
    text_transport: &mut Option<(u16, YncTextInputTransport)>,
    port: u16,
) -> &mut YncTextInputTransport {
    if text_transport
        .as_ref()
        .is_none_or(|(current_port, _)| *current_port != port)
    {
        *text_transport = Some((port, YncTextInputTransport::localhost(port)));
    }
    &mut text_transport.as_mut().expect("transport should exist").1
}

fn send_text_to_neo_if_needed(
    request: TextDeliveryRequest,
    text_transport: &mut dyn TextTransport,
    last_sent_text_id: &mut Option<String>,
) {
    let TextDeliveryRequest {
        handle,
        config,
        mute_check,
        text,
        text_id,
        is_final,
        ..
    } = request;
    let vrchat_muted = config.vrc.osc_micmute
        && ParapperConfig::vrc_osc_supported()
        && is_vrchat_muted_before_send(&handle, mute_check);
    if vrchat_muted {
        let clear_text_id = last_sent_text_id.clone().unwrap_or(text_id);
        let started_at = std::time::Instant::now();
        let payload = TextInputPayload {
            text: "",
            is_final: true,
            text_id: &clear_text_id,
        };
        if let Err(err) = text_transport.send_text(payload) {
            log::warn!("Failed to clear NEO text while VRChat is muted: {err}");
            emit_connection_state(&handle, ConnectionTarget::Neo, false, Some(err.to_string()));
        } else {
            log::info!(
                "NEO text clear sent text_id={clear_text_id} final=true elapsed_ms={}",
                started_at.elapsed().as_millis()
            );
            emit_connection_state(&handle, ConnectionTarget::Neo, true, None);
            *last_sent_text_id = None;
        }
    } else {
        let started_at = std::time::Instant::now();
        log::info!(
            "NEO text send start text_chars={} text_id={text_id} final={is_final}",
            text.chars().count()
        );
        let payload = TextInputPayload {
            text: &text,
            is_final,
            text_id: &text_id,
        };
        if let Err(err) = text_transport.send_text(payload) {
            log::warn!("Failed to send text to NEO API: {err}");
            emit_connection_state(&handle, ConnectionTarget::Neo, false, Some(err.to_string()));
        } else {
            log::info!(
                "NEO text send success text_id={text_id} final={is_final} elapsed_ms={}",
                started_at.elapsed().as_millis()
            );
            emit_connection_state(&handle, ConnectionTarget::Neo, true, None);
            *last_sent_text_id = Some(text_id);
        }
    }
}

pub(crate) fn should_send_to_neo(config: &ParapperConfig, _is_final: bool) -> bool {
    config.neo.http_enabled && ParapperConfig::neo_http_supported()
}

#[cfg(test)]
mod tests {
    use super::{select_indices_to_send, text_id_for_turn};
    use parapper_stt_engine::SourceSessionKey;
    use std::collections::HashMap;

    fn source_session(id: u64) -> SourceSessionKey {
        SourceSessionKey::new(id, "source".into())
    }

    #[test]
    fn text_id_is_stable_when_other_sources_interleave_before_final() {
        let mut cache = HashMap::new();
        let interim = text_id_for_turn(&mut cache, source_session(7), 3);
        let other_source = text_id_for_turn(&mut cache, source_session(8), 3);
        let same_session_other_source =
            text_id_for_turn(&mut cache, SourceSessionKey::new(7, "other".into()), 3);
        assert_ne!(interim, same_session_other_source);
        let final_id = text_id_for_turn(&mut cache, source_session(7), 3);
        assert_ne!(interim, other_source);

        assert_eq!(interim, final_id);
        assert!(interim.ends_with("-3"));
    }

    #[test]
    fn text_id_shares_session_uuid_across_turns_but_differs_by_turn_id() {
        let mut cache = HashMap::new();
        let turn_one = text_id_for_turn(&mut cache, source_session(7), 1);
        let turn_two = text_id_for_turn(&mut cache, source_session(7), 2);

        let prefix_one = turn_one
            .rsplit_once('-')
            .expect("text id has a turn suffix")
            .0;
        let prefix_two = turn_two
            .rsplit_once('-')
            .expect("text id has a turn suffix")
            .0;

        assert_eq!(prefix_one, prefix_two);
        assert_ne!(turn_one, turn_two);
        assert!(turn_one.ends_with("-1"));
        assert!(turn_two.ends_with("-2"));
    }

    #[test]
    fn new_session_generates_a_different_uuid_prefix() {
        let mut cache = HashMap::new();
        let first_session = text_id_for_turn(&mut cache, source_session(7), 1);
        let second_session = text_id_for_turn(&mut cache, source_session(8), 1);

        let prefix_one = first_session
            .rsplit_once('-')
            .expect("text id has a turn suffix")
            .0;
        let prefix_two = second_session
            .rsplit_once('-')
            .expect("text id has a turn suffix")
            .0;

        assert_ne!(prefix_one, prefix_two);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn batched_neo_posts_keep_each_inputs_latest_interim_and_close_earlier_turns() {
        use super::{DispatchContext, run_text_delivery_queue, text_delivery_request};
        use crate::{
            config::{AsrLanguage, AsrModel, ParapperConfig},
            connect::test_support::{MockHttpServer, json_response},
            delivery::{RecognitionSourceMeta, RecognizedTextMeta, RecognizedTextOutput},
        };
        use parapper_stt_engine::SourceIdentitySnapshot;
        use serde_json::{Value, json};
        use std::{sync::mpsc, time::Duration};

        let server =
            MockHttpServer::start_until_idle(Duration::from_secs(1), |_, _| json_response("{}"));
        let builder = tauri::Builder::default();
        #[cfg(any(windows, target_os = "linux"))]
        let builder = builder.any_thread();
        let app = builder
            .build(tauri::test::mock_context(tauri::test::noop_assets()))
            .expect("test app should build");
        let mut config = ParapperConfig::default();
        config.neo.http_enabled = true;
        config.neo.http_port = server.port();
        let route = config.legacy_delivery_route();
        let (tx, rx) = mpsc::channel();
        let mut ids = HashMap::new();
        // Simulate pending recognized outputs at the delivery boundary. Queue
        // before starting the production worker so the first drain sees all of them.
        for (index, (input, turn, text, is_final)) in [
            ("a", 1, "A draft", false),
            ("b", 1, "B draft", false),
            ("a", 1, "", true),
            ("b", 1, "B final", true),
            ("b", 2, "B next draft", false),
            ("a", 2, "A next draft", false),
            ("b", 2, "B next latest", false),
            ("a", 2, "A next latest", false),
        ]
        .into_iter()
        .enumerate()
        {
            let mut identity = SourceIdentitySnapshot::legacy_single_source();
            identity.source_id = format!("neo-batched-{input}").into();
            let output = RecognizedTextOutput::new(
                Vec::new(),
                text.into(),
                parapper_stt_engine::AsrModelConfig::with_default_params(
                    AsrModel::ReazonSpeechK2V2,
                ),
                AsrLanguage::Japanese,
                None,
                RecognizedTextMeta::replace_turn(
                    "display-id".into(),
                    RecognitionSourceMeta {
                        identity,
                        turn_session_id: 506,
                        turn_id: turn,
                        turn_revision: 0,
                        output_sequence: u64::try_from(index).unwrap() + 1,
                        segment_id: turn,
                        previous_segment_id: None,
                    },
                    is_final,
                ),
                0,
            );
            let metadata = super::super::DispatchMetadata {
                recognized_text_id: &output.meta.id,
                recognized_at_millis: 0,
                audio_seconds: 0.,
                elapsed_millis: 0,
                is_final_for_ync_delivery: is_final,
            };
            let ctx =
                DispatchContext::from_metadata(app.handle(), &config, &route, &metadata, None);
            let request = text_delivery_request(&ctx, &output).unwrap();
            let id = ids
                .entry((input, turn))
                .or_insert_with(|| request.text_id.clone());
            assert_eq!(&request.text_id, id);
            tx.send(request).unwrap();
        }
        drop(tx);
        run_text_delivery_queue(&rx);

        let parse = |raw: String| {
            assert!(raw.starts_with("POST /api/input HTTP/1.1\r\n"));
            let (_, body) = raw.split_once("\r\n\r\n").unwrap();
            serde_json::from_str::<Value>(body).unwrap()
        };
        let mut received = vec![parse(server.recv_request())];
        while let Some(raw) = server.try_recv_request(Duration::from_secs(2)) {
            received.push(parse(raw));
        }
        server.join();
        assert_ne!(ids[&("a", 2)], ids[&("b", 2)]);
        assert_eq!(
            received,
            vec![
                json!({"Text": "", "fixedText": true, "textID": ids[&("a", 1)]}),
                json!({"Text": "B final", "fixedText": true, "textID": ids[&("b", 1)]}),
                json!({"Text": "B next latest", "fixedText": false, "textID": ids[&("b", 2)]}),
                json!({"Text": "A next latest", "fixedText": false, "textID": ids[&("a", 2)]}),
            ]
        );
    }

    #[test]
    fn selection_keeps_previous_turn_final_then_newest_interim() {
        let items = [(1, "A", false), (1, "A", true), (1, "B", false)];

        assert_eq!(select_indices_to_send(&items), vec![1, 2]);
    }

    #[test]
    fn selection_drops_superseded_requests_sharing_the_newest_text_id() {
        let items = [(1, "A", false), (1, "B", false), (1, "B", true)];

        assert_eq!(select_indices_to_send(&items), vec![2]);
    }

    #[test]
    fn selection_keeps_last_final_per_other_id_and_newest_last() {
        let items = [
            (1, "A", true),
            (1, "A", false),
            (1, "B", true),
            (1, "C", false),
        ];

        assert_eq!(select_indices_to_send(&items), vec![0, 2, 3]);
    }

    #[test]
    fn selection_of_single_request_keeps_it() {
        let items = [(1, "A", false)];

        assert_eq!(select_indices_to_send(&items), vec![0]);
    }

    #[test]
    fn selection_of_empty_batch_is_empty() {
        assert!(select_indices_to_send::<u8>(&[]).is_empty());
    }

    #[test]
    fn delayed_interim_cannot_replace_the_last_final_in_a_batch() {
        let items = [
            (1, "A", true),
            (1, "A", true),
            (2, "B", false),
            (1, "A", false),
        ];

        assert_eq!(select_indices_to_send(&items), vec![1, 2]);
    }
}
