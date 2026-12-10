use std::collections::HashMap;

use parapper_stt_engine::SourceSessionKey;

use crate::delivery::RecognizedTextOutput;

use super::output_sink::TurnOutputSink;

/// Session-owned receiver placed before desktop/WebSocket output fan-out.
pub(super) struct TurnOutputReceiver {
    downstream: Box<dyn TurnOutputSink>,
    // Keep only identity/version metadata, never PCM or transcript text. Retain
    // confirmed entries until this session is dropped so delayed replays cannot
    // reopen a Turn after an arbitrary cache expiry.
    turns: HashMap<(SourceSessionKey, u64), AcceptedOutput>,
}

struct AcceptedOutput {
    revision: u64,
    sequence: u64,
    terminal: bool,
}

impl TurnOutputReceiver {
    pub(super) fn new(downstream: Box<dyn TurnOutputSink>) -> Self {
        Self {
            downstream,
            turns: HashMap::new(),
        }
    }
}

impl TurnOutputSink for TurnOutputReceiver {
    fn emit(&mut self, output: RecognizedTextOutput) {
        let source = &output.meta.source;
        let key = (source.source_session_key(), source.turn_id);
        if let Some(accepted) = self.turns.get(&key) {
            let rejection = if accepted.terminal {
                Some("turn already closed")
            } else if source.turn_revision < accepted.revision
                || source.output_sequence <= accepted.sequence
            {
                Some("stale or duplicate update")
            } else {
                None
            };
            if let Some(reason) = rejection {
                log::debug!(
                    "Rejecting recognition output: source={:?} turn={} revision={} sequence={} final={} reason={reason}",
                    key.0,
                    source.turn_id,
                    source.turn_revision,
                    source.output_sequence,
                    output.meta.is_final,
                );
                return;
            }
        }
        // Commit acceptance before any side effects. The receiver is owned and
        // called serially by its recognition session, before downstream fan-out.
        self.turns.insert(
            key,
            AcceptedOutput {
                revision: source.turn_revision,
                sequence: source.output_sequence,
                terminal: output.meta.is_final,
            },
        );
        self.downstream.emit(output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{AsrLanguage, AsrModel},
        delivery::{RecognitionSourceMeta, RecognizedTextMeta},
        recognition::{CompositeTurnOutputSink, RecognitionStreamEvent, WebSocketTurnOutputSink},
    };
    use std::sync::mpsc;

    fn output(sequence: u64, revision: u64, is_final: bool) -> RecognizedTextOutput {
        RecognizedTextOutput {
            phrase: vec![0.5].into(),
            text: format!("update {sequence}"),
            source_asr_model: AsrModel::NemoParakeetTdt0_6BV2Int8,
            source_asr_latency_ms: None,
            source_language: AsrLanguage::English,
            detected_language: None,
            meta: RecognizedTextMeta::replace_turn(
                "display-id".into(),
                RecognitionSourceMeta {
                    identity: parapper_stt_engine::SourceIdentitySnapshot::legacy_single_source(),
                    turn_session_id: 1,
                    turn_id: 1,
                    turn_revision: revision,
                    output_sequence: sequence,
                    segment_id: 1,
                    previous_segment_id: None,
                },
                is_final,
            ),
            elapsed_millis: 0,
        }
    }

    #[test]
    fn late_updates_and_duplicate_finals_do_not_reach_any_output_after_confirmation() {
        let (first_sender, first) = mpsc::channel();
        let (second_sender, second) = mpsc::channel();
        let mut receiver = TurnOutputReceiver::new(Box::new(CompositeTurnOutputSink::new(vec![
            Box::new(WebSocketTurnOutputSink::new(first_sender)),
            Box::new(WebSocketTurnOutputSink::new(second_sender)),
        ])));
        // Receiver boundary: simulate delayed/replayed producer messages. No ASR
        // failure or particular segmenter ordering is assumed by this contract.
        let messages = [
            (output(2, 0, false), true),
            (output(1, 0, false), false),
            (output(2, 0, false), false),
            (output(3, 1, false), true),
            (output(2, 2, false), false),
            (output(4, 0, false), false),
            (output(4, 1, true), true),
            (output(4, 1, true), false),
            (output(5, 1, false), false),
            (output(6, 2, true), false),
        ];
        let mut expected = Vec::new();
        for (message, accepted) in messages {
            receiver.emit(message.clone());
            if accepted {
                expected.push(RecognitionStreamEvent::Output(Box::new(message)));
            }
        }
        assert_eq!(first.try_iter().collect::<Vec<_>>(), expected);
        assert_eq!(second.try_iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn empty_final_is_terminal_and_cannot_remove_an_already_confirmed_turn() {
        for confirmed_first in [false, true] {
            let (sender, delivered) = mpsc::channel();
            let mut receiver =
                TurnOutputReceiver::new(Box::new(WebSocketTurnOutputSink::new(sender)));
            let first = output(1, 0, confirmed_first);
            receiver.emit(first.clone());
            let mut empty_final = output(2, 0, true);
            empty_final.text.clear();
            receiver.emit(empty_final.clone());
            receiver.emit(output(3, 1, true));
            receiver.emit(output(4, 2, false));
            let mut next = output(5, 0, true);
            next.meta.source.turn_id = 2;
            receiver.emit(next.clone());
            let mut expected = vec![RecognitionStreamEvent::Output(Box::new(first))];
            if !confirmed_first {
                expected.push(RecognitionStreamEvent::Output(Box::new(empty_final)));
            }
            expected.push(RecognitionStreamEvent::Output(Box::new(next)));
            assert_eq!(delivered.try_iter().collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn confirmed_identity_does_not_block_other_sources_sessions_or_turns_with_same_display_id() {
        let (sender, delivered) = mpsc::channel();
        let mut receiver = TurnOutputReceiver::new(Box::new(WebSocketTurnOutputSink::new(sender)));
        let mut expected = Vec::new();
        for (source_id, session, turn) in [
            ("left", 1, 1),
            ("right", 1, 1),
            ("left", 2, 1),
            ("left", 1, 2),
        ] {
            for is_final in [false, true] {
                let mut message = output(if is_final { 2 } else { 1 }, 0, is_final);
                message.meta.source.identity.source_id = source_id.into();
                message.meta.source.turn_session_id = session;
                message.meta.source.turn_id = turn;
                receiver.emit(message.clone());
                expected.push(RecognitionStreamEvent::Output(Box::new(message.clone())));
                if is_final {
                    // Changing presentation metadata must not reopen this Turn.
                    message.meta.id = "different-display-id".into();
                    message.meta.source.identity.speaker_label = "renamed".into();
                    message.meta.source.output_sequence = 3;
                    message.meta.is_final = false;
                    receiver.emit(message);
                }
            }
        }
        assert_eq!(delivered.try_iter().collect::<Vec<_>>(), expected);
    }
}
