use anyhow::{Result, ensure};
use parapper_stt_engine::{
    RecognitionSourceMeta, RecognizedTextMeta, RecognizedTurn, SourceIdentitySnapshot,
    take_next_output_sequence,
};

use super::protocol::{CaptionFrame, CaptionRecognition, ChildProfile};
#[cfg(test)]
use super::receiver::SOURCE_ID;

pub(in crate::lan_captions) struct CaptionIngress {
    session_id: u64,
    identity: SourceIdentitySnapshot,
    profile: ChildProfile,
    last: Option<(u64, u64, bool)>,
    turn_reception: Option<u64>,
    draft_clear: Option<RecognizedTurn>,
    next_output_sequence: u64,
}

impl CaptionIngress {
    #[cfg(test)]
    pub(in crate::lan_captions) fn new(session_id: u64) -> Self {
        Self::with_profile(
            session_id,
            SourceIdentitySnapshot::new(
                "child".to_owned().into(),
                "子機".to_owned(),
                SOURCE_ID.to_owned(),
                None,
            ),
            ChildProfile::default(),
        )
    }

    pub(in crate::lan_captions) fn with_profile(
        session_id: u64,
        identity: SourceIdentitySnapshot,
        profile: ChildProfile,
    ) -> Self {
        Self {
            session_id,
            identity,
            profile,
            last: None,
            turn_reception: None,
            draft_clear: None,
            next_output_sequence: 1,
        }
    }

    pub(in crate::lan_captions) fn update_profile(&mut self, profile: ChildProfile) -> Result<()> {
        profile.validate()?;
        self.profile = profile;
        Ok(())
    }

    pub(in crate::lan_captions) fn publish_frame(
        &mut self,
        frame: CaptionFrame,
        reception: Option<u64>,
        mut publish: impl FnMut(RecognizedTurn),
    ) -> Result<()> {
        self.clear_outside_reception(reception, &mut publish);
        if let Some(profile) = frame.profile {
            ensure!(
                self.last.is_none() && frame.sequence == 1,
                "Child profile must be sent on the first caption"
            );
            self.update_profile(profile)?;
        }
        let empty = frame.text.trim().is_empty();
        if empty && !frame.is_final {
            return Ok(());
        }
        let mut had_draft = false;
        if let Some((turn, seq, final_seen)) = self.last {
            if frame.turn_id < turn
                || frame.sequence <= seq
                || (frame.turn_id == turn && final_seen)
            {
                return Ok(());
            }
            had_draft = turn == frame.turn_id;
            if !had_draft && !final_seen {
                log::warn!(
                    "LAN subtitles: abandoning unfinished turn {turn} in session {} before turn {}",
                    self.session_id,
                    frame.turn_id
                );
                if let Some(clear) = self.clear_open() {
                    publish(clear);
                }
            }
        }
        if !had_draft {
            self.turn_reception = reception;
        }
        self.last = Some((frame.turn_id, frame.sequence, frame.is_final));
        if reception.is_none() || self.turn_reception != reception || (empty && !had_draft) {
            return Ok(());
        }
        let recognition = frame
            .recognition
            .unwrap_or_else(CaptionRecognition::legacy_japanese);
        self.draft_clear = (!frame.is_final).then(|| {
            self.output(
                frame.turn_id,
                frame.sequence.saturating_add(1),
                true,
                String::new(),
                &recognition,
            )
        });
        let output = self.output(
            frame.turn_id,
            frame.sequence,
            frame.is_final,
            if empty { String::new() } else { frame.text },
            &recognition,
        );
        publish(self.stamp_output_sequence(output));
        Ok(())
    }

    pub(in crate::lan_captions) fn clear_outside_reception(
        &mut self,
        reception: Option<u64>,
        mut publish: impl FnMut(RecognizedTurn),
    ) {
        if self.turn_reception != reception
            && let Some(clear) = self.clear_open()
        {
            publish(clear);
        }
    }

    pub(in crate::lan_captions) fn clear_open(&mut self) -> Option<RecognizedTurn> {
        let clear = self.draft_clear.take()?;
        Some(self.stamp_output_sequence(clear))
    }

    fn stamp_output_sequence(&mut self, mut output: RecognizedTurn) -> RecognizedTurn {
        output.meta.source.output_sequence =
            take_next_output_sequence(&mut self.next_output_sequence);
        output
    }

    pub(in crate::lan_captions) fn output(
        &self,
        turn_id: u64,
        sequence: u64,
        is_final: bool,
        text: String,
        recognition: &CaptionRecognition,
    ) -> RecognizedTurn {
        let mut identity = self.identity.clone();
        let child_name = self.profile.name.trim();
        if !child_name.is_empty() {
            child_name.clone_into(&mut identity.speaker_label);
        }
        identity.display_color = self.profile.color.or(identity.display_color);
        RecognizedTurn::new(
            Vec::new(),
            text,
            recognition.model_config,
            recognition.source_language,
            recognition.detected_language.clone(),
            RecognizedTextMeta::replace_turn(
                format!("lan-{}-{turn_id}", self.session_id),
                RecognitionSourceMeta {
                    identity,
                    turn_session_id: self.session_id,
                    turn_id,
                    turn_revision: sequence,
                    output_sequence: sequence,
                    // The remote browser publishes turns without desktop audio segments.
                    segment_id: 0,
                    previous_segment_id: None,
                },
                is_final,
            ),
            0,
        )
    }
}
