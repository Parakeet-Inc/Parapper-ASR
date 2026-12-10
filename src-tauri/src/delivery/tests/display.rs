use super::fixtures::*;

#[test]
fn turn_display_text_decision_table() {
    enum TextCase<'a> {
        JoinJapanese {
            segments: &'a [&'a str],
            expected: &'a str,
        },
        Continuing {
            input: &'a str,
            expected: &'a str,
        },
        FinalizeJapanese {
            input: &'a str,
            expected: &'a str,
        },
    }

    let cases = [
        (
            "Japanese turn segments preserve sentence punctuation across ASR segment boundaries",
            TextCase::JoinJapanese {
                segments: &["今日は。", "いい天気です"],
                expected: "今日は。いい天気です",
            },
        ),
        (
            "continuing text adds the display continuation marker",
            TextCase::Continuing {
                input: "今日は",
                expected: "今日は...",
            },
        ),
        (
            "continuing text does not duplicate an existing marker",
            TextCase::Continuing {
                input: "今日は...",
                expected: "今日は...",
            },
        ),
        (
            "Japanese final text adds sentence end punctuation",
            TextCase::FinalizeJapanese {
                input: "今日はいい天気です",
                expected: "今日はいい天気です。",
            },
        ),
        (
            "Japanese final text replaces the continuation marker",
            TextCase::FinalizeJapanese {
                input: "今日はいい天気です...",
                expected: "今日はいい天気です。",
            },
        ),
    ];

    for (name, case) in cases {
        let actual = match case {
            TextCase::JoinJapanese { segments, .. } => join_turn_segments(
                &segments
                    .iter()
                    .map(|segment| (*segment).to_string())
                    .collect::<Vec<_>>(),
                AsrLanguage::Japanese,
            ),
            TextCase::Continuing { input, .. } => continuing_turn_text(input),
            TextCase::FinalizeJapanese { input, .. } => {
                finalize_turn_text(input, AsrLanguage::Japanese)
            }
        };
        let expected = match case {
            TextCase::JoinJapanese { expected, .. }
            | TextCase::Continuing { expected, .. }
            | TextCase::FinalizeJapanese { expected, .. } => expected,
        };

        assert_eq!(actual, expected, "case={name}");
    }
}

#[test]
fn neo_enabled_sends_both_interim_and_final_with_fixed_text_flag() {
    let cases = [
        (true, false, true),
        (true, true, true),
        (false, false, false),
        (false, true, false),
    ];

    for (http_enabled, is_final, expected_when_supported) in cases {
        let config = parapper_config! {
            neo_http_enabled: http_enabled,
            // Legacy persisted values must no longer suppress interim events.
            neo_send_timing: NeoSendTiming::Final,
            ..ParapperConfig::default()
        };
        let expected = expected_when_supported && ParapperConfig::neo_http_supported();

        assert_eq!(
            should_send_to_neo(&config, is_final),
            expected,
            "http_enabled={http_enabled}, is_final={is_final}"
        );
    }
}
