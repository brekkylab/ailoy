mod bedrock_api;
mod claude_api;
mod claude_cli;
mod codex_cli;
mod deepseek_api;
mod gemini_api;
mod gemini_cli;
mod glm_api;
mod gpt_api;
mod kimi_api;
mod openai_compatible;
mod openrouter_api;
mod qwen_api;

pub use bedrock_api::*;
pub use claude_api::*;
pub use claude_cli::*;
pub use codex_cli::*;
pub use deepseek_api::*;
pub use gemini_api::*;
pub use gemini_cli::*;
pub use glm_api::*;
pub use gpt_api::*;
pub use kimi_api::*;
pub use openai_compatible::*;
pub use openrouter_api::*;
pub use qwen_api::*;

use crate::{
    message::{Message, Role},
    model::RequestRefused,
};

/// Whose thinking a request hands back to Claude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ThinkingReplay {
    /// That of every turn.
    ///
    /// Claude keeps the thinking of earlier turns in its context, from Opus 4.5, Sonnet 4.6 and
    /// Haiku 5.5 on (older models take it out themselves). A request without it has another
    /// prefix than the one before, so each time a turn begins, everything since would be written
    /// to the prompt cache anew.
    EveryTurn,
    /// That of the latest turn alone.
    LatestTurn,
}

impl ThinkingReplay {
    /// Whether `msg` goes out with its thinking, `in_latest_turn` or before it. Claude refuses
    /// thinking without a signature. Thinking whose text was omitted comes back empty but
    /// signed, and goes back as is.
    fn includes(self, msg: &Message, in_latest_turn: bool) -> bool {
        msg.signature.is_some() && (in_latest_turn || self == Self::EveryTurn)
    }
}

/// Whether a turn before the latest has thinking that [`ThinkingReplay::EveryTurn`] includes.
fn has_earlier_thinking(messages: &[Message]) -> bool {
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    let earlier = &messages[..last_user.unwrap_or(messages.len())];
    earlier.iter().any(|m| m.signature.is_some())
}

/// `send`s `body` and, once it is refused, `without`: the same request without the thinking of
/// earlier turns. Claude can refuse that thinking once the system prompt, the tools or a message
/// before it has changed.
async fn send_either<T, F: Future<Output = anyhow::Result<T>>>(
    send: impl Fn(serde_json::Value) -> F,
    body: serde_json::Value,
    without: Option<serde_json::Value>,
) -> anyhow::Result<T> {
    match (send(body).await, without) {
        (Err(e), Some(without)) if e.is::<RequestRefused>() => {
            log::warn!("{e:#}. Trying once more without the thinking of earlier turns");
            send(without).await
        }
        (sent, _) => sent,
    }
}

/// The program a CLI backend starts, for a command that runs in a directory of its own. A path
/// names the program from the host's working directory, so it is made absolute; a bare name is
/// left to the PATH.
fn cli_program(program: &str) -> std::io::Result<std::path::PathBuf> {
    let path = std::path::Path::new(program);
    if path.components().count() > 1 {
        std::path::absolute(path)
    } else {
        Ok(path.to_owned())
    }
}

/// Cuts the next complete SSE event out of `buf` and returns its joined `data:` lines;
/// `None` until a blank line ends one. Comments (keep-alives) and events without data come
/// back empty.
fn next_event(buf: &mut Vec<u8>) -> Option<String> {
    // A blank line is the `\n` that ends a line, then an empty line ended by `\n` or `\r\n`.
    // A stream may mix the two, so the earlier match ends the event.
    let lf = buf.windows(2).position(|w| w == b"\n\n").map(|p| (p, 2));
    let crlf = buf.windows(3).position(|w| w == b"\n\r\n").map(|p| (p, 3));
    let (pos, len) = [lf, crlf].into_iter().flatten().min_by_key(|&(p, _)| p)?;
    let raw: Vec<u8> = buf.drain(..pos + len).collect();
    Some(
        String::from_utf8_lossy(&raw)
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|data| data.strip_prefix(' ').unwrap_or(data))
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        BedrockApiModel, ClaudeApiModel, GeminiApiModel, OpenRouterApiModel, ThinkingReplay,
        cli_program, has_earlier_thinking, next_event, send_either,
    };
    use crate::{
        message::{Message, Part, Role},
        model::{InferLangModel, api_error},
    };

    #[test]
    fn claude_binds_its_thinking_to_the_history_through_every_backend() {
        let bedrock = |id: &str| BedrockApiModel::new(id, "key", "us-east-1");
        let openrouter = |id: &str| OpenRouterApiModel::new(id, "key");
        let models: [(&dyn InferLangModel, bool); 6] = [
            (&ClaudeApiModel::new("claude-opus-5-6", "key"), true),
            (&bedrock("global.anthropic.claude-opus-5-6"), true),
            (&openrouter("anthropic/claude-opus-5.6"), true),
            (&bedrock("openai.gpt-oss-120b-1:0"), false),
            (&openrouter("google/gemini-3.8-flash"), false),
            (&GeminiApiModel::new("gemini-3.8-flash", "key"), false),
        ];
        for (i, (model, binds)) in models.into_iter().enumerate() {
            assert_eq!(model.binds_thinking_to_history(), binds, "model {i}");
        }
    }

    #[test]
    fn thinking_is_included_only_where_signed() {
        let signed = Message::new(Role::Assistant).with_signatured_thinking("", "sig");
        let unsigned = Message {
            thinking: Some("hm".into()),
            ..Message::new(Role::Assistant)
        };
        let none = Message::new(Role::Assistant).with_contents([Part::text("a")]);
        for (replay, in_latest_turn, included) in [
            (ThinkingReplay::EveryTurn, true, [true, false, false]),
            (ThinkingReplay::EveryTurn, false, [true, false, false]),
            (ThinkingReplay::LatestTurn, true, [true, false, false]),
            (ThinkingReplay::LatestTurn, false, [false, false, false]),
        ] {
            assert_eq!(
                [&signed, &unsigned, &none].map(|m| replay.includes(m, in_latest_turn)),
                included,
                "{replay:?}, in_latest_turn: {in_latest_turn}"
            );
        }
    }

    #[test]
    fn earlier_thinking_is_the_signed_thinking_before_the_last_user_message() {
        let user = || Message::new(Role::User).with_contents([Part::text("q")]);
        let signed = || Message::new(Role::Assistant).with_signatured_thinking("", "sig");
        assert!(!has_earlier_thinking(&[user(), signed()]));
        assert!(has_earlier_thinking(&[user(), signed(), user()]));
        let unsigned = Message::new(Role::Assistant).with_contents([Part::text("a")]);
        assert!(!has_earlier_thinking(&[user(), unsigned, user()]));
    }

    #[tokio::test]
    async fn a_refused_body_is_followed_by_the_one_without_earlier_thinking_once() {
        // The status each body is answered with, and the bodies sent.
        for (statuses, without, sent) in [
            ([200, 200], Some("latest"), vec!["all"]),
            ([400, 200], Some("latest"), vec!["all", "latest"]),
            ([400, 400], Some("latest"), vec!["all", "latest"]),
            ([400, 200], None, vec!["all"]),
            // A server that is busy or a key it does not know says nothing about the thinking.
            ([529, 200], Some("latest"), vec!["all"]),
            ([401, 200], Some("latest"), vec!["all"]),
        ] {
            let bodies = std::cell::RefCell::new(Vec::new());
            let send = |body: serde_json::Value| {
                let status = statuses[usize::from(body == "latest")];
                bodies.borrow_mut().push(body);
                std::future::ready(match status {
                    200 => Ok(()),
                    _ => Err(api_error(status, "no".into())),
                })
            };
            let answer = send_either(send, "all".into(), without.map(Into::into)).await;
            assert_eq!(*bodies.borrow(), sent, "{statuses:?}");
            let last = statuses[sent.len() - 1];
            assert_eq!(answer.is_ok(), last == 200, "{statuses:?}");
        }
    }

    #[test]
    fn a_cli_program_path_is_resolved_from_the_host_s_directory() {
        let cwd = std::env::current_dir().unwrap();
        let path = std::path::Path::new("bin").join("claude");
        assert_eq!(
            cli_program(path.to_str().unwrap()).unwrap(),
            cwd.join(&path)
        );
        let dot = std::path::Path::new(".").join("claude");
        assert_eq!(
            cli_program(dot.to_str().unwrap()).unwrap(),
            cwd.join("claude")
        );
        let absolute = cwd.join("abs").join("claude");
        assert_eq!(cli_program(absolute.to_str().unwrap()).unwrap(), absolute);
        assert_eq!(
            cli_program("claude").unwrap(),
            std::path::Path::new("claude")
        );
    }

    #[test]
    fn next_event_splits_crlf_event_followed_by_lf_event() {
        let mut buf = b"data: one\r\n\r\ndata: two\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert_eq!(buf, b"data: two\n\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("two"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_splits_lf_line_followed_by_crlf_blank_line() {
        let mut buf = b"data: one\n\r\ndata: two\r\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert_eq!(buf, b"data: two\r\n\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("two"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_splits_crlf_line_followed_by_lf_blank_line() {
        let mut buf = b"data: one\r\n\ndata: two\r\n\r\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert_eq!(buf, b"data: two\r\n\r\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("two"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_splits_lf_event_followed_by_crlf_event() {
        let mut buf = b"data: one\n\ndata: two\r\n\r\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert_eq!(buf, b"data: two\r\n\r\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("two"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_leaves_the_start_of_the_next_event() {
        let mut buf = b"data: {\"a\":1}\n\ndata: {\"b\"".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("{\"a\":1}"));
        assert_eq!(buf, b"data: {\"b\"");
        assert_eq!(next_event(&mut buf), None);
        assert_eq!(buf, b"data: {\"b\"");

        buf.extend_from_slice(b":2}\n\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("{\"b\":2}"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_waits_for_a_blank_line() {
        let mut buf = b"data: one\r\n".to_vec();
        assert_eq!(next_event(&mut buf), None);
        buf.extend_from_slice(b"\r\n");
        assert_eq!(next_event(&mut buf).as_deref(), Some("one"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_ends_an_event_at_crlf_crlf() {
        let mut buf = b"data: first\r\n\r\ndata: sec".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("first"));
        assert_eq!(buf, b"data: sec");
    }

    #[test]
    fn next_event_joins_data_lines_with_or_without_a_space() {
        let mut buf = b"event: message\ndata: one\ndata:two\n\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some("one\ntwo"));
        assert!(buf.is_empty());
    }

    #[test]
    fn next_event_handles_comments_multiline_data_and_incomplete_buffers() {
        let mut buf = b": keep-alive\r\n\r\ndata: a\ndata:b\n\ndata: partial\r\n".to_vec();
        assert_eq!(next_event(&mut buf).as_deref(), Some(""));
        assert_eq!(next_event(&mut buf).as_deref(), Some("a\nb"));
        assert_eq!(buf, b"data: partial\r\n");
        assert_eq!(next_event(&mut buf), None);
        assert_eq!(buf, b"data: partial\r\n");
    }
}
