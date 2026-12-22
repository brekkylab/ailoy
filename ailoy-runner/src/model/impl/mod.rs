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
    use super::next_event;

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
