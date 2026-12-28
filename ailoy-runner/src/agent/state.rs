use crate::{
    agent::AgentState,
    message::{Message, Part, Role},
};

use super::TruncationPolicy;

/// What stands in for an image [`truncate_history`] replaced.
pub(super) const IMAGE_PLACEHOLDER: &str = "[image from an earlier turn removed]";

/// What stands in for a tool result's contents [`truncate_history`] replaced.
pub(super) const TOOL_RESULT_PLACEHOLDER: &str = "[context truncated]";

/// Replace old images and tool results in the history of `state` by placeholders, as `policy`
/// says. No message is removed, and a tool result keeps its id, since APIs such as Claude's
/// refuse a call without its result. Images a person attached are left alone.
///
/// Only what is before the turn in progress is replaced: Claude refuses a thinking block
/// handed back once anything before it has changed. The thinking of the turns before it loses
/// its signature after the first message replaced, since a backend hands back that of an
/// earlier turn only where signed. A turn begins after an assistant's message that calls no
/// tool, so one a user message came into the middle of, or one that was cut short and goes on,
/// is whole.
pub(super) fn truncate_history(state: &mut AgentState, policy: &TruncationPolicy) {
    let turn = crate::message::turn_start(&state.history);
    let Some(first) = replace_old(state, turn, policy) else {
        return;
    };
    for message in &mut state.history[first..turn] {
        message.signature = None;
    }
}

/// Does the replacing of [`truncate_history`] in the messages before `turn`, and gives where the
/// first message it changed is.
fn replace_old(state: &mut AgentState, turn: usize, policy: &TruncationPolicy) -> Option<usize> {
    let history = &mut state.history[..turn];
    let mut first = None;
    // Past `max_images` images in tool results, the oldest go until
    // `preserve_recent_images` remain: many at once, so the prompt cache breaks once in
    // several turns rather than every turn.
    if policy.max_images > 0 {
        let images: Vec<(usize, usize)> = history
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == Role::Tool)
            .flat_map(|(i, m)| {
                let parts = m.contents.iter().enumerate();
                parts
                    .filter(|(_, p)| p.is_image())
                    .map(move |(j, _)| (i, j))
            })
            .collect();
        if images.len() > policy.max_images {
            let replaced = images.len().saturating_sub(policy.preserve_recent_images);
            for (i, j) in images.into_iter().take(replaced) {
                history[i].contents[j] = Part::text(IMAGE_PLACEHOLDER);
                first = first.or(Some(i));
            }
        }
    }

    // Once the last call read past `max_input_tokens`, the tool results before the
    // latest `preserve_recent_turns` turns lose their contents, the turn in progress counted
    // as the latest; with fewer turns than that, nothing changes.
    if policy.max_input_tokens == 0 || state.context_tokens.unwrap_or(0) <= policy.max_input_tokens
    {
        return first;
    }
    // Each turn before it begins where a user message follows the turn before, or nothing but
    // the system message.
    let begins = |at: usize| {
        let after = |last: &Message| last.role == Role::System || last.ends_turn();
        history[at].role == Role::User && history[..at].last().is_none_or(after)
    };
    let begun: Vec<usize> = (0..history.len()).filter(|at| begins(*at)).collect();
    let earlier = policy.preserve_recent_turns.max(1) - 1;
    let preserve_from = match earlier {
        0 => history.len(),
        earlier => match begun.iter().rev().nth(earlier - 1) {
            Some(at) => *at,
            None => return first,
        },
    };
    let replaced = vec![Part::text(TOOL_RESULT_PLACEHOLDER)];
    for (at, message) in history[..preserve_from].iter_mut().enumerate() {
        if message.role == Role::Tool && message.contents != replaced {
            message.contents = replaced.clone();
            first = Some(first.map_or(at, |first: usize| first.min(at)));
            // The model no longer has what that call read of a file to change it by.
            let read_by = |seen: &ailoy_core::agent::SeenFile| {
                seen.read_by.is_some() && seen.read_by == message.id
            };
            state.files.retain(|_, seen| !read_by(seen));
        }
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datatype::Value;
    use crate::message::Message;

    fn sys() -> Message {
        Message::new(Role::System).with_contents([Part::text("system")])
    }

    fn user(text: &str) -> Message {
        Message::new(Role::User).with_contents([Part::text(text)])
    }

    fn asst(text: &str) -> Message {
        Message::new(Role::Assistant).with_contents([Part::text(text)])
    }

    fn call(id: &str) -> Message {
        Message::new(Role::Assistant).with_tool_calls([Part::function(id, "echo", Value::null())])
    }

    fn result(id: &str) -> Message {
        Message::new(Role::Tool)
            .with_id(id)
            .with_contents([Part::text("ok")])
    }

    fn image() -> Part {
        Part::image_embedded("image/png", vec![0u8; 4].into()).unwrap()
    }

    fn shot(id: &str) -> Message {
        Message::new(Role::Tool)
            .with_id(id)
            .with_contents([Part::text("the page"), image()])
    }

    fn images_in(history: &[Message]) -> usize {
        history
            .iter()
            .flat_map(|m| &m.contents)
            .filter(|p| p.is_image())
            .count()
    }

    /// Whether each tool result in `history` lost its contents.
    fn truncated(history: &[Message]) -> Vec<bool> {
        history
            .iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| m.contents[0].as_text() == Some(TOOL_RESULT_PLACEHOLDER))
            .collect()
    }

    /// A user message that came into the middle of a turn begins none, and a turn that was cut
    /// short and goes on is left whole: nothing in the turn in progress is replaced.
    #[test]
    fn test_the_turn_in_progress_is_left_whole() {
        let policy = TruncationPolicy {
            max_input_tokens: 10,
            preserve_recent_turns: 1,
            max_images: 1,
            preserve_recent_images: 0,
        };
        let turn = |n: usize| [user("u"), call(&format!("c{n}")), shot(&format!("c{n}"))];
        // A turn that ended, then one a user message came into and that was cut short.
        let mut history = vec![sys()];
        history.extend(turn(1));
        history.push(asst("a1"));
        history.extend(turn(2));
        history.extend(turn(3));
        history.push(user("go on"));
        let mut state = AgentState::new().with_history(history);
        state.context_tokens = Some(100);

        truncate_history(&mut state, &policy);
        assert_eq!(truncated(&state.history), [true, false, false]);
        assert_eq!(images_in(&state.history), 2);
        assert_eq!(crate::message::turn_start(&state.history), 5);
    }

    /// Thinking keeps its signature before the first result replaced and in the turn just begun,
    /// and loses it in between; what was replaced once changes nothing the next time.
    #[test]
    fn test_thinking_after_a_replaced_result_loses_its_signature() {
        let signed = |message: Message| message.with_signatured_thinking("hm", "sig");
        let turn = |n: usize| {
            let id = format!("c{n}");
            [user("u"), signed(call(&id)), result(&id), signed(asst("a"))]
        };
        let signatures = |state: &AgentState| -> Vec<bool> {
            let answers = state.history.iter().filter(|m| m.role == Role::Assistant);
            answers.map(|m| m.signature.is_some()).collect()
        };
        let policy = TruncationPolicy {
            max_input_tokens: 10,
            preserve_recent_turns: 2,
            ..Default::default()
        };
        let mut history = vec![sys()];
        history.extend([turn(1), turn(2)].concat());
        history.push(user("u"));
        let mut state = AgentState::new().with_history(history);

        state.context_tokens = Some(10);
        truncate_history(&mut state, &policy);
        assert_eq!(signatures(&state), [true; 4]);

        state.context_tokens = Some(11);
        truncate_history(&mut state, &policy);
        assert_eq!(truncated(&state.history), [true, false]);
        assert_eq!(signatures(&state), [true, false, false, false]);
        let thinking = |m: &Message| m.role != Role::Assistant || m.thinking.is_some();
        assert!(state.history.iter().all(thinking));

        // The next turn begins: only the second result is replaced now.
        state.history.push(signed(asst("a")));
        state.history.push(user("u"));
        state.history[2].signature = Some("sig".to_owned());
        state.history[4].signature = Some("sig".to_owned());
        truncate_history(&mut state, &policy);
        assert_eq!(truncated(&state.history), [true, true]);
        assert_eq!(signatures(&state), [true, true, false, false, false]);
    }

    /// A file is remembered no longer once the result of the call that read it is replaced:
    /// the model does not have what it read to change the file by.
    #[test]
    fn test_a_file_whose_read_is_truncated_is_forgotten() {
        let seen = |read_by: &str| ailoy_core::agent::SeenFile {
            etag: "e".to_owned(),
            read_by: Some(read_by.to_owned()),
        };
        let history = [
            sys(),
            user("u1"),
            call("c1"),
            result("c1"),
            asst("a1"),
            user("u2"),
            call("c2"),
            result("c2"),
            asst("a2"),
            user("u3"),
        ];
        let mut state = AgentState::new().with_history(history);
        state.context_tokens = Some(200);
        state.files = [
            ("old".to_owned(), seen("c1")),
            ("new".to_owned(), seen("c2")),
        ]
        .into();
        let policy = TruncationPolicy {
            max_input_tokens: 100,
            preserve_recent_turns: 2,
            ..Default::default()
        };
        truncate_history(&mut state, &policy);
        assert_eq!(truncated(&state.history), [true, false]);
        assert_eq!(state.files.keys().collect::<Vec<_>>(), ["new"]);
    }

    /// The tool results of the turns before the latest `preserve_recent_turns` lose their
    /// contents and keep their ids; no message goes. Turns count from user messages, so a
    /// turn of several assistant messages is one.
    #[test]
    fn test_old_tool_results_are_truncated_past_the_token_limit() {
        let history = vec![
            sys(),
            user("u1"),
            call("c1"),
            result("c1"),
            asst("a1"),
            user("u2"),
            call("c2"),
            result("c2"),
            asst("a2"),
            user("u3"),
        ];
        let policy = |preserve_recent_turns| TruncationPolicy {
            max_input_tokens: 100,
            preserve_recent_turns,
            ..Default::default()
        };

        let read = |context_tokens| AgentState {
            context_tokens,
            ..AgentState::new().with_history(history.clone())
        };

        let mut state = read(Some(200));
        truncate_history(&mut state, &policy(2));
        let cut = &state.history;
        assert_eq!(truncated(cut), [true, false]);
        assert_eq!(cut.len(), history.len());
        assert_eq!(cut[0].role, Role::System);
        assert_eq!(cut[3].id.as_deref(), Some("c1"));

        // The turn just begun is always kept, so `0` acts as `1`.
        for preserve in [0, 1] {
            let mut state = read(Some(200));
            truncate_history(&mut state, &policy(preserve));
            assert_eq!(
                truncated(&state.history),
                [true, true],
                "preserve: {preserve}"
            );
        }

        // Fewer turns than preserved, at the limit, or without a limit: nothing changes.
        for (preserve, max_input_tokens, tokens) in [(3, 100, 200), (1, 100, 100), (1, 0, 200)] {
            let mut state = read(Some(tokens));
            truncate_history(
                &mut state,
                &TruncationPolicy {
                    max_input_tokens,
                    preserve_recent_turns: preserve,
                    ..Default::default()
                },
            );
            assert_eq!(
                truncated(&state.history),
                [false, false],
                "{preserve} {max_input_tokens} {tokens}"
            );
        }
    }

    /// Past the cap the oldest images in tool results go until the preserved remain; at it,
    /// none does. The text beside each and a person's images stay.
    #[test]
    fn test_images_past_the_cap_are_replaced_oldest_first() {
        let images = |max_images, preserve_recent_images| TruncationPolicy {
            max_images,
            preserve_recent_images,
            ..Default::default()
        };
        let mut state = AgentState::new().with_history([
            sys(),
            Message::new(Role::User).with_contents([Part::text("u1"), image()]),
        ]);
        state
            .history
            .extend((1..=4).map(|n| shot(&format!("c{n}"))));
        // The turn the images are in has ended, and the next begins.
        state.history.extend([asst("a1"), user("u2")]);

        truncate_history(&mut state, &images(4, 2));
        assert_eq!(images_in(&state.history), 5);

        state.history.insert(6, shot("c5"));
        truncate_history(&mut state, &images(4, 2));
        assert_eq!(images_in(&state.history), 3);
        assert!(state.history[1].contents[1].is_image());
        assert!(
            state.history[2..=4]
                .iter()
                .all(|m| m.contents[1].as_text() == Some(IMAGE_PLACEHOLDER))
        );
        assert!(
            state.history[5..=6]
                .iter()
                .all(|m| m.contents[1].is_image())
        );
        assert_eq!(state.history[2].contents[0].as_text(), Some("the page"));
        assert_eq!(state.history[2].id.as_deref(), Some("c1"));

        // A cap of `0` is off; preserving none clears them all.
        truncate_history(&mut state, &images(0, 0));
        assert_eq!(images_in(&state.history), 3);
        truncate_history(&mut state, &images(1, 0));
        assert_eq!(images_in(&state.history), 1);
    }
}
