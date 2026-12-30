use std::{any::Any, collections::HashMap, panic::AssertUnwindSafe, sync::Arc};

use crate::console::Sandbox;
use anyhow::Context as _;
use futures::{
    FutureExt as _, StreamExt as _,
    stream::{BoxStream, FuturesUnordered},
};

use super::{
    AgentSpec, AgentState, ContextManager,
    context::unread_from,
    hook::{TurnHook, TurnVerdict},
    image::fit_images_off_runtime,
    memory::{memory_tool, render_memory},
    skill::render_skills,
    spec::split_desc,
};
use crate::{
    browser,
    datatype::Value,
    message::{Delta as _, FinishReason, Message, MessageDeltaOutput, MessageOutput, Part, Role},
    model::{
        InferLangModel, LangModelOptions, RequestRefused, check_vendor_options, create_lang_model,
    },
    tool::{
        CancellationToken, ToolCall, ToolDesc, ToolEnv, ToolFunc, ToolPostHook, ToolPreHook,
        ToolVerdict, create_tool, r#impl::get_web_search_tool_factory, tool_error,
    },
};

/// Per-part size limit for tool results, past which the middle is cut out.
pub(crate) const MAX_TOOL_RESULT_CHARS: usize = 30_000;

/// The error a turn ends with when the model's output limit cut its reply. The cut reply
/// stays in the history, so the next query can ask for the rest.
const CUT_OFF: &str = "the model's reply was cut off at its output limit";

/// An agent that drives an [`InferLangModel`] through multi-turn, tool-augmented
/// conversations.
///
/// Pairs an [`AgentSpec`] (model + instruction + tools) with an [`AgentState`]
/// (history + sandbox). [`run`](Self::run) streams one turn, calling tools until the model
/// answers, and appends every message to the history.
pub struct Agent {
    model: Arc<dyn InferLangModel>,

    options: LangModelOptions,

    pub(super) tool_descs: Vec<ToolDesc>,

    tools: HashMap<String, ToolFunc>,

    /// Asked, in order, whether each tool call runs; the first to deny stops it. These and the
    /// hooks below are the agent's own, so they hold when `state` is replaced.
    tool_pre_hooks: Vec<Arc<dyn ToolPreHook>>,

    /// Each tool result passes through these, in order, before it reaches the history.
    tool_post_hooks: Vec<Arc<dyn ToolPostHook>>,

    /// Asked, in order, whether the turn goes on once a reply's calls have their results; the first
    /// to end it does.
    turn_hooks: Vec<Arc<dyn TurnHook>>,

    pub state: AgentState,

    /// Cuts old tool results out of the history as a turn begins, once a call's input has
    /// grown past its limit.
    context_manager: Option<ContextManager>,
}

impl Agent {
    /// Create an agent with a fresh [`AgentState`].
    pub async fn try_new(spec: AgentSpec) -> anyhow::Result<Self> {
        Self::try_with_state(spec, AgentState::new()).await
    }

    /// Create an agent with `state`.
    ///
    /// The model is built from `spec.model` through [`create_lang_model`], and each of
    /// `spec.tools` through [`create_tool`]. Unless `state.history` already has a
    /// [`Role::System`] message, one built from `spec.instruction`, [`AgentSpec::skills`],
    /// the skills of the sandbox's abins and [`AgentSpec::memory`] is put first.
    ///
    /// Errors if the folders on the way to the memory cannot be made, its file cannot be read,
    /// or `spec.tools` has a `memory` tool beside it; or if the model does not run on the API
    /// `spec.model_options` has settings for. Async because skills are read through the sandbox.
    pub async fn try_with_state(spec: AgentSpec, mut state: AgentState) -> anyhow::Result<Self> {
        let model = create_lang_model(&spec.model).await?;
        if let Some(options) = &spec.model_options {
            check_vendor_options(&spec.model, options)?;
        }

        if spec.memory.is_some() && spec.tools.iter().any(|d| d.name == "memory") {
            anyhow::bail!("the spec has a `memory` tool of its own beside a memory");
        }

        // Errors if any spec tool is missing.
        let mut tools = HashMap::with_capacity(spec.tools.len());
        for desc in &spec.tools {
            let func = match (&spec.web_search_engines, desc.name.as_str()) {
                // The engines are this spec's, so its `web_search` is built here.
                (Some(engines), "web_search") => {
                    get_web_search_tool_factory(engines.clone())(desc)?
                }
                _ => create_tool(desc)?,
            };
            tools.insert(desc.name.clone(), func);
        }
        let mut tool_descs = spec.tools.clone();

        // Made absolute first, so a later change of the current directory still finds it.
        let memory = spec.memory.as_ref().map(|m| m.prepared()).transpose()?;
        if let Some(memory) = &memory {
            let (desc, func) = memory_tool(memory);
            tools.insert(desc.name.clone(), func);
            tool_descs.push(desc);
        }

        // Like memory, bound to this agent's own browser rather than resolved by name.
        if let Some(session) = &state.browser {
            for (desc, func) in browser::tools(session, state.sandbox.is_some()) {
                tools.insert(desc.name.clone(), func);
                tool_descs.push(desc);
            }
        }

        if !state.history.iter().any(|m| m.role == Role::System) {
            let org = split_desc(&spec.model).0;
            let skills = render_skills(&spec.skills, state.sandbox.as_ref(), org).await?;
            let memory = memory.as_ref().map(render_memory).transpose()?;
            // Last, so what comes before it stays a cacheable prefix across sessions.
            let text = [spec.instruction, skills, memory]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join("\n\n");
            if !text.is_empty() {
                state.history.insert(
                    0,
                    Message::new(Role::System).with_contents([Part::text(text)]),
                );
            }
        }

        Ok(Self {
            model,
            options: spec.model_options.unwrap_or_default(),
            tool_descs,
            tools,
            tool_pre_hooks: std::mem::take(&mut state.tool_pre_hooks),
            tool_post_hooks: std::mem::take(&mut state.tool_post_hooks),
            turn_hooks: std::mem::take(&mut state.turn_hooks),
            state,
            context_manager: None,
        })
    }

    /// The whole conversation so far.
    pub fn history(&self) -> &[Message] {
        &self.state.history
    }

    pub fn context_manager(&self) -> Option<&ContextManager> {
        self.context_manager.as_ref()
    }

    pub fn set_context_manager(&mut self, context_manager: Option<ContextManager>) {
        self.context_manager = context_manager;
    }

    /// Truncate the history if the last call's input went past the context manager's limit.
    ///
    /// Run only as a turn begins. A turn's requests send back the thinking the model has produced
    /// in it, and the Claude API can refuse a thinking block once anything before it has changed,
    /// so a turn's input may grow past the limit until the next turn begins.
    fn manage_context(&mut self) {
        if let Some(cm) = &self.context_manager
            && cm.max_input_tokens > 0
            && self.state.last_input_tokens.unwrap_or(0) > cm.max_input_tokens
        {
            cm.truncate_history(&mut self.state.history);
        }
    }

    /// Commit the model's `output` to the history and return whether it was added, noting its
    /// input size for [`manage_context`](Self::manage_context) either way. A reply with nothing
    /// in it (a refusal, or a cut-off inside its only tool call) is left out, so no backend is
    /// asked to send an empty assistant message on the next call.
    fn commit(&mut self, output: &MessageOutput) -> bool {
        if let Some(usage) = &output.usage {
            self.state.last_input_tokens = Some(usage.input_tokens);
        }
        let message = &output.message;
        let empty = message.contents.is_empty()
            && message.tool_calls.as_ref().is_none_or(Vec::is_empty)
            && message.thinking.as_ref().is_none_or(String::is_empty)
            && message.signature.is_none();
        if !empty {
            self.state.history.push(message.clone());
        }
        !empty
    }

    /// Run one turn, yielding each model message and tool result as it completes.
    ///
    /// If the model fails before its first message of the turn, or that message has nothing
    /// in it, `query` is taken back out of the history, so the agent can be run again. What
    /// the model's API refuses in a tool result goes back to the model as an error saying so,
    /// once per batch. A reply the model's output limit cut short is yielded and then ends the
    /// turn with an error. A [`TurnHook`] may end the turn after the tool results, without a reply.
    pub fn run(
        &mut self,
        query: impl Into<Message>,
    ) -> BoxStream<'_, anyhow::Result<MessageOutput>> {
        self.run_inner(query.into(), None)
    }

    /// Like [`run`](Self::run), but lends every tool and hook of the turn `context`. Tools and tool
    /// hooks read it with [`ToolEnv::context`], and a [`TurnHook`] is handed it. The agent does not
    /// keep it: the next turn has its own.
    pub fn run_with_ctx(
        &mut self,
        query: impl Into<Message>,
        context: Arc<dyn Any + Send + Sync>,
    ) -> BoxStream<'_, anyhow::Result<MessageOutput>> {
        self.run_inner(query.into(), Some(context))
    }

    fn run_inner(
        &mut self,
        query: Message,
        context: Option<Arc<dyn Any + Send + Sync>>,
    ) -> BoxStream<'_, anyhow::Result<MessageOutput>> {
        Box::pin(async_stream::try_stream! {
            let start = self.begin_turn(query).await;
            let mut committed = false;
            // The latest tool results as they were before what the API refused in them was
            // replaced, while that stands: a second refusal puts them back and ends the turn.
            let mut refused: Option<Vec<Message>> = None;
            loop {
                let output = match self
                    .model
                    .infer(&self.state.history, &self.tool_descs, &self.options)
                    .await
                {
                    Ok(output) => output,
                    Err(e) => {
                        if let Some(saved) = refused.take() {
                            restore_results(&mut self.state.history, saved);
                        } else if let Some(saved) = mend_refusal(&mut self.state.history, &e) {
                            refused = Some(saved);
                            continue;
                        }
                        if !committed {
                            self.state.history.pop();
                        }
                        Err(e)?
                    }
                };
                refused = None;
                if self.commit(&output) {
                    committed = true;
                } else if !committed {
                    // Nothing of the turn reached the history: take the query back out too.
                    self.state.history.pop();
                }

                let calls = tool_calls(&output);
                let cut_off = matches!(output.finish_reason, FinishReason::Length {});
                yield output;
                if cut_off {
                    Err(anyhow::anyhow!(CUT_OFF))?;
                }
                if calls.is_empty() {
                    break;
                }

                let mut results = self.call_tools(calls, context.clone());
                while let Some(message) = results.next().await {
                    let message = message?;
                    self.state.history.push(message.clone());
                    yield tool_output(message);
                }
                if self.turn_verdict(start, context.as_deref()).await? == TurnVerdict::End {
                    break;
                }
            }
        })
    }

    /// Like [`run`](Self::run), but yields the model's output as deltas while it is
    /// generated, and each tool result as one complete delta. A `finish_reason` marks the
    /// end of a message.
    pub fn run_stream(
        &mut self,
        query: impl Into<Message>,
    ) -> BoxStream<'_, anyhow::Result<MessageDeltaOutput>> {
        self.run_stream_inner(query.into(), None)
    }

    /// Like [`run_stream`](Self::run_stream), but lends `context` as
    /// [`run_with_ctx`](Self::run_with_ctx) does.
    pub fn run_stream_with_ctx(
        &mut self,
        query: impl Into<Message>,
        context: Arc<dyn Any + Send + Sync>,
    ) -> BoxStream<'_, anyhow::Result<MessageDeltaOutput>> {
        self.run_stream_inner(query.into(), Some(context))
    }

    fn run_stream_inner(
        &mut self,
        query: Message,
        context: Option<Arc<dyn Any + Send + Sync>>,
    ) -> BoxStream<'_, anyhow::Result<MessageDeltaOutput>> {
        Box::pin(async_stream::try_stream! {
            let start = self.begin_turn(query).await;
            let mut committed = false;
            let mut refused: Option<Vec<Message>> = None;
            loop {
                let mut deltas =
                    self.model
                        .infer_stream(&self.state.history, &self.tool_descs, &self.options);
                let mut acc = MessageDeltaOutput::new();
                let mut failure = None;
                while let Some(delta) = deltas.next().await {
                    let step = delta.and_then(|delta| {
                        let prev = std::mem::replace(&mut acc, MessageDeltaOutput::new());
                        acc = prev.accumulate(delta.clone())?;
                        Ok(delta)
                    });
                    match step {
                        Ok(delta) => yield delta,
                        Err(e) => {
                            failure = Some(e);
                            break;
                        }
                    }
                }
                let output = match failure.map_or_else(|| acc.finish(), Err) {
                    Ok(output) => output,
                    Err(e) => {
                        if let Some(saved) = refused.take() {
                            restore_results(&mut self.state.history, saved);
                        } else if let Some(saved) = mend_refusal(&mut self.state.history, &e) {
                            refused = Some(saved);
                            continue;
                        }
                        if !committed {
                            self.state.history.pop();
                        }
                        Err(e)?
                    }
                };
                refused = None;
                if self.commit(&output) {
                    committed = true;
                } else if !committed {
                    // Nothing of the turn reached the history: take the query back out too.
                    self.state.history.pop();
                }
                if matches!(output.finish_reason, FinishReason::Length {}) {
                    Err(anyhow::anyhow!(CUT_OFF))?;
                }

                // Already streamed as deltas.
                let calls = tool_calls(&output);
                if calls.is_empty() {
                    break;
                }

                let mut results = self.call_tools(calls, context.clone());
                while let Some(message) = results.next().await {
                    let message = message?;
                    self.state.history.push(message.clone());
                    yield tool_output(message).into();
                }
                if self.turn_verdict(start, context.as_deref()).await? == TurnVerdict::End {
                    break;
                }
            }
        })
    }

    /// Add `query` to the history, led by a browser reconnection the agent has not heard of,
    /// and truncate the history if it has grown past the context manager's limit. Returns where the
    /// turn starts in the history, at its query.
    async fn begin_turn(&mut self, mut query: Message) -> usize {
        close_dangling_calls(&mut self.state.history);
        // No context manager acts as one with every setting left out.
        let default = ContextManager::default();
        let cm = self.context_manager.as_ref().unwrap_or(&default);
        cm.cap_images(&mut self.state.history);
        if let Some(note) = self.state.browser.as_ref().and_then(|b| b.catch_up()) {
            query.contents.insert(0, Part::text(note));
        }
        let query = fit_images_off_runtime(query).await;
        self.state.history.push(query);
        self.manage_context();
        self.state.history.len() - 1
    }

    /// Whether the turn that starts at `start` goes on from the tool results that end the history.
    async fn turn_verdict(
        &self,
        start: usize,
        context: Option<&(dyn Any + Send + Sync)>,
    ) -> anyhow::Result<TurnVerdict> {
        let messages = &self.state.history[start..];
        for hook in &self.turn_hooks {
            let asked = AssertUnwindSafe(async { hook.decide(messages, context).await });
            match asked.catch_unwind().await {
                Ok(verdict) => match verdict.context("a turn hook failed")? {
                    TurnVerdict::Proceed => {}
                    TurnVerdict::End => return Ok(TurnVerdict::End),
                },
                Err(_) => anyhow::bail!("a turn hook panicked"),
            }
        }
        Ok(TurnVerdict::Proceed)
    }

    /// Connects this agent's browser now rather than on its first use. This is when the browser
    /// asks the person, so call it while they are at their screen. A no-op once connected.
    pub async fn start_browser(&mut self) -> anyhow::Result<()> {
        self.state
            .browser
            .clone()
            .context("this agent has no browser")?
            .start()
            .await
    }

    /// Run `calls` concurrently, yielding each result as a [`Role::Tool`] message as it
    /// finishes, one per call.
    fn call_tools(
        &self,
        calls: Vec<Part>,
        context: Option<Arc<dyn Any + Send + Sync>>,
    ) -> BoxStream<'static, anyhow::Result<Message>> {
        let sandbox = self.state.sandbox.clone();
        let pre_hooks = self.tool_pre_hooks.clone();
        let post_hooks = self.tool_post_hooks.clone();
        let calls: Arc<[ToolCall]> = calls
            .iter()
            .filter_map(Part::as_function)
            .map(|(id, name, args)| ToolCall::new(id, name, args.clone()))
            .collect();
        (0..calls.len())
            .map(|i| {
                let ToolCall { name, .. } = &calls[i];
                let tool = self.tools.get(name).cloned();
                call_tool(
                    calls.clone(),
                    i,
                    tool,
                    sandbox.clone(),
                    context.clone(),
                    pre_hooks.clone(),
                    post_hooks.clone(),
                )
            })
            .collect::<FuturesUnordered<_>>()
            .map(Ok)
            .boxed()
    }
}

/// The tool calls `output` stops at; empty when the model has answered.
fn tool_calls(output: &MessageOutput) -> Vec<Part> {
    match output.finish_reason {
        FinishReason::ToolCall {} => output.message.tool_calls.clone().unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn tool_output(message: Message) -> MessageOutput {
    MessageOutput {
        message,
        finish_reason: FinishReason::Stop {},
        usage: None,
    }
}

/// Answer every call of the last assistant message that has no result yet, as when the
/// caller dropped the stream mid-turn. Without this the
/// next request carries calls without results, which APIs reject (Claude with a 400).
fn close_dangling_calls(history: &mut Vec<Message>) {
    let Some(at) = history.iter().rposition(|m| m.role == Role::Assistant) else {
        return;
    };
    let answered = history[at + 1..]
        .iter()
        .take_while(|m| m.role == Role::Tool)
        .count();
    let results: Vec<Message> = history[at]
        .tool_calls
        .iter()
        .flatten()
        .filter_map(Part::as_function)
        .map(|(id, ..)| id)
        .filter(|id| {
            !history[at + 1..at + 1 + answered]
                .iter()
                .any(|m| m.id.as_deref() == Some(*id))
        })
        .map(|id| {
            let reason =
                "the call was interrupted before it returned, and what it had done by then stays done";
            tool_error(id.to_owned(), reason)
        })
        .collect();
    let end = at + 1 + answered;
    history.splice(end..end, results);
}

/// What the API refused in a request, read from its message, and so what to send the
/// request again without. Only [`LastImages`](Self::LastImages) is diagnosed and mended;
/// the rest name the refusals a mend is known for, and are ignored until they have one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refused {
    /// An image in the tool results the model has not replied to yet.
    LastImages,
    /// Text or values in the tool results the model has not replied to yet, too large in all though each
    /// part is within [`MAX_TOOL_RESULT_CHARS`]. Mend: cut the largest down.
    #[allow(dead_code)]
    LastTexts,
    /// An image in an earlier turn, caught by the stricter limits past twenty images in a
    /// request. Mend: stand a placeholder in for the images of stale turns.
    #[allow(dead_code)]
    OlderImages,
    /// The whole history, over the model's context limit. Mend: truncate it as
    /// [`ContextManager`] does, without waiting for the usage that triggers it. Past a turn's
    /// first request this changes what comes before the turn's thinking, so the requests after
    /// must leave that thinking out (see [`Agent::manage_context`]).
    #[allow(dead_code)]
    TooLong,
}

impl Refused {
    /// `None` for a refusal nothing here can mend (a bad key, a prompt over the limit),
    /// whose request stays as it was.
    ///
    /// "image" is the sign of [`Refused::LastImages`]: broad enough for each backend's
    /// wording, and absent from the refusals that are not about one. Telling the last batch's
    /// images from older ones takes the API's path or dimensions, which no rule reads yet.
    fn diagnose(refused: &RequestRefused) -> Option<Self> {
        let message = refused.message.to_lowercase();
        if message.contains("image") {
            return Some(Self::LastImages);
        }
        None
    }

    /// Replace what was refused so the history can be sent again. Returns the results as
    /// they were, for [`restore_results`] should the API refuse again; `None` when nothing
    /// of the kind is there to replace, or this kind has no mend.
    fn mend(self, history: &mut [Message], refused: &RequestRefused) -> Option<Vec<Message>> {
        match self {
            Self::LastImages => replace_last_parts(history, Part::is_image, "image", refused),
            Self::LastTexts | Self::OlderImages | Self::TooLong => None,
        }
    }
}

/// Replace every part for which `is_refused` holds, in the tool results of `history` that the
/// model has not replied to yet, by a note saying the API refused that `what`, in the API's own
/// words, so the model learns of it. A query follows those results when the turn that made them
/// ended without a reply. Returns the messages after the model's last as they were; `None` when
/// no such result has such a part.
fn replace_last_parts(
    history: &mut [Message],
    is_refused: fn(&Part) -> bool,
    what: &str,
    refused: &RequestRefused,
) -> Option<Vec<Message>> {
    let from = unread_from(history);
    let unread = &mut history[from..];
    let results = unread.iter().filter(|m| m.role == Role::Tool);
    if !results.flat_map(|m| &m.contents).any(is_refused) {
        return None;
    }
    let saved = unread.to_vec();
    let text = middle_truncate(
        &format!(
            "The model's API refused this {what}, so it was dropped; return it another way, \
             or go on without it. The API said: {refused}"
        ),
        MAX_TOOL_RESULT_CHARS,
    );
    let results = unread.iter_mut().filter(|m| m.role == Role::Tool);
    for part in results.flat_map(|m| &mut m.contents) {
        if is_refused(part) {
            *part = Part::text(text.clone());
        }
    }
    Some(saved)
}

/// When `error` is the API refusing something the last tool results carry, replace it so
/// the history can be sent again. See [`Refused::mend`] for the return; `None` when `error`
/// is anything else.
fn mend_refusal(history: &mut [Message], error: &anyhow::Error) -> Option<Vec<Message>> {
    let refused = error.downcast_ref::<RequestRefused>()?;
    Refused::diagnose(refused)?.mend(history, refused)
}

/// Put the messages `saved` by [`replace_last_parts`] back in place of what it left.
fn restore_results(history: &mut [Message], saved: Vec<Message>) {
    let from = history.len() - saved.len();
    history[from..].clone_from_slice(&saved);
}

/// Run one tool call to its result, the last message its stream yields.
///
/// Whatever goes wrong (an unknown tool, a missing sandbox, a refusal, a panic) becomes the
/// result, so the model gets exactly one per call and can recover.
#[allow(clippy::too_many_arguments)]
async fn call_tool(
    calls: Arc<[ToolCall]>,
    i: usize,
    tool: Option<ToolFunc>,
    sandbox: Option<Sandbox>,
    context: Option<Arc<dyn Any + Send + Sync>>,
    pre_hooks: Vec<Arc<dyn ToolPreHook>>,
    post_hooks: Vec<Arc<dyn ToolPostHook>>,
) -> Message {
    let call = calls[i].clone();
    let ToolCall { id, name, args, .. } = call.clone();
    let cancellation = CancellationToken::new();
    let stopped = cancellation.clone().drop_guard();
    let env = ToolEnv::new(sandbox.as_ref(), context.as_deref())
        .with_cancellation(&cancellation)
        .with_calls(&calls);
    let mut message = match refusal(&pre_hooks, &call, env).await {
        Some(reason) => tool_error(
            id.clone(),
            format!("the call to '{name}' was refused: {reason}"),
        ),
        None => {
            let result = run_tool(id.clone(), name, args, tool, env).await;
            rewrite(&post_hooks, &call, result, env).await
        }
    };
    // Whatever a post-hook made of it, the message is the result of this call.
    message.role = Role::Tool;
    message.id = Some(id);
    stopped.disarm();
    cap_tool_result(fit_images_off_runtime(message).await)
}

/// Why `call` may not run: the reason of the first of `hooks` to deny it. A hook that panics
/// denies it, since it may be the one that would have.
async fn refusal(
    hooks: &[Arc<dyn ToolPreHook>],
    call: &ToolCall,
    env: ToolEnv<'_>,
) -> Option<String> {
    for hook in hooks {
        let verdict = AssertUnwindSafe(async { hook.before(call, env).await });
        match verdict.catch_unwind().await {
            Ok(ToolVerdict::Allow) => {}
            Ok(ToolVerdict::Deny(reason)) => return Some(reason),
            Err(_) => return Some("a hook panicked".to_owned()),
        }
    }
    None
}

/// `result` as each of `hooks` in turn rewrites it. One that panics leaves an error in its place,
/// since it may be the one that would have hidden something.
async fn rewrite(
    hooks: &[Arc<dyn ToolPostHook>],
    call: &ToolCall,
    mut result: Message,
    env: ToolEnv<'_>,
) -> Message {
    for hook in hooks {
        let rewritten = AssertUnwindSafe(async { hook.after(call, result, env).await });
        result = match rewritten.catch_unwind().await {
            Ok(rewritten) => rewritten,
            Err(_) => call.post_hook_failed(),
        };
    }
    result
}

/// Run `tool`, or say why it could not be, before any hook or size limit applies to the result.
async fn run_tool(
    id: String,
    name: String,
    args: Value,
    tool: Option<ToolFunc>,
    env: ToolEnv<'_>,
) -> Message {
    let Some(tool) = tool else {
        return tool_error(id, format!("there is no tool named '{name}'"));
    };

    async fn last<T>(_: Option<T>, item: T) -> Option<T> {
        Some(item)
    }
    let call_id = id.clone();
    let run = async move { tool.call(args, call_id, env).fold(None, last).await };

    let mut message = match AssertUnwindSafe(run).catch_unwind().await {
        Ok(Some(output)) => output.message,
        Ok(None) => return tool_error(id, format!("tool '{name}' produced no output")),
        Err(_) => return tool_error(id, format!("tool '{name}' panicked")),
    };
    message.role = Role::Tool;
    message.id.get_or_insert(id);
    message
}

/// Clamp every part of a tool result, so large payloads (e.g. web pages) don't pile up in
/// the history. A text part is measured in characters and a [`Part::Value`] in those of its
/// JSON; past the limit the middle is cut out, and an oversized value becomes its cut JSON, as
/// a string.
fn cap_tool_result(mut message: Message) -> Message {
    for part in &mut message.contents {
        match part {
            Part::Value { value } if !fits_tool_result(value) => {
                let json = serde_json::to_string(value).unwrap_or_default();
                *value = Value::string(middle_truncate(&json, MAX_TOOL_RESULT_CHARS));
            }
            // A text has no more characters than bytes, so one of no more bytes than the limit is
            // left alone uncounted; `middle_truncate` counts the rest.
            Part::Text { text } if text.len() > MAX_TOOL_RESULT_CHARS => {
                *text = middle_truncate(text, MAX_TOOL_RESULT_CHARS);
            }
            _ => {}
        }
    }
    message
}

/// Whether [`cap_tool_result`] leaves `value`, as a part of a tool result, as it is.
pub(crate) fn fits_tool_result(value: &Value) -> bool {
    serde_json::to_string(value)
        .unwrap_or_default()
        .chars()
        .count()
        <= MAX_TOOL_RESULT_CHARS
}

/// Keep `max_chars` characters of `s`, half from each end, around a note of what was cut.
fn middle_truncate(s: &str, max_chars: usize) -> String {
    let len = s.chars().count();
    if len <= max_chars {
        return s.to_owned();
    }
    let head = max_chars / 2;
    let tail = max_chars - head;
    let head_str: String = s.chars().take(head).collect();
    let tail_str: String = s.chars().skip(len - tail).collect();
    format!(
        "{head_str}\n\n... [{} characters omitted] ...\n\n{tail_str}",
        len - head - tail
    )
}

#[cfg(test)]
mod tests {
    use std::{collections::VecDeque, sync::Mutex as StdMutex};

    use futures::{
        TryStreamExt as _,
        future::BoxFuture,
        stream::{self, BoxStream},
    };

    use super::*;
    use crate::agent::context::IMAGE_PLACEHOLDER;
    use crate::{
        datatype::Bytes,
        message::{Role, TokenUsage},
        model::{BedrockApiModel, GeminiApiModel, LangModelProvider, set_lang_model_provider},
        suppress_panics, to_value,
        tool::{ToolDescBuilder, ToolProvider, set_tool_provider},
        tool_func,
    };

    /// Answers with `outputs` in order, and keeps every history it was given.
    #[derive(Default)]
    struct ScriptedModel {
        outputs: StdMutex<VecDeque<anyhow::Result<MessageOutput>>>,
        seen: StdMutex<Vec<Vec<Message>>>,
    }

    impl ScriptedModel {
        fn next(&self, messages: &[Message]) -> anyhow::Result<MessageOutput> {
            self.seen.lock().unwrap().push(messages.to_vec());
            self.outputs
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err(anyhow::anyhow!("the script has run out")))
        }
    }

    impl InferLangModel for ScriptedModel {
        fn infer(
            &self,
            messages: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
            let output = self.next(messages);
            Box::pin(async move { output })
        }

        fn infer_stream(
            &self,
            messages: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
            let output = self.next(messages).map(MessageDeltaOutput::from);
            Box::pin(stream::once(async move { output }))
        }
    }

    fn answer(text: &str) -> anyhow::Result<MessageOutput> {
        Ok(MessageOutput {
            message: Message::new(Role::Assistant).with_contents([Part::text(text)]),
            finish_reason: FinishReason::Stop {},
            usage: None,
        })
    }

    fn cut(text: &str) -> anyhow::Result<MessageOutput> {
        Ok(MessageOutput {
            message: Message::new(Role::Assistant).with_contents([Part::text(text)]),
            finish_reason: FinishReason::Length {},
            usage: None,
        })
    }

    fn refused() -> anyhow::Result<MessageOutput> {
        Err(RequestRefused {
            status: 400,
            message: "X API request failed with status 400: image too large".into(),
        }
        .into())
    }

    fn calls(calls: &[(&str, &str)]) -> anyhow::Result<MessageOutput> {
        Ok(MessageOutput {
            message: Message::new(Role::Assistant).with_tool_calls(
                calls
                    .iter()
                    .map(|(id, name)| Part::function(*id, *name, to_value!({}))),
            ),
            finish_reason: FinishReason::ToolCall {},
            usage: None,
        })
    }

    /// Registers `script` as the model `name` and returns its spec, with the `echo`,
    /// `shot` (returns an image), `boom` (panics) and `sandbox_only` tools.
    fn scripted(
        name: &str,
        script: impl IntoIterator<Item = anyhow::Result<MessageOutput>>,
    ) -> (Arc<ScriptedModel>, AgentSpec) {
        let model = Arc::new(ScriptedModel {
            outputs: StdMutex::new(script.into_iter().collect()),
            ..Default::default()
        });
        let shared = model.clone();
        set_lang_model_provider(
            name,
            LangModelProvider::custom(move |_, _| Ok(shared.clone())),
        );

        set_tool_provider(
            "echo",
            tool_func!(|_args: Value| -> Value { Value::string("echoed") }),
        );
        set_tool_provider(
            "shot",
            tool_func!(|_args: Value, id: String| -> Message {
                let image = Part::image_embedded("image/png", Bytes::from(vec![0u8; 4])).unwrap();
                Message::new(Role::Tool)
                    .with_contents([Part::text("the page"), image])
                    .with_id(id)
            }),
        );
        set_tool_provider(
            "boom",
            tool_func!(|_args: Value| -> Value {
                if true {
                    panic!("boom");
                }
                Value::Null
            }),
        );
        set_tool_provider(
            "sandbox_only",
            tool_func!(async |_args: Value, _sandbox: &Sandbox| -> Value { Value::Null }),
        );

        let tool = |name: &str| {
            ToolDescBuilder::new(name)
                .parameters(to_value!({"type": "object", "properties": {}}))
                .build()
        };
        let spec = AgentSpec::new(format!("{name}/any"))
            .instruction("Be brief.")
            .tools([
                tool("echo"),
                tool("shot"),
                tool("boom"),
                tool("sandbox_only"),
            ]);
        (model, spec)
    }

    fn user(text: &str) -> Message {
        Message::new(Role::User).with_contents([Part::text(text)])
    }

    fn roles(history: &[Message]) -> Vec<Role> {
        history.iter().map(|m| m.role.clone()).collect()
    }

    fn text_of(message: &Message) -> String {
        message
            .contents
            .iter()
            .filter_map(|p| p.as_text())
            .collect()
    }

    fn images_in(history: &[Message]) -> usize {
        history
            .iter()
            .flat_map(|m| &m.contents)
            .filter(|p| p.is_image())
            .count()
    }

    /// Each tool result of `history` by its call id, as its parts' debug form.
    fn results_by_id(history: &[Message]) -> HashMap<String, String> {
        history
            .iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| (m.id.clone().unwrap(), format!("{:?}", m.contents)))
            .collect()
    }

    /// The built agent has the builder's hooks: the refused tool never starts and its refusal
    /// skips the post-hook, while a call that failed still goes through it.
    #[tokio::test]
    async fn test_a_refused_call_never_runs_and_a_failed_one_reaches_the_post_hook() {
        let ran = Arc::new(StdMutex::new(0));
        let count = ran.clone();
        set_tool_provider(
            "guarded",
            tool_func!(|_args: Value| -> Value {
                *count.lock().unwrap() += 1;
                Value::Null
            }),
        );
        let script = [
            calls(&[("c1", "echo"), ("c2", "guarded"), ("c3", "missing")]),
            answer("done"),
        ];
        let (_model, spec) = scripted("test-agent-hook", script);
        let mut agent = crate::agent::AgentBuilder::new(spec.model)
            .tools(spec.tools)
            .tool(ToolDescBuilder::new("guarded").build())
            .tool_pre_hook(Arc::new(Before(|call: &ToolCall| {
                match call.name.as_str() {
                    "guarded" => ToolVerdict::Deny("not on this task".into()),
                    _ => ToolVerdict::Allow,
                }
            })))
            .tool_post_hook(Arc::new(After(|mut result: Message| {
                result.contents.push(Part::text("[after]"));
                result
            })))
            .build()
            .await
            .unwrap();
        agent.run("go").for_each(|_| async {}).await;

        let results = results_by_id(agent.history());
        assert_eq!(*ran.lock().unwrap(), 0);
        assert!(results["c1"].contains("echoed") && results["c1"].contains("[after]"));
        assert!(results["c2"].contains("refused: not on this task"));
        assert!(!results["c2"].contains("[after]"));
        assert!(results["c3"].contains("no tool named") && results["c3"].contains("[after]"));
    }

    #[tokio::test]
    async fn test_the_hooks_outlive_a_replaced_state() {
        let turn = |id| [calls(&[(id, "echo"), ("shot", "shot")]), answer("done")];
        let script = turn("c1").into_iter().chain(turn("c2"));
        let (_model, spec) = scripted("test-agent-hooks-new-state", script);
        let state = AgentState::new()
            .with_tool_pre_hook(Arc::new(Before(|call: &ToolCall| {
                match call.name.as_str() {
                    "shot" => ToolVerdict::Deny("no".into()),
                    _ => ToolVerdict::Allow,
                }
            })))
            .with_tool_post_hook(Arc::new(After(|m: Message| {
                m.with_contents([Part::text("[after]")])
            })));
        let mut agent = Agent::try_with_state(spec, state).await.unwrap();
        agent.run("go").for_each(|_| async {}).await;
        agent.state = AgentState::new();
        agent.run("go").for_each(|_| async {}).await;

        let results = results_by_id(agent.history());
        assert!(results["c2"].contains("[after]"));
        assert!(results["shot"].contains("refused: no"));
    }

    /// A pre-hook from a closure over the call.
    struct Before<F>(F);

    impl<F: Fn(&ToolCall) -> ToolVerdict + Send + Sync> ToolPreHook for Before<F> {
        fn before(&self, call: &ToolCall, _: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict> {
            Box::pin(std::future::ready((self.0)(call)))
        }
    }

    /// A post-hook from a closure over the result.
    struct After<F>(F);

    impl<F: Fn(Message) -> Message + Send + Sync> ToolPostHook for After<F> {
        fn after(
            &self,
            _: &ToolCall,
            result: Message,
            _: ToolEnv<'_>,
        ) -> BoxFuture<'static, Message> {
            Box::pin(std::future::ready((self.0)(result)))
        }
    }

    /// The results of one turn that calls `echo` as `c1` and `shot` as `c2`, under `state`'s hooks.
    async fn hooked_results(model: &str, state: AgentState) -> HashMap<String, Message> {
        let script = [calls(&[("c1", "echo"), ("c2", "shot")]), answer("done")];
        let (_model, spec) = scripted(model, script);
        let mut agent = Agent::try_with_state(spec, state).await.unwrap();
        let outputs: Vec<_> = agent.run("go").collect().await;
        assert!(outputs.iter().all(Result::is_ok));
        let results = agent.history().iter().filter(|m| m.role == Role::Tool);
        results
            .map(|m| (m.id.clone().unwrap(), m.clone()))
            .collect()
    }

    #[tokio::test]
    async fn test_pre_hooks_run_in_order_until_one_denies() {
        let asked = Arc::new(StdMutex::new(Vec::new()));
        let hook = |name: &'static str, verdict: ToolVerdict| {
            let asked = asked.clone();
            Arc::new(Before(move |call: &ToolCall| {
                asked.lock().unwrap().push((call.id.clone(), name));
                verdict.clone()
            }))
        };
        let state = AgentState::new()
            .with_tool_pre_hook(hook("first", ToolVerdict::Allow))
            .with_tool_pre_hook(hook("second", ToolVerdict::Deny("no".into())))
            .with_tool_pre_hook(hook("third", ToolVerdict::Allow));
        let results = hooked_results("test-agent-pre-hook-order", state).await;

        assert!(text_of(&results["c1"]).ends_with("refused: no"));
        let asked = asked.lock().unwrap();
        let of_c1: Vec<_> = asked.iter().filter(|(id, _)| id == "c1").collect();
        assert_eq!(
            of_c1.iter().map(|(_, name)| *name).collect::<Vec<_>>(),
            ["first", "second"]
        );
    }

    #[tokio::test]
    async fn test_post_hooks_each_rewrite_what_the_last_returned() {
        let mark = |mark: &'static str| {
            Arc::new(After(move |mut result: Message| {
                result.contents.push(Part::text(mark));
                result
            }))
        };
        let state = AgentState::new()
            .with_tool_post_hook(mark("first"))
            .with_tool_post_hook(mark("second"));
        let results = hooked_results("test-agent-post-hook-order", state).await;

        let marks: Vec<_> = results["c1"]
            .contents
            .iter()
            .filter_map(Part::as_text)
            .collect();
        assert_eq!(marks, ["first", "second"]);
    }

    #[tokio::test]
    async fn test_a_rewritten_result_still_answers_its_call_within_the_size_limit() {
        let state = AgentState::new().with_tool_post_hook(Arc::new(After(|_| {
            Message::new(Role::User)
                .with_contents([Part::text("x".repeat(2 * MAX_TOOL_RESULT_CHARS))])
                .with_id("another")
        })));
        let results = hooked_results("test-agent-post-hook-result", state).await;

        assert_eq!(results.len(), 2);
        for id in ["c1", "c2"] {
            assert!(text_of(&results[id]).contains("characters omitted"));
        }
    }

    #[tokio::test]
    async fn test_a_post_hook_reads_a_long_result_whole() {
        const LONG: usize = 2 * MAX_TOOL_RESULT_CHARS;
        set_tool_provider(
            "long",
            tool_func!(|_args: Value| -> Value { Value::string("x".repeat(LONG)) }),
        );
        let script = [calls(&[("c1", "long")]), answer("done")];
        let (_model, spec) = scripted("test-agent-post-hook-whole", script);
        let spec = spec.tool(ToolDescBuilder::new("long").build());
        let read = Arc::new(StdMutex::new(0));
        let seen = read.clone();
        let state = AgentState::new().with_tool_post_hook(Arc::new(After(move |m: Message| {
            let value = m.contents[0].as_value().and_then(|v| v.as_str());
            *seen.lock().unwrap() = value.map_or(0, str::len);
            m
        })));
        let mut agent = Agent::try_with_state(spec, state).await.unwrap();
        agent.run("go").for_each(|_| async {}).await;

        assert_eq!(*read.lock().unwrap(), LONG);
        let kept = &results_by_id(agent.history())["c1"];
        assert_eq!(kept.matches("characters omitted").count(), 1);
    }

    #[tokio::test]
    async fn test_a_pre_hook_that_panics_refuses_the_call() {
        suppress_panics!();
        let state = AgentState::new()
            .with_tool_pre_hook(Arc::new(Before(|_: &ToolCall| -> ToolVerdict { panic!() })));
        let results = hooked_results("test-agent-pre-hook-panic", state).await;

        assert!(text_of(&results["c1"]).ends_with("refused: a hook panicked"));
        assert!(text_of(&results["c2"]).ends_with("refused: a hook panicked"));
    }

    #[tokio::test]
    async fn test_a_post_hook_that_panics_withholds_the_result() {
        suppress_panics!();
        let state =
            AgentState::new().with_tool_post_hook(Arc::new(After(|_| -> Message { panic!() })));
        let results = hooked_results("test-agent-post-hook-panic", state).await;

        let withheld = "error: a hook failed on the result of 'shot', which is withheld";
        assert_eq!(text_of(&results["c2"]), withheld);
        assert_eq!(images_in(&[results["c2"].clone()]), 0);
    }

    /// Lets only the first call of a reply run.
    struct OneAtATime;

    impl ToolPreHook for OneAtATime {
        fn before(&self, call: &ToolCall, env: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict> {
            let ids: Vec<_> = env.calls().iter().map(|c| c.id.as_str()).collect();
            let verdict = match ids.first() == Some(&call.id.as_str()) {
                true => ToolVerdict::Allow,
                false => ToolVerdict::Deny(format!("one of {}", ids.join(" "))),
            };
            Box::pin(std::future::ready(verdict))
        }
    }

    #[tokio::test]
    async fn test_a_hook_is_lent_every_call_of_the_reply() {
        let script = [
            calls(&[("c1", "echo"), ("c2", "shot"), ("c3", "missing")]),
            calls(&[("c4", "echo")]),
            answer("done"),
        ];
        let (_model, spec) = scripted("test-agent-calls-of-reply", script);
        let state = AgentState::new().with_tool_pre_hook(Arc::new(OneAtATime));
        let mut agent = Agent::try_with_state(spec, state).await.unwrap();
        agent.run("go").count().await;

        let results = results_by_id(agent.history());
        for id in ["c1", "c4"] {
            assert!(results[id].contains("echoed"), "{}", results[id]);
        }
        for id in ["c2", "c3"] {
            assert!(results[id].contains("refused: one of c1 c2 c3"));
        }
    }

    /// Refuses a call when the run's context says so.
    struct RefuseByContext;

    impl ToolPreHook for RefuseByContext {
        fn before(&self, _: &ToolCall, env: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict> {
            let verdict = match env.context::<String>() {
                Some(context) if context == "refuse" => ToolVerdict::Deny(context.clone()),
                _ => ToolVerdict::Allow,
            };
            Box::pin(std::future::ready(verdict))
        }
    }

    #[tokio::test]
    async fn test_a_context_reaches_the_tools_and_hooks_of_its_own_turn() {
        set_tool_provider(
            "echo_context",
            ToolProvider::from(ToolFunc::new(|_args, id, env: ToolEnv<'_>| {
                let seen = env.context::<String>().map_or("none", String::as_str);
                let message = Message::new(Role::Tool)
                    .with_contents([Part::text(seen)])
                    .with_id(id);
                stream::once(std::future::ready(tool_output(message))).boxed()
            })),
        );
        let turn = |id| [calls(&[(id, "echo_context")]), answer("done")];
        let script = ["c1", "c2", "c3", "c4"].into_iter().flat_map(turn);
        let (_model, spec) = scripted("test-agent-context", script);
        let spec = spec.tool(ToolDescBuilder::new("echo_context").build());
        let state = AgentState::new().with_tool_pre_hook(Arc::new(RefuseByContext));
        let mut agent = Agent::try_with_state(spec, state).await.unwrap();

        let context = |s: &str| Arc::new(s.to_owned());
        agent.run_with_ctx("go", context("one")).count().await;
        agent
            .run_stream_with_ctx("go", context("two"))
            .count()
            .await;
        agent.run_with_ctx("go", context("refuse")).count().await;
        agent.run("go").count().await;

        let results = agent.history().iter().filter(|m| m.role == Role::Tool);
        assert_eq!(
            results.map(text_of).collect::<Vec<_>>(),
            [
                "one",
                "two",
                "error: the call to 'echo_context' was refused: refuse",
                "none"
            ]
        );
    }

    /// Records the context and the sandbox each hook was lent.
    #[derive(Clone, Default)]
    struct Lent(Arc<StdMutex<Vec<String>>>);

    impl Lent {
        fn record(&self, hook: &str, env: ToolEnv<'_>) {
            let context = env.context::<String>().map_or("none", String::as_str);
            let sandbox = env.sandbox().is_some();
            let lent = format!("{hook}: context {context}, sandbox {sandbox}");
            self.0.lock().unwrap().push(lent);
        }
    }

    impl ToolPreHook for Lent {
        fn before(&self, _: &ToolCall, env: ToolEnv<'_>) -> BoxFuture<'static, ToolVerdict> {
            self.record("pre", env);
            Box::pin(std::future::ready(ToolVerdict::Allow))
        }
    }

    impl ToolPostHook for Lent {
        fn after(
            &self,
            _: &ToolCall,
            result: Message,
            env: ToolEnv<'_>,
        ) -> BoxFuture<'static, Message> {
            self.record("post", env);
            Box::pin(std::future::ready(result))
        }
    }

    #[tokio::test]
    async fn test_both_hooks_are_lent_the_context_and_the_sandbox() {
        let sandbox = crate::test_sandbox().await;
        let script = [calls(&[("c1", "missing")]), answer("done")];
        let (_model, spec) = scripted("test-agent-lent-hooks", script);
        let lent = Lent::default();
        let state = AgentState::new()
            .with_sandbox(sandbox.clone())
            .with_tool_pre_hook(Arc::new(lent.clone()))
            .with_tool_post_hook(Arc::new(lent.clone()));
        let mut agent = Agent::try_with_state(spec, state).await.unwrap();

        let context = Arc::new("one".to_owned());
        agent.run_with_ctx("go", context).count().await;

        assert_eq!(
            *lent.0.lock().unwrap(),
            [
                "pre: context one, sandbox true",
                "post: context one, sandbox true"
            ]
        );
    }

    #[tokio::test]
    async fn test_stopping_a_turn_drops_its_tools_and_cancels_their_env() {
        let (tx, mut started) = tokio::sync::mpsc::unbounded_channel();
        let quick = Arc::new(StdMutex::new(None));
        let kept = quick.clone();
        set_tool_provider(
            "waits",
            ToolProvider::from(ToolFunc::new(move |args, id, env: ToolEnv<'_>| {
                let (tx, kept) = (tx.clone(), kept.clone());
                let cancellation = env.cancellation();
                stream::once(async move {
                    if args.pointer("/quick").is_some() {
                        *kept.lock().unwrap() = Some(cancellation);
                    } else {
                        let dropped = Arc::new(());
                        tx.send((Arc::downgrade(&dropped), cancellation)).unwrap();
                        std::future::pending::<()>().await;
                        drop(dropped);
                    }
                    tool_output(Message::new(Role::Tool).with_id(id))
                })
                .boxed()
            })),
        );
        let quickly = MessageOutput {
            message: Message::new(Role::Assistant).with_tool_calls([Part::function(
                "c1",
                "waits",
                to_value!({ "quick": true }),
            )]),
            ..calls(&[]).unwrap()
        };
        let script = [Ok(quickly), calls(&[("c2", "waits")]), answer("done")];
        let (_model, spec) = scripted("test-agent-stopped", script);
        let spec = spec.tool(ToolDescBuilder::new("waits").build());
        let mut agent = Agent::try_new(spec).await.unwrap();

        let mut turn = agent.run("go").boxed();
        let (dropped, cancellation) = loop {
            tokio::select! {
                _ = turn.next() => {}
                call = started.recv() => break call.unwrap(),
            }
        };
        assert!(dropped.upgrade().is_some() && !cancellation.is_cancelled());
        drop(turn);
        assert!(dropped.upgrade().is_none() && cancellation.is_cancelled());
        let finished = quick.lock().unwrap().take().unwrap();
        assert!(!finished.is_cancelled(), "a call that was over is not told");

        agent.run("go on").count().await;
        let mut results = agent.history().iter().filter(|m| m.role == Role::Tool);
        let told = text_of(results.next_back().unwrap());
        assert!(
            told.starts_with("error: the call was interrupted"),
            "{told}"
        );
    }

    /// A turn hook from a closure over the messages and the context.
    struct Decides<F>(F);

    impl<F> TurnHook for Decides<F>
    where
        F: Fn(&[Message], Option<&(dyn Any + Send + Sync)>) -> anyhow::Result<TurnVerdict>
            + Send
            + Sync,
    {
        fn decide(
            &self,
            messages: &[Message],
            context: Option<&(dyn Any + Send + Sync)>,
        ) -> BoxFuture<'static, anyhow::Result<TurnVerdict>> {
            Box::pin(std::future::ready((self.0)(messages, context)))
        }
    }

    /// Runs one turn with `context`, and gives its error if it failed.
    async fn drive(
        agent: &mut Agent,
        stream: bool,
        context: Arc<dyn Any + Send + Sync>,
    ) -> anyhow::Result<()> {
        match stream {
            false => {
                agent
                    .run_with_ctx("go", context)
                    .try_for_each(async |_| Ok(()))
                    .await
            }
            true => {
                agent
                    .run_stream_with_ctx("go", context)
                    .try_for_each(async |_| Ok(()))
                    .await
            }
        }
    }

    /// The hook is asked after each batch, with the messages of its own turn as the history has them,
    /// and its verdict decides whether the model is asked again.
    #[tokio::test]
    async fn test_a_turn_hook_ends_the_turn_once_every_call_has_its_result() {
        set_tool_provider(
            "slow",
            ToolProvider::from(tool_func!(async |_args: Value| -> Value {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                Value::string("slow is over")
            })),
        );
        type Asked = StdMutex<Vec<Vec<Message>>>;
        for stream in [false, true] {
            let script = [
                answer("before"),
                calls(&[("c1", "echo")]),
                calls(&[("c2", "slow"), ("c3", "echo")]),
                answer("after"),
            ];
            let (model, spec) = scripted(&format!("test-agent-turn-hook-{stream}"), script);
            let mut agent = crate::agent::AgentBuilder::new(spec.model)
                .tools(spec.tools)
                .tool(ToolDescBuilder::new("slow").build())
                .tool_post_hook(Arc::new(After(|mut result: Message| {
                    result.contents.push(Part::text("[after]"));
                    result
                })))
                .turn_hook(Arc::new(Decides(
                    |messages: &[Message], context: Option<&(dyn Any + Send + Sync)>| {
                        let asked = context.unwrap().downcast_ref::<Asked>().unwrap();
                        asked.lock().unwrap().push(messages.to_vec());
                        let results = messages.iter().filter(|m| m.role == Role::Tool);
                        Ok(match results.count() < 3 {
                            true => TurnVerdict::Proceed,
                            false => TurnVerdict::End,
                        })
                    },
                )))
                .build()
                .await
                .unwrap();
            let asked = Arc::new(Asked::default());

            // A reply without calls asks no hook.
            drive(&mut agent, stream, asked.clone()).await.unwrap();
            assert!(asked.lock().unwrap().is_empty());
            let start = agent.history().len();

            drive(&mut agent, stream, asked.clone()).await.unwrap();
            assert_eq!(model.seen.lock().unwrap().len(), 3);
            let ids = |messages: &[Message]| -> Vec<_> {
                messages
                    .iter()
                    .map(|m| (m.role.clone(), m.id.clone()))
                    .collect()
            };
            let turn = &agent.history()[start..];
            {
                let asked = asked.lock().unwrap();
                let lens: Vec<_> = asked.iter().map(Vec::len).collect();
                assert_eq!(lens, [3, 6]);
                for messages in asked.iter() {
                    assert_eq!(ids(messages), ids(&turn[..messages.len()]));
                }
                let slow = asked[1]
                    .iter()
                    .find(|m| m.id.as_deref() == Some("c2"))
                    .unwrap();
                assert_eq!(slow.contents[0], Part::value(Value::string("slow is over")));
                assert_eq!(text_of(slow), "[after]");
            }

            // The next turn continues from the results.
            drive(&mut agent, stream, asked.clone()).await.unwrap();
            assert_eq!(text_of(agent.history().last().unwrap()), "after");
        }
    }

    #[tokio::test]
    async fn test_the_first_turn_hook_to_end_the_turn_or_fail_is_the_last_asked() {
        suppress_panics!();
        type Say = fn() -> anyhow::Result<TurnVerdict>;
        let cases: [(&str, Say, Option<&str>); 3] = [
            ("end", || Ok(TurnVerdict::End), None),
            (
                "fail",
                || anyhow::bail!("no budget"),
                Some("a turn hook failed: no budget"),
            ),
            ("panic", || panic!("boom"), Some("a turn hook panicked")),
        ];
        for (case, say, error) in cases {
            let script = [calls(&[("c1", "echo")]), answer("after")];
            let (model, spec) = scripted(&format!("test-agent-turn-hooks-{case}"), script);
            let asked = Arc::new(StdMutex::new(Vec::new()));
            let hook = |name: &'static str, say: Say| {
                let asked = asked.clone();
                Arc::new(Decides(
                    move |_: &[Message], _: Option<&(dyn Any + Send + Sync)>| {
                        asked.lock().unwrap().push(name);
                        say()
                    },
                ))
            };
            let state = AgentState::new()
                .with_turn_hook(hook("first", || Ok(TurnVerdict::Proceed)))
                .with_turn_hook(hook("second", say))
                .with_turn_hook(hook("third", || Ok(TurnVerdict::Proceed)));
            let mut agent = Agent::try_with_state(spec, state).await.unwrap();

            let ended = drive(&mut agent, false, Arc::new(())).await;
            assert_eq!(
                ended.err().map(|e| format!("{e:#}")).as_deref(),
                error,
                "{case}"
            );
            assert_eq!(*asked.lock().unwrap(), ["first", "second"], "{case}");
            assert_eq!(model.seen.lock().unwrap().len(), 1, "{case}");
            assert_eq!(agent.history().last().unwrap().role, Role::Tool, "{case}");
        }
    }

    #[tokio::test]
    async fn test_a_string_query_is_a_user_message() {
        let (model, spec) = scripted("test-agent-string-turns", [answer("one"), answer("two")]);
        let mut agent = Agent::try_new(spec).await.unwrap();
        agent
            .run("borrowed")
            .for_each(|result| async {
                result.unwrap();
            })
            .await;
        agent
            .run_stream(String::from("owned"))
            .for_each(|result| async {
                result.unwrap();
            })
            .await;

        let seen = model.seen.lock().unwrap();
        for (request, expected) in seen.iter().zip(["borrowed", "owned"]) {
            let message = request.last().unwrap();
            assert_eq!(message.role, Role::User);
            assert_eq!(message.contents.len(), 1);
            assert_eq!(message.contents[0].as_text(), Some(expected));
        }
        assert_eq!(seen.len(), 2);
    }

    #[tokio::test]
    async fn test_run_calls_tools_until_the_model_answers() {
        let name = "test-agent-run";
        let (model, spec) = scripted(name, [calls(&[("c1", "echo")]), answer("done")]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        let outputs: Vec<_> = agent.run(user("hi")).map(Result::unwrap).collect().await;
        assert_eq!(
            roles(
                &outputs
                    .iter()
                    .map(|o| o.message.clone())
                    .collect::<Vec<_>>()
            ),
            [Role::Assistant, Role::Tool, Role::Assistant]
        );
        assert_eq!(outputs[1].message.id.as_deref(), Some("c1"));
        assert_eq!(
            roles(agent.history()),
            [
                Role::System,
                Role::User,
                Role::Assistant,
                Role::Tool,
                Role::Assistant
            ]
        );
        assert_eq!(text_of(&agent.history()[0]), "Be brief.");
        // The second call sees the tool result.
        assert_eq!(model.seen.lock().unwrap()[1].len(), 4);
    }

    #[tokio::test]
    async fn test_run_stream_matches_run() {
        let name = "test-agent-run-stream";
        let (_, spec) = scripted(name, [calls(&[("c1", "echo")]), answer("done")]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        let deltas: Vec<_> = agent
            .run_stream(user("hi"))
            .map(Result::unwrap)
            .collect()
            .await;
        assert_eq!(deltas.len(), 3);
        assert_eq!(
            roles(agent.history()),
            [
                Role::System,
                Role::User,
                Role::Assistant,
                Role::Tool,
                Role::Assistant
            ]
        );
        assert_eq!(text_of(agent.history().last().unwrap()), "done");
    }

    #[tokio::test]
    async fn test_every_call_gets_one_result_whatever_goes_wrong() {
        suppress_panics!();
        let name = "test-agent-tool-errors";
        let (_, spec) = scripted(
            name,
            [
                calls(&[
                    ("c1", "echo"),
                    ("c2", "boom"),
                    ("c3", "missing"),
                    ("c4", "sandbox_only"),
                ]),
                answer("done"),
            ],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        agent.run(user("hi")).for_each(|_| async {}).await;

        let results: HashMap<_, _> = agent
            .history()
            .iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| (m.id.clone().unwrap(), m.clone()))
            .collect();
        assert_eq!(results.len(), 4);
        assert_eq!(text_of(&results["c2"]), "error: tool 'boom' panicked");
        assert_eq!(
            text_of(&results["c3"]),
            "error: there is no tool named 'missing'"
        );
        assert!(text_of(&results["c4"]).starts_with("error: this tool needs a sandbox"));
        assert_eq!(text_of(agent.history().last().unwrap()), "done");
    }

    #[test]
    fn test_only_a_refusal_naming_an_image_is_mended() {
        let diagnose = |message: &str| {
            Refused::diagnose(&RequestRefused {
                status: 400,
                message: message.into(),
            })
        };
        assert_eq!(
            diagnose("messages.1.content.16.image.source.base64.data: dimensions exceed"),
            Some(Refused::LastImages)
        );
        assert_eq!(
            diagnose("Image exceeds 5 MB maximum"),
            Some(Refused::LastImages)
        );
        assert_eq!(
            diagnose("prompt is too long: 300024 tokens > 200000 maximum"),
            None
        );
        assert_eq!(diagnose("API key not valid"), None);
    }

    /// Neither model reaches its API: each refuses the image while building the request.
    #[tokio::test]
    async fn test_an_image_a_backend_does_not_take_is_mended() {
        let gemini = GeminiApiModel::new("any", "key");
        let bedrock = BedrockApiModel::new("any", "key", "us-east-1");
        let models: [(&dyn InferLangModel, &str); 5] = [
            (&gemini, "https://example.com/a.png"),
            (&gemini, "data:image/png;base64"),
            (&gemini, "data:application/octet-stream,AQID"),
            (&bedrock, "https://example.com/a.png"),
            (&bedrock, "data:image/png;base64,AQID"),
        ];
        for (model, url) in models {
            let mut history = vec![
                user("hi"),
                calls(&[("c1", "shot")]).unwrap().message,
                Message::new(Role::Tool)
                    .with_contents([Part::text("the page"), Part::image_url(url.into()).unwrap()])
                    .with_id("c1"),
            ];
            let error = model
                .infer(&history, &[], &LangModelOptions::default())
                .await
                .unwrap_err();
            assert!(mend_refusal(&mut history, &error).is_some(), "{error}");
            assert_eq!(images_in(&history), 0);
            assert!(text_of(&history[2]).contains(url));
        }
    }

    #[tokio::test]
    async fn test_a_refused_image_goes_back_to_the_model_as_an_error() {
        let name = "test-agent-refused-image";
        let (model, spec) = scripted(
            name,
            [
                calls(&[("c1", "echo"), ("c2", "shot")]),
                refused(),
                answer("done"),
            ],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();

        let outputs: Vec<_> = agent.run(user("hi")).collect().await;
        assert!(outputs.iter().all(Result::is_ok));
        assert_eq!(text_of(agent.history().last().unwrap()), "done");
        let results: HashMap<_, _> = agent
            .history()
            .iter()
            .filter(|m| m.role == Role::Tool)
            .map(|m| (m.id.clone().unwrap(), m.clone()))
            .collect();
        // Only the image is replaced; the text beside it and the other result stay.
        assert!(matches!(&results["c1"].contents[..], [Part::Value { .. }]));
        assert!(matches!(
            &results["c2"].contents[..],
            [Part::Text { .. }, Part::Text { .. }]
        ));
        assert_eq!(results["c2"].contents[0].as_text(), Some("the page"));
        assert!(text_of(&results["c2"]).contains("image too large"));
        // The request after the refusal carried the replaced result.
        let seen = model.seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(text_of(seen[2].last().unwrap()).contains("image too large"));
    }

    #[tokio::test]
    async fn test_a_second_refusal_ends_the_turn_with_the_results_as_they_were() {
        let name = "test-agent-refused-twice";
        let (_, spec) = scripted(name, [calls(&[("c1", "shot")]), refused(), refused()]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        let outputs: Vec<_> = agent.run(user("hi")).collect().await;
        assert!(outputs.last().unwrap().is_err());
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::Assistant, Role::Tool]
        );
        assert!(matches!(
            &agent.history()[3].contents[..],
            [Part::Text { .. }, Part::Image { .. }]
        ));
    }

    /// The results a turn hook ended a turn with reach the model only with the next query.
    #[tokio::test]
    async fn test_an_image_refused_after_its_turn_ended_goes_back_as_an_error() {
        for stream in [false, true] {
            let script = [
                calls(&[("c1", "shot")]),
                refused(),
                refused(),
                refused(),
                answer("done"),
            ];
            let (model, spec) = scripted(&format!("test-agent-refused-ended-{stream}"), script);
            let mut agent = crate::agent::AgentBuilder::new(spec.model)
                .tools(spec.tools)
                .turn_hook(Arc::new(Decides(
                    |_: &[Message], _: Option<&(dyn Any + Send + Sync)>| Ok(TurnVerdict::End),
                )))
                .build()
                .await
                .unwrap();
            drive(&mut agent, stream, Arc::new(())).await.unwrap();
            let ended = roles(agent.history());

            // Refused without the image too: the image and the history are as they were.
            assert!(drive(&mut agent, stream, Arc::new(())).await.is_err());
            assert_eq!(roles(agent.history()), ended);
            assert_eq!(images_in(agent.history()), 1);

            drive(&mut agent, stream, Arc::new(())).await.unwrap();
            assert_eq!(model.seen.lock().unwrap().len(), 5);
            assert_eq!(images_in(agent.history()), 0);
            assert_eq!(text_of(agent.history().last().unwrap()), "done");
        }
    }

    /// An image of the query's own stays when the one in the results before it is replaced.
    #[tokio::test]
    async fn test_a_refused_result_after_its_turn_ended_leaves_the_query_image() {
        let script = [calls(&[("c1", "shot")]), refused(), answer("done")];
        let (model, spec) = scripted("test-agent-refused-ended-query-image", script);
        let state = AgentState::new().with_turn_hook(Arc::new(Decides(
            |_: &[Message], _: Option<&(dyn Any + Send + Sync)>| Ok(TurnVerdict::End),
        )));
        let mut agent = Agent::try_with_state(spec, state).await.unwrap();
        drive(&mut agent, false, Arc::new(())).await.unwrap();

        let image = Part::image_embedded("image/png", Bytes::from(vec![0u8; 4])).unwrap();
        let query = user("compare").with_contents([Part::text("compare"), image.clone()]);
        agent
            .run(query)
            .try_for_each(async |_| Ok(()))
            .await
            .unwrap();
        let seen = model.seen.lock().unwrap();
        assert_eq!(images_in(&seen[1]), 2);
        assert_eq!(images_in(&seen[2]), 1);
        assert_eq!(seen[2].last().unwrap().contents.last(), Some(&image));
    }

    #[tokio::test]
    async fn test_a_refused_image_outside_the_last_batch_keeps_the_results() {
        let name = "test-agent-refused-elsewhere";
        let (model, spec) = scripted(name, [calls(&[("c1", "echo")]), refused()]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        let outputs: Vec<_> = agent.run(user("hi")).collect().await;
        assert!(outputs.last().unwrap().is_err());
        assert_eq!(model.seen.lock().unwrap().len(), 2);
        assert!(matches!(
            &agent.history()[3].contents[..],
            [Part::Value { .. }]
        ));
    }

    #[tokio::test]
    async fn test_any_other_failure_after_tools_keeps_their_results() {
        let name = "test-agent-failed-after-tools";
        let (_, spec) = scripted(
            name,
            [calls(&[("c1", "echo")]), Err(anyhow::anyhow!("down"))],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();

        let outputs: Vec<_> = agent.run(user("hi")).collect().await;
        assert!(outputs.last().unwrap().is_err());
        assert!(matches!(
            &agent.history()[3].contents[..],
            [Part::Value { .. }]
        ));
    }

    #[tokio::test]
    async fn test_run_stream_hands_a_refused_image_back_too() {
        let name = "test-agent-refused-image-stream";
        let (_, spec) = scripted(name, [calls(&[("c1", "shot")]), refused(), answer("done")]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        assert_eq!(text_of(agent.history().last().unwrap()), "done");
        assert!(text_of(&agent.history()[3]).contains("refused"));
    }

    #[tokio::test]
    async fn test_a_cut_off_reply_ends_the_turn_with_an_error() {
        let name = "test-agent-cut-off";
        let (_, spec) = scripted(name, [cut("half"), answer("rest")]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        let outputs: Vec<_> = agent.run(user("hi")).collect().await;
        assert_eq!(outputs.len(), 2);
        assert_eq!(text_of(&outputs[0].as_ref().unwrap().message), "half");
        assert!(
            outputs[1]
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("cut off")
        );
        // The cut reply stays, so the next query can ask for the rest.
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::Assistant]
        );

        let deltas: Vec<_> = agent.run_stream(user("go on")).collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        assert_eq!(text_of(agent.history().last().unwrap()), "rest");
    }

    fn empty(finish_reason: FinishReason) -> anyhow::Result<MessageOutput> {
        Ok(MessageOutput {
            message: Message::new(Role::Assistant),
            finish_reason,
            usage: None,
        })
    }

    /// A reply with nothing in it, as when a refusal or the output limit cuts the model off
    /// inside its only tool call, stays out of the history, and so does the query it answered.
    #[tokio::test]
    async fn test_an_empty_reply_is_left_out_of_the_history() {
        let refusal = FinishReason::Refusal {
            reason: "refusal".into(),
        };
        let (_, spec) = scripted("test-agent-empty-refusal", [empty(refusal.clone())]);
        let mut agent = Agent::try_new(spec).await.unwrap();
        let outputs: Vec<_> = agent.run(user("hi")).collect().await;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].as_ref().unwrap().finish_reason, refusal);
        assert_eq!(roles(agent.history()), [Role::System]);

        let (_, spec) = scripted("test-agent-empty-cut-off", [empty(FinishReason::Length {})]);
        let mut agent = Agent::try_new(spec).await.unwrap();
        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.last().unwrap().is_err());
        assert_eq!(roles(agent.history()), [Role::System]);
    }

    /// An empty reply after tool results leaves the turn's earlier messages in place.
    #[tokio::test]
    async fn test_an_empty_reply_after_tool_results_keeps_the_turn() {
        let refusal = FinishReason::Refusal {
            reason: "refusal".into(),
        };
        let (_, spec) = scripted(
            "test-agent-empty-after-tools",
            [calls(&[("c1", "echo")]), empty(refusal)],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::Assistant, Role::Tool]
        );
    }

    /// A reply that holds only thinking is kept, whether the thinking text came back or only
    /// its signature did.
    #[tokio::test]
    async fn test_a_reply_with_only_thinking_is_kept() {
        let refusal = FinishReason::Refusal {
            reason: "refusal".into(),
        };
        let replies = [
            (
                "test-agent-thinking-only",
                Message::new(Role::Assistant).with_thinking("hmm"),
            ),
            (
                "test-agent-signed-thinking-only",
                Message::new(Role::Assistant).with_signatured_thinking("", "sig"),
            ),
        ];
        for (name, message) in replies {
            let output = MessageOutput {
                message,
                finish_reason: refusal.clone(),
                usage: None,
            };
            let (_, spec) = scripted(name, [Ok(output)]);
            let mut agent = Agent::try_new(spec).await.unwrap();
            let outputs: Vec<_> = agent.run(user("hi")).collect().await;
            assert!(outputs.iter().all(Result::is_ok), "{name}");
            assert_eq!(
                roles(agent.history()),
                [Role::System, Role::User, Role::Assistant],
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn test_run_stream_ends_a_cut_off_reply_with_an_error() {
        let name = "test-agent-cut-off-stream";
        let (_, spec) = scripted(name, [cut("half")]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.last().unwrap().is_err());
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::Assistant]
        );
    }

    #[tokio::test]
    async fn test_a_failed_turn_takes_its_query_back() {
        let name = "test-agent-rollback";
        let (_, spec) = scripted(name, [Err(anyhow::anyhow!("down")), answer("up")]);
        let mut agent = Agent::try_new(spec).await.unwrap();

        assert!(agent.run(user("first")).next().await.unwrap().is_err());
        assert_eq!(roles(agent.history()), [Role::System]);

        let outputs: Vec<_> = agent.run_stream(user("second")).collect().await;
        assert!(outputs.iter().all(Result::is_ok));
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::Assistant]
        );
    }

    #[tokio::test]
    async fn test_a_given_system_message_is_kept() {
        let name = "test-agent-system";
        let (_, spec) = scripted(name, []);
        let state = AgentState::new()
            .with_history([Message::new(Role::System).with_contents([Part::text("Mine.")])]);
        let agent = Agent::try_with_state(spec, state).await.unwrap();
        assert_eq!(agent.history().len(), 1);
        assert_eq!(text_of(&agent.history()[0]), "Mine.");
    }

    #[tokio::test]
    async fn test_a_missing_tool_fails_construction() {
        let name = "test-agent-missing-tool";
        let (_, spec) = scripted(name, []);
        let spec = spec.tool(ToolDescBuilder::new("nowhere").build());
        assert!(Agent::try_new(spec).await.is_err());
    }

    #[tokio::test]
    async fn test_a_failing_tool_factory_fails_construction() {
        let name = "test-agent-failing-factory";
        let (_, spec) = scripted(name, []);
        set_tool_provider(
            "refusing",
            ToolProvider::function(|_| Err(anyhow::anyhow!("not today"))),
        );
        let spec = spec.tool(ToolDescBuilder::new("refusing").build());
        let err = Agent::try_new(spec).await.err().unwrap();
        assert!(err.to_string().contains("not today"), "{err}");
    }

    /// `output` as having read `input_tokens`.
    fn with_input(
        output: anyhow::Result<MessageOutput>,
        input_tokens: u64,
    ) -> anyhow::Result<MessageOutput> {
        output.map(|output| MessageOutput {
            usage: Some(TokenUsage {
                input_tokens,
                ..TokenUsage::default()
            }),
            ..output
        })
    }

    #[tokio::test]
    async fn test_context_manager_truncates_once_input_grows_past_its_limit() {
        let name = "test-agent-context";
        let (model, spec) = scripted(
            name,
            [
                with_input(calls(&[("c1", "echo")]), 10),
                with_input(answer("one"), 200),
                with_input(answer("two"), 10),
            ],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        agent.set_context_manager(Some(ContextManager {
            max_input_tokens: 100,
            preserve_recent_turns: 1,
            ..Default::default()
        }));

        agent.run(user("first")).for_each(|_| async {}).await;
        // The last call read 200 tokens, so the next turn's first call cuts the old result.
        agent.run(user("second")).for_each(|_| async {}).await;

        let seen = model.seen.lock().unwrap();
        let result = seen[2].iter().find(|m| m.role == Role::Tool).unwrap();
        assert_eq!(text_of(result), "[context truncated]");
        assert_eq!(result.id.as_deref(), Some("c1"));
        // Under the limit before that, so the second call saw the result whole.
        let result = seen[1].iter().find(|m| m.role == Role::Tool).unwrap();
        assert_ne!(text_of(result), "[context truncated]");
    }

    #[tokio::test]
    async fn test_a_token_limit_of_zero_truncates_nothing() {
        let name = "test-agent-context-off";
        let (model, spec) = scripted(
            name,
            [
                with_input(calls(&[("c1", "echo")]), 10),
                with_input(answer("one"), 200),
                with_input(answer("two"), 10),
            ],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        agent.set_context_manager(Some(ContextManager {
            max_input_tokens: 0,
            preserve_recent_turns: 1,
            ..Default::default()
        }));

        agent.run(user("first")).for_each(|_| async {}).await;
        agent.run(user("second")).for_each(|_| async {}).await;

        let seen = model.seen.lock().unwrap();
        let result = seen[2].iter().find(|m| m.role == Role::Tool).unwrap();
        assert_ne!(text_of(result), "[context truncated]");
    }

    /// A call past the limit in the middle of a turn leaves the history as it is for the rest
    /// of that turn, under `run` and `run_stream` alike, and the next turn begins truncated.
    /// The turn just begun is kept, so `preserve_recent_turns` at `0` does what `1` does.
    #[tokio::test]
    async fn test_truncation_waits_for_the_next_turn() {
        for (stream, preserve) in [(false, 1), (true, 1), (false, 0), (true, 0)] {
            let name = format!("test-agent-context-mid-turn-{stream}-{preserve}");
            let (model, spec) = scripted(
                &name,
                [
                    with_input(calls(&[("c1", "echo")]), 10),
                    with_input(answer("one"), 10),
                    // The second turn's first call reads past the limit.
                    with_input(calls(&[("c2", "echo")]), 200),
                    with_input(answer("two"), 210),
                    with_input(answer("three"), 10),
                ],
            );
            let mut agent = Agent::try_new(spec).await.unwrap();
            agent.set_context_manager(Some(ContextManager {
                max_input_tokens: 100,
                preserve_recent_turns: preserve,
                ..Default::default()
            }));
            for query in ["first", "second", "third"] {
                if stream {
                    agent.run_stream(user(query)).for_each(|_| async {}).await;
                } else {
                    agent.run(user(query)).for_each(|_| async {}).await;
                }
            }

            let seen = model.seen.lock().unwrap();
            // Whether each tool result a request carries was truncated.
            let cut = |request: &[Message]| -> Vec<bool> {
                request
                    .iter()
                    .filter(|m| m.role == Role::Tool)
                    .map(|m| text_of(m) == "[context truncated]")
                    .collect()
            };
            // seen[3] is the second turn's second request, and seen[4] the third turn's first.
            let row = format!("stream: {stream}, preserve: {preserve}");
            assert_eq!(cut(&seen[3]), [false, false], "{row}");
            assert_eq!(cut(&seen[4]), [true, true], "{row}");
        }
    }

    #[tokio::test]
    async fn test_context_manager_replaces_old_images_at_the_start_of_a_turn() {
        let name = "test-agent-images";
        let (model, spec) = scripted(
            name,
            [
                calls(&[("c1", "shot")]),
                calls(&[("c2", "shot")]),
                calls(&[("c3", "shot")]),
                answer("one"),
                answer("two"),
            ],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        agent.set_context_manager(Some(ContextManager {
            max_images: 2,
            preserve_recent_images: 1,
            ..Default::default()
        }));

        agent.run(user("first")).for_each(|_| async {}).await;
        // Within a turn every screenshot stays, over the cap or not.
        assert_eq!(images_in(&model.seen.lock().unwrap()[3]), 3);
        assert_eq!(images_in(agent.history()), 3);

        agent.run(user("second")).for_each(|_| async {}).await;
        // The turn starts by replacing the oldest, down to those preserved.
        let seen = model.seen.lock().unwrap();
        assert_eq!(images_in(&seen[4]), 1);
        let results: Vec<_> = seen[4].iter().filter(|m| m.role == Role::Tool).collect();
        assert_eq!(text_of(results[0]), format!("the page{IMAGE_PLACEHOLDER}"));
        assert_eq!(text_of(results[1]), format!("the page{IMAGE_PLACEHOLDER}"));
        assert!(results[2].contents[1].is_image());
    }

    #[tokio::test]
    async fn test_images_are_capped_at_the_default_without_a_context_manager() {
        let name = "test-agent-images-default";
        let default = ContextManager::default();
        let shots: Vec<_> = (0..=default.max_images)
            .map(|n| calls(&[(&format!("c{n}"), "shot")]))
            .collect();
        let (model, spec) = scripted(
            name,
            shots.into_iter().chain([answer("one"), answer("two")]),
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        assert!(agent.context_manager().is_none());

        agent.run(user("first")).for_each(|_| async {}).await;
        agent.run(user("second")).for_each(|_| async {}).await;

        let seen = model.seen.lock().unwrap();
        assert_eq!(
            images_in(seen.last().unwrap()),
            default.preserve_recent_images
        );
    }

    /// Images a person attaches are not capped, so a query keeps its own however many came
    /// before.
    #[tokio::test]
    async fn test_the_query_keeps_its_images() {
        let name = "test-agent-query-images";
        let (model, spec) = scripted(
            name,
            [
                calls(&[("c1", "shot")]),
                calls(&[("c2", "shot")]),
                answer("one"),
                answer("two"),
            ],
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        agent.set_context_manager(Some(ContextManager {
            max_images: 1,
            preserve_recent_images: 0,
            ..Default::default()
        }));
        let query = |text: &str| {
            let image = Part::image_embedded("image/png", Bytes::from(vec![0u8; 4])).unwrap();
            Message::new(Role::User).with_contents([Part::text(text), image.clone(), image])
        };

        agent.run(query("first")).for_each(|_| async {}).await;
        agent.run(query("second")).for_each(|_| async {}).await;

        let seen = model.seen.lock().unwrap();
        let request = seen.last().unwrap();
        // Both screenshots go; the person's four stay.
        assert_eq!(images_in(request), 4);
        assert!(
            request.last().unwrap().contents[1..]
                .iter()
                .all(Part::is_image)
        );
    }

    /// An image past the edge is fitted on both ways into the history: in the query and in a
    /// tool result.
    #[tokio::test]
    async fn test_an_image_past_the_edge_is_fitted_on_its_way_in() {
        fn big_png() -> Part {
            let mut out = Vec::new();
            image::DynamicImage::ImageRgb8(image::RgbImage::new(3000, 10))
                .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .unwrap();
            Part::image_embedded("image/png", Bytes::from(out)).unwrap()
        }
        fn width(part: &Part) -> u32 {
            let Part::Image {
                image: crate::message::PartImage::Embedded { data, .. },
            } = part
            else {
                panic!("not an embedded image");
            };
            image::load_from_memory(data.as_ref()).unwrap().width()
        }

        let name = "test-agent-fit";
        let (model, spec) = scripted(name, [calls(&[("c1", "big_shot")]), answer("one")]);
        set_tool_provider(
            "big_shot",
            tool_func!(|_args: Value, id: String| -> Message {
                Message::new(Role::Tool)
                    .with_contents([big_png()])
                    .with_id(id)
            }),
        );
        let spec = spec.tool(
            ToolDescBuilder::new("big_shot")
                .parameters(to_value!({"type": "object", "properties": {}}))
                .build(),
        );
        let mut agent = Agent::try_new(spec).await.unwrap();
        let query = Message::new(Role::User).with_contents([Part::text("look"), big_png()]);
        agent.run(query).for_each(|_| async {}).await;

        let seen = model.seen.lock().unwrap();
        let widths: Vec<u32> = seen
            .last()
            .unwrap()
            .iter()
            .flat_map(|m| &m.contents)
            .filter(|p| p.is_image())
            .map(width)
            .collect();
        assert_eq!(widths, [2576, 2576]);
    }

    /// A turn that fails before its first reply takes its query back out but leaves the
    /// images replaced, even once truncation has reshaped the results they were in: a retry
    /// caps the same images again.
    #[tokio::test]
    async fn test_a_failed_turn_leaves_the_images_replaced() {
        for streamed in [false, true] {
            let name = format!("test-agent-images-failed-{streamed}");
            let (_, spec) = scripted(
                &name,
                [
                    calls(&[("c1", "shot")]),
                    calls(&[("c2", "shot")]),
                    with_input(answer("one"), 200),
                    Err(anyhow::anyhow!("overloaded")),
                ],
            );
            let mut agent = Agent::try_new(spec).await.unwrap();
            agent.set_context_manager(Some(ContextManager {
                max_input_tokens: 100,
                preserve_recent_turns: 1,
                max_images: 1,
                preserve_recent_images: 0,
            }));

            agent.run(user("first")).for_each(|_| async {}).await;
            let turns = agent.history().len();
            let failed = if streamed {
                let outputs: Vec<_> = agent.run_stream(user("second")).collect().await;
                outputs.last().unwrap().is_err()
            } else {
                let outputs: Vec<_> = agent.run(user("second")).collect().await;
                outputs.last().unwrap().is_err()
            };

            assert!(failed, "streamed: {streamed}");
            assert_eq!(agent.history().len(), turns, "streamed: {streamed}");
            assert_eq!(images_in(agent.history()), 0, "streamed: {streamed}");
        }
    }

    /// A part is cut only when it has more characters than the limit, a value counted in those
    /// of its JSON. Hangul takes three bytes a character and counts as one.
    #[test]
    fn test_cap_tool_result_changes_only_a_part_over_the_limit() {
        let max = MAX_TOOL_RESULT_CHARS;
        // A string's JSON is the string between two quotes.
        for (row, part, kept) in [
            (
                "a, max - 2",
                Part::value(Value::string("a".repeat(max - 2))),
                true,
            ),
            (
                "a, max - 1",
                Part::value(Value::string("a".repeat(max - 1))),
                false,
            ),
            (
                "가, max - 2",
                Part::value(Value::string("가".repeat(max - 2))),
                true,
            ),
            (
                "가, max - 1",
                Part::value(Value::string("가".repeat(max - 1))),
                false,
            ),
            (
                "object",
                Part::value(to_value!({"text": "가".repeat(12_000)})),
                true,
            ),
            ("text, max", Part::text("가".repeat(max)), true),
            ("text, max + 1", Part::text("가".repeat(max + 1)), false),
        ] {
            if let Part::Value { value } = &part {
                assert_eq!(fits_tool_result(value), kept, "{row}");
            }
            let capped = cap_tool_result(Message::new(Role::Tool).with_contents([part.clone()]));
            assert_eq!(capped.contents[0] == part, kept, "{row}");
            if !kept {
                // Each cut row is one character over, so the cut keeps the limit's worth around
                // a note of that one.
                let note = "\n\n... [1 characters omitted] ...\n\n";
                let cut = match &capped.contents[0] {
                    Part::Value { value } => value.as_str().unwrap(),
                    other => other.as_text().unwrap(),
                };
                assert!(cut.contains(note), "{row}");
                assert_eq!(cut.chars().count(), max + note.chars().count(), "{row}");
            }
        }
    }

    #[test]
    fn test_middle_truncate_keeps_both_ends() {
        let cut = middle_truncate(&"a".repeat(10), 4);
        assert!(cut.starts_with("aa\n\n... [6 characters omitted]"), "{cut}");
        assert_eq!(middle_truncate("short", 10), "short");
    }

    /// A memory adds the `memory` tool and, last in the system message, its notes as they
    /// were when the agent was made; its folders are made then, and the file by the first note.
    #[tokio::test]
    async fn test_a_memory_adds_its_tool_and_section() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("agent1/agent2");
        let path = folder.join("MEMORY.md");
        let (_, spec) = scripted(
            "test-agent-memory-file",
            [
                Ok(MessageOutput {
                    message: Message::new(Role::Assistant).with_tool_calls([Part::function(
                        "c1",
                        "memory",
                        to_value!({"operations": [{"action": "add", "content": "Name is Minsu"}]}),
                    )]),
                    finish_reason: FinishReason::ToolCall {},
                    usage: None,
                }),
                answer("Noted."),
            ],
        );
        let mut agent = Agent::try_with_state(spec.clone().memory(&*folder), AgentState::new())
            .await
            .unwrap();
        assert!(folder.is_dir() && !path.exists());
        let system = text_of(&agent.history()[0]);
        assert!(system.starts_with("Be brief.\n\n# Memory\n"), "{system}");
        assert!(system.ends_with("[0/3000 chars]\n(empty)"), "{system}");
        assert!(agent.tool_descs.iter().any(|d| d.name == "memory"));

        let outputs: Vec<_> = agent.run(user("I'm Minsu")).collect().await;
        assert!(outputs.iter().all(Result::is_ok));
        let day = super::super::memory::today();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!("[{day}] Name is Minsu\n")
        );
        assert!(
            text_of(&agent.history()[0]).ends_with("(empty)"),
            "unchanged this session"
        );

        let (_, spec) = scripted("test-agent-memory-file-next", []);
        let agent = Agent::try_with_state(spec.memory(&*folder), AgentState::new())
            .await
            .unwrap();
        let system = text_of(&agent.history()[0]);
        assert!(
            system.ends_with(&format!("[26/3000 chars]\n[{day}] Name is Minsu")),
            "{system}"
        );
    }

    /// A memory whose folder cannot be made fails the agent.
    #[tokio::test]
    async fn test_a_memory_that_cannot_be_kept_fails_the_agent() {
        let dir = tempfile::tempdir().unwrap();
        let blocked = dir.path().join("a-file");
        std::fs::write(&blocked, "").unwrap();
        let (_, spec) = scripted("test-agent-memory-file-blocked", []);
        assert!(
            Agent::try_with_state(spec.memory(&*blocked), AgentState::new())
                .await
                .is_err()
        );
    }

    /// A `memory` tool of the spec's own, beside a memory, fails the agent rather than one
    /// replacing the other, before the memory's folder is made.
    #[tokio::test]
    async fn test_a_memory_beside_a_memory_tool_fails_the_agent() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("agent1");
        let (_, spec) = scripted("test-agent-memory-twice", []);
        let spec = spec
            .tool(ToolDescBuilder::new("memory").build())
            .memory(&*folder);
        let e = Agent::try_with_state(spec, AgentState::new())
            .await
            .err()
            .expect("refused");
        assert!(e.to_string().contains("`memory` tool"), "{e}");
        assert!(!folder.exists());
    }
}
