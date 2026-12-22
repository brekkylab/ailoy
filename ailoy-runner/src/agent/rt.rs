use std::{
    collections::HashMap,
    panic::AssertUnwindSafe,
    sync::{Arc, RwLock},
};

use crate::console::Sandbox;
use anyhow::bail;
use futures::{
    FutureExt as _, StreamExt as _,
    stream::{BoxStream, FuturesUnordered},
};
use tracing::{Instrument as _, Span, field::Empty};

use super::{
    AgentProvider, AgentSpec, AgentState,
    image::fit_images_off_runtime,
    memory::{MemoryFile as _, memory_tool, render_memory},
    skill::render_skills,
    state::truncate_history,
};
use crate::{
    datatype::Value,
    message::{Delta as _, FinishReason, Message, MessageDeltaOutput, MessageOutput, Part, Role},
    model::{InferLangModel, LangModelOptions, RequestRefused},
    swarm::{SwarmMember, system_note},
    tool::{
        BROWSER_ABIN, ToolContext, ToolDesc, ToolFunc, browser_tool_names, sandbox_tool_names,
        swarm_tool_names,
    },
};

/// The target of the events a turn reports its metrics by, as OpenTelemetry names them
/// (`histogram.gen_ai.client.token.usage`), for a subscriber to send them to its meter alone.
pub const METRICS_TARGET: &str = "ailoy::metrics";

/// The result of a call that could not answer: `error: <reason>` as text, under the call's id.
fn tool_error(id: String, reason: impl std::fmt::Display) -> Message {
    Message::new(Role::Tool)
        .with_contents([Part::text(format!("error: {reason}"))])
        .with_id(id)
}

/// The org a desc names (`"anthropic"` of `"anthropic/claude-sonnet-5-5"`) and the name
/// after it.
fn split_desc(desc: &str) -> (&str, &str) {
    desc.split_once('/').unwrap_or((desc, ""))
}

/// Per-part size limit for tool results, past which the middle is cut out.
pub(crate) const MAX_TOOL_RESULT_CHARS: usize = 30_000;

/// The error a turn ends with when the model's output limit cut its reply. The cut reply
/// stays in the history, so the next query can ask for the rest.
const CUT_OFF: &str = "the model's reply was cut off at its output limit";

/// What a turn begins with when it goes on from a reply cut off before any call: the newest
/// Claude models refuse a conversation that ends with a reply.
const GO_ON: &str =
    "[runner] Your last reply was cut off at its output limit. Go on, writing less at a time.";

/// The result of a call its reply's output limit cut, whose arguments may not be whole.
const CUT_CALL: &str =
    "the call did not run: your reply was cut off at its output limit. Write less at a time";

/// The result of a call the turn ended without one for.
const INTERRUPTED: &str = "the call was interrupted before it returned";

/// The error a turn ends with when the model stopped before its reply was whole: at its output
/// limit, or as it, or its API's filter, refused to go on.
fn stopped_short(reason: &FinishReason) -> Option<anyhow::Error> {
    match reason {
        FinishReason::Length {} => Some(anyhow::anyhow!(CUT_OFF)),
        FinishReason::Refusal { reason } => {
            Some(anyhow::anyhow!("the model refused to reply ({reason})"))
        }
        FinishReason::Stop {} | FinishReason::ToolCall {} => None,
    }
}

/// An agent that drives an [`InferLangModel`] through multi-turn, tool-augmented
/// conversations.
///
/// Pairs an [`AgentSpec`] (model + instruction + tools) with an [`AgentState`] (history and the
/// id of the sandbox it works in), holding the model and tools built from the spec and the
/// sandbox it is given.
/// [`run`](Self::run) streams one turn, calling tools until the model answers, and appends
/// every message to the history.
pub struct AgentRuntime {
    spec: AgentSpec,

    model: Arc<dyn InferLangModel>,

    options: LangModelOptions,

    pub(super) tool_descs: Vec<ToolDesc>,

    tools: HashMap<String, ToolFunc>,

    pub state: AgentState,

    /// The sandbox it works in, `state.sandbox_id`, which the sandbox tools run in.
    sandbox: Option<Sandbox>,

    /// What its tools are told of the session as they are called.
    cx: ToolContext,

    /// Told the state each time a turn adds a message to the history.
    on_message: Box<dyn FnMut(&AgentState) + Send + Sync>,
    /// The messages that come for the session while a turn of it runs.
    steered: Option<futures::channel::mpsc::UnboundedReceiver<Message>>,
}

/// What a turn began by adding to the end of the history.
#[derive(Clone, Copy)]
struct Begun {
    /// How many messages.
    added: usize,
    /// How many of them, the first, were the queue's.
    queued: usize,
}

impl AgentRuntime {
    /// Create an agent with a fresh [`AgentState`], and no sandbox.
    pub async fn try_new(spec: AgentSpec) -> anyhow::Result<Self> {
        Self::try_with_state(spec, AgentState::new(), None).await
    }

    /// Create an agent with `state`, working in `sandbox`, made through the
    /// [`default_provider`](super::default_provider). See [`try_in`](Self::try_in).
    pub async fn try_with_state(
        spec: AgentSpec,
        state: AgentState,
        sandbox: Option<Sandbox>,
    ) -> anyhow::Result<Self> {
        Self::try_in(super::default_provider(), spec, state, sandbox, None, None).await
    }

    /// Create an agent with `state`, its model and tools made through `provider`, working in
    /// `sandbox`, whose id `state` then holds, and its model called with `model_key`, a
    /// caller's, where it is given; as the member `swarm` of a swarm, where it is one. The
    /// agent neither makes nor removes a sandbox.
    ///
    /// The model is built from `spec.model` through the `models` of `provider`, and each of
    /// `spec.tools` through its `tools`; a sandbox brings its tools too, and the browser tools
    /// where it has the `browser` abin, and a swarm its members' tools. A sandbox has to be
    /// given exactly when the spec uses one. Unless
    /// `state.history` already has a [`Role::System`] message, one built from
    /// `spec.instruction`, [`AgentSpec::skills`], the skills of the sandbox's abins, what a
    /// member is told of its swarm and [`AgentSpec::memory`] is put first.
    ///
    /// Errors if the folders on the way to the memory cannot be made, its file cannot be read,
    /// or `spec.tools` names a `memory` tool beside it.
    ///
    /// Async because the model may be looked up and skills are read through the sandbox.
    pub async fn try_in(
        provider: &RwLock<AgentProvider>,
        spec: AgentSpec,
        mut state: AgentState,
        sandbox: Option<Sandbox>,
        model_key: Option<&str>,
        swarm: Option<SwarmMember>,
    ) -> anyhow::Result<Self> {
        // Taken out of the lock before it is awaited.
        let model = (provider.read().unwrap())
            .models
            .create(&spec.model, model_key)?;
        let model = model.await?;

        if spec.memory.is_some() && spec.tools.iter().any(|name| name == "memory") {
            bail!("the spec has a memory, and names a `memory` tool beside it");
        }

        match (spec.sandbox.is_some(), &sandbox) {
            (true, None) => bail!("the spec uses a sandbox, and none is given"),
            (false, Some(_)) => bail!("a sandbox is given, and the spec uses none"),
            _ => state.sandbox_id = sandbox.as_ref().map(|sandbox| sandbox.id().to_owned()),
        }
        // The spec's tools, then those its sandbox and browser bring that it does not name.
        let mut names: Vec<&str> = spec.tools.iter().map(String::as_str).collect();
        if spec.sandbox.is_some() {
            names.extend(sandbox_tool_names(split_desc(&spec.model).0));
        }
        let has_browser = sandbox
            .as_ref()
            .is_some_and(|sandbox| sandbox.info().abins.iter().any(|abin| abin == BROWSER_ABIN));
        if has_browser {
            names.extend(browser_tool_names());
        }
        if swarm.is_some() {
            names.extend(swarm_tool_names());
        }
        // Errors if any tool is missing.
        let mut tools = HashMap::with_capacity(names.len());
        let mut tool_descs = Vec::with_capacity(names.len());
        for name in names {
            if !tools.contains_key(name) {
                let (desc, func) = provider.read().unwrap().tools.create(name)?;
                tools.insert(name.to_owned(), func);
                tool_descs.push(desc);
            }
        }

        // Made absolute first, so a later change of the current directory still finds it. Its
        // tool is bound to this agent's folder rather than made by name.
        let memory = spec.memory.as_ref().map(|m| m.prepared()).transpose()?;
        if let Some(memory) = &memory {
            let (desc, func) = memory_tool(memory);
            tools.insert(desc.name.clone(), func);
            tool_descs.push(desc);
        }

        if !state.history.iter().any(|m| m.role == Role::System) {
            let org = split_desc(&spec.model).0;
            let skills = render_skills(&spec.skills, sandbox.as_ref(), org).await?;
            let memory = memory.as_ref().map(render_memory).transpose()?;
            let swarm = swarm.as_ref().map(|member| system_note(&member.name));
            // Last, so what comes before it stays a cacheable prefix across sessions.
            let text = [spec.instruction.clone(), skills, swarm, memory]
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
            cx: match swarm {
                Some(member) => ToolContext::new(&state.id).in_swarm(member),
                None => ToolContext::new(&state.id),
            },
            model,
            options: spec.model_options.clone().unwrap_or_default(),
            tool_descs,
            tools,
            state,
            sandbox,
            spec,
            on_message: Box::new(|_| {}),
            steered: None,
        })
    }

    /// Tell `noted` the state each time a turn adds a message to the history, the model's or a
    /// tool's, for it to be kept as the turn goes. What a turn that fails takes back out is in
    /// [`state`](Self::state) once it ends.
    pub fn on_message(&mut self, noted: impl FnMut(&AgentState) + Send + Sync + 'static) {
        self.on_message = Box::new(noted);
    }

    /// Take the messages `steered` gives while a turn runs: each is added to the history where
    /// the turn next calls the model with every call's result in, and goes out on the turn's
    /// stream once, as a user's message.
    pub fn on_steer(&mut self, steered: futures::channel::mpsc::UnboundedReceiver<Message>) {
        self.steered = Some(steered);
    }

    /// The messages that came for the session since the turn last took them.
    fn take_steered(&mut self) -> Vec<Message> {
        let mut came = Vec::new();
        if let Some(steered) = &mut self.steered {
            while let Ok(message) = steered.try_recv() {
                came.push(message);
            }
        }
        came
    }

    /// Add `message`, the model's or a tool's, to the history.
    fn push(&mut self, message: Message) {
        self.state.files = self.cx.files.seen();
        self.state.history.push(message);
        (self.on_message)(&self.state);
    }

    /// Close each tool call a turn that was given up left without a result, with one saying
    /// so.
    pub fn close_calls(&mut self) {
        close_dangling_calls(&mut self.state.history, INTERRUPTED);
    }

    /// The whole conversation so far.
    pub fn history(&self) -> &[Message] {
        &self.state.history
    }

    /// The spec this agent was made from.
    pub fn spec(&self) -> &AgentSpec {
        &self.spec
    }

    /// Commit the model's `output` to the history, noting its input size for the next turn's
    /// [`TruncationPolicy`](super::TruncationPolicy). The calls of one cut off are closed.
    fn commit(&mut self, output: &MessageOutput) {
        if let Some(usage) = &output.usage {
            self.state.context_tokens = Some(usage.input_tokens);
        }
        self.push(output.message.clone());
        if matches!(output.finish_reason, FinishReason::Length {}) {
            close_dangling_calls(&mut self.state.history, CUT_CALL);
        }
    }

    /// Report the tokens `output` took, as [`METRICS_TARGET`] says.
    fn meter(&self, output: &MessageOutput) {
        let Some(usage) = &output.usage else {
            return;
        };
        for (kind, tokens) in [
            ("input", usage.input_tokens),
            ("output", usage.output_tokens),
        ] {
            tracing::event!(
                target: METRICS_TARGET,
                tracing::Level::INFO,
                histogram.gen_ai.client.token.usage = tokens,
                gen_ai.token.type = kind,
                gen_ai.operation.name = "chat",
                gen_ai.request.model = %self.spec.model,
            );
        }
    }

    /// Run one turn, yielding each model message and tool result as it completes.
    ///
    /// The turn begins with the messages waiting in the state's queue, then `query`. If the
    /// model fails before its first message of the turn, they are taken back out of the
    /// history, the queue's to the queue, so the agent can be run again. What the model's API refuses in a tool
    /// result goes back to the model as an error saying so, once per batch. A reply the
    /// model's output limit cut short is yielded and then ends the turn with an error. So does
    /// one the model refused, and the history keeps neither it nor what came since the last
    /// request the model replied to.
    pub fn run(
        &mut self,
        query: impl Into<Message>,
    ) -> BoxStream<'_, anyhow::Result<MessageOutput>> {
        let query = query.into();
        Box::pin(async_stream::try_stream! {
            let begun = self.begin_turn(Some(query)).await;
            let mut committed = false;
            // The latest tool results as they were before what the API refused in them was
            // replaced, while that stands: a second refusal puts them back and ends the turn.
            let mut refused: Option<Vec<Message>> = None;
            loop {
                let chat = tracing::info_span!(
                    "chat",
                    otel.name = %format!("chat {}", self.spec.model),
                    otel.kind = "client",
                    otel.status_code = Empty,
                    otel.status_description = Empty,
                    gen_ai.operation.name = "chat",
                    gen_ai.request.model = %self.spec.model,
                    gen_ai.usage.input_tokens = Empty,
                    gen_ai.usage.output_tokens = Empty,
                );
                let output = match self
                    .model
                    .infer(&self.state.history, &self.tool_descs, &self.options)
                    .instrument(chat.clone())
                    .await
                {
                    Ok(output) => output,
                    Err(e) => {
                        chat.record("otel.status_code", "ERROR");
                        chat.record("otel.status_description", format!("{e:#}"));
                        if let Some(saved) = refused.take() {
                            restore_results(&mut self.state.history, saved);
                        } else if let Some(saved) = mend_refusal(&mut self.state.history, &e) {
                            refused = Some(saved);
                            continue;
                        }
                        if !committed {
                            self.take_back(begun);
                        }
                        Err(e)?
                    }
                };
                if let Some(usage) = &output.usage {
                    chat.record("gen_ai.usage.input_tokens", usage.input_tokens);
                    chat.record("gen_ai.usage.output_tokens", usage.output_tokens);
                }
                drop(chat);
                refused = None;
                self.meter(&output);
                if matches!(output.finish_reason, FinishReason::Refusal { .. }) {
                    self.take_back_refused(begun, committed);
                } else {
                    self.commit(&output);
                    committed = true;
                }

                let calls = tool_calls(&output);
                let short = stopped_short(&output.finish_reason);
                yield output;
                if let Some(e) = short {
                    Err(e)?;
                }
                if calls.is_empty() {
                    break;
                }

                let mut results = self.call_tools(calls);
                while let Some(message) = results.next().await {
                    let message = message?;
                    self.push(message.clone());
                    yield tool_output(message);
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
        self.turn_stream(Some(query.into()))
    }

    /// Like [`run_stream`](Self::run_stream), a turn on the queue alone.
    pub fn run_queue_stream(&mut self) -> BoxStream<'_, anyhow::Result<MessageDeltaOutput>> {
        self.turn_stream(None)
    }

    fn turn_stream(
        &mut self,
        query: Option<Message>,
    ) -> BoxStream<'_, anyhow::Result<MessageDeltaOutput>> {
        Box::pin(async_stream::try_stream! {
            let begun = self.begin_turn(query).await;
            let mut committed = false;
            let mut refused: Option<Vec<Message>> = None;
            loop {
                let chat = tracing::info_span!(
                    "chat",
                    otel.name = %format!("chat {}", self.spec.model),
                    otel.kind = "client",
                    otel.status_code = Empty,
                    otel.status_description = Empty,
                    gen_ai.operation.name = "chat",
                    gen_ai.request.model = %self.spec.model,
                    gen_ai.usage.input_tokens = Empty,
                    gen_ai.usage.output_tokens = Empty,
                );
                let mut deltas =
                    self.model
                        .infer_stream(&self.state.history, &self.tool_descs, &self.options);
                let mut acc = MessageDeltaOutput::new();
                let mut failure = None;
                // Each delta goes out one behind, without its `finish_reason`: a backend may
                // send more after the one that has it, such as its usage. The last goes out
                // with the message's own, once the model's stream ends.
                let mut held: Option<MessageDeltaOutput> = None;
                while let Some(delta) = deltas.next().await {
                    let step = delta.and_then(|delta| {
                        let prev = std::mem::replace(&mut acc, MessageDeltaOutput::new());
                        acc = prev.accumulate(delta.clone())?;
                        Ok(delta)
                    });
                    match step {
                        Ok(mut delta) => {
                            delta.finish_reason = None;
                            if let Some(previous) = held.replace(delta) {
                                yield previous;
                            }
                        }
                        Err(e) => {
                            failure = Some(e);
                            break;
                        }
                    }
                }
                let output = match failure.map_or_else(|| acc.finish(), Err) {
                    Ok(output) => output,
                    Err(e) => {
                        chat.record("otel.status_code", "ERROR");
                        chat.record("otel.status_description", format!("{e:#}"));
                        if let Some(saved) = refused.take() {
                            restore_results(&mut self.state.history, saved);
                        } else if let Some(saved) = mend_refusal(&mut self.state.history, &e) {
                            refused = Some(saved);
                            continue;
                        }
                        if !committed {
                            self.take_back(begun);
                        }
                        Err(e)?
                    }
                };
                if let Some(usage) = &output.usage {
                    chat.record("gen_ai.usage.input_tokens", usage.input_tokens);
                    chat.record("gen_ai.usage.output_tokens", usage.output_tokens);
                }
                drop(chat);
                let mut last = held.unwrap_or_default();
                last.finish_reason = Some(output.finish_reason.clone());
                yield last;
                refused = None;
                self.meter(&output);
                if matches!(output.finish_reason, FinishReason::Refusal { .. }) {
                    self.take_back_refused(begun, committed);
                } else {
                    self.commit(&output);
                    committed = true;
                }
                if let Some(e) = stopped_short(&output.finish_reason) {
                    Err(e)?;
                }

                // Already streamed as deltas.
                let calls = tool_calls(&output);
                if calls.is_empty() {
                    break;
                }

                let mut results = self.call_tools(calls);
                while let Some(message) = results.next().await {
                    let message = message?;
                    self.push(message.clone());
                    yield tool_output(message).into();
                }
                drop(results);
                // Every call has its result, so what came meanwhile goes to the model with them.
                for message in self.take_steered() {
                    let message = fit_images_off_runtime(message).await;
                    self.push(message.clone());
                    yield tool_output(message).into();
                }
            }
        })
    }

    /// Add the queue's messages, then `query`, to the history, or [`GO_ON`] with neither and
    /// a reply last, and truncate the history by the spec's
    /// [`TruncationPolicy`](super::TruncationPolicy): answers what it added.
    ///
    /// Truncation runs only here: a turn's requests send back the thinking the model has
    /// produced in it, which the Claude API can refuse once anything before it has changed, so a
    /// turn's input may grow past the limit until the next turn begins.
    async fn begin_turn(&mut self, query: Option<Message>) -> Begun {
        close_dangling_calls(&mut self.state.history, INTERRUPTED);
        let queued = self.state.queue.len();
        self.state.history.append(&mut self.state.queue);
        let mut added = queued;
        if let Some(query) = query {
            self.state.history.push(fit_images_off_runtime(query).await);
            added += 1;
        }
        let last = self.state.history.last();
        if added == 0 && last.is_some_and(|last| last.role == Role::Assistant) {
            let go_on = Message::new(Role::User).with_contents([Part::text(GO_ON)]);
            self.state.history.push(go_on);
            added += 1;
        }
        truncate_history(&mut self.state, &self.spec.truncation);
        self.cx.files.set(self.state.files.clone());
        Begun { added, queued }
    }

    /// Take what a turn began with back out of the history, the queue's messages back to the
    /// queue.
    fn take_back(&mut self, begun: Begun) {
        let history = &mut self.state.history;
        let mut added = history.split_off(history.len() - begun.added);
        added.truncate(begun.queued);
        self.state.queue.splice(0..0, added);
    }

    /// Take what the model refused to reply to back out of the history, for the requests after
    /// it not to be refused for the same: all that came since the last request the model replied
    /// to. That is what the turn began with, or, once it has `committed` a message of the
    /// model's, the last of those, its calls' results and the messages that came meanwhile,
    /// which go to the queue.
    fn take_back_refused(&mut self, begun: Begun, committed: bool) {
        if !committed {
            return self.take_back(begun);
        }
        let history = &mut self.state.history;
        if let Some(at) = history.iter().rposition(|m| m.role == Role::Assistant) {
            let step = history.split_off(at).into_iter();
            self.state
                .queue
                .extend(step.filter(|m| m.role == Role::User));
        }
    }

    /// Run `calls` concurrently, yielding each result as a [`Role::Tool`] message as it
    /// finishes, one per call.
    fn call_tools(&self, calls: Vec<Part>) -> BoxStream<'static, anyhow::Result<Message>> {
        let (sandbox, cx) = (self.sandbox.clone(), self.cx.clone());
        calls
            .iter()
            .filter_map(Part::as_function)
            .map(|(id, name, args)| {
                let tool = self.tools.get(name).cloned();
                let span = tracing::info_span!(
                    "execute_tool",
                    otel.name = %format!("execute_tool {name}"),
                    otel.status_code = Empty,
                    otel.status_description = Empty,
                    gen_ai.operation.name = "execute_tool",
                    gen_ai.tool.name = name,
                    gen_ai.tool.call.id = id,
                );
                call_tool(
                    id.to_owned(),
                    name.to_owned(),
                    args.clone(),
                    tool,
                    sandbox.clone(),
                    cx.clone(),
                )
                .instrument(span)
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
/// caller dropped the stream mid-turn, with the error `reason`. Without this the
/// next request carries calls without results, which APIs reject (Claude with a 400).
fn close_dangling_calls(history: &mut Vec<Message>, reason: &str) {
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
        .map(|id| tool_error(id.to_owned(), reason))
        .collect();
    let end = at + 1 + answered;
    history.splice(end..end, results);
}

/// What the API refused in a request, read from its message, and so what to send the
/// request again without. Only [`LastImages`](Self::LastImages) is diagnosed and mended;
/// the rest name the refusals a mend is known for, and are ignored until they have one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refused {
    /// An image in the tool results ending the history.
    LastImages,
    /// Text or values in the tool results ending the history, too large in all though each
    /// part is within [`MAX_TOOL_RESULT_CHARS`]. Mend: cut the largest down.
    #[allow(dead_code)]
    LastTexts,
    /// An image in an earlier turn, caught by the stricter limits past twenty images in a
    /// request. Mend: stand a placeholder in for the images of stale turns.
    #[allow(dead_code)]
    OlderImages,
    /// The whole history, over the model's context limit. Mend: truncate it as
    /// [`TruncationPolicy`](super::TruncationPolicy) does, without waiting for the usage that triggers it. Past a turn's
    /// first request this changes what comes before the turn's thinking, so the requests after
    /// must leave that thinking out (see [`AgentRuntime::manage_context`]).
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

/// Replace every part the tool results ending `history` hold for which `is_refused` holds
/// by a note saying the API refused that `what`, in the API's own words, so the model learns
/// of it. Returns those results as they were; `None` when none has such a part.
fn replace_last_parts(
    history: &mut [Message],
    is_refused: fn(&Part) -> bool,
    what: &str,
    refused: &RequestRefused,
) -> Option<Vec<Message>> {
    let from = history
        .iter()
        .rposition(|m| m.role != Role::Tool)
        .map_or(0, |i| i + 1);
    let results = &mut history[from..];
    if !results.iter().flat_map(|m| &m.contents).any(is_refused) {
        return None;
    }
    let saved = results.to_vec();
    let text = middle_truncate(
        &format!(
            "The model's API refused this {what}, so it was dropped; return it another way, \
             or go on without it. The API said: {refused}"
        ),
        MAX_TOOL_RESULT_CHARS,
    );
    for part in results.iter_mut().flat_map(|m| &mut m.contents) {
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

/// Put the results `saved` by [`replace_last_parts`] back in place of their replacements.
fn restore_results(history: &mut [Message], saved: Vec<Message>) {
    let from = history.len() - saved.len();
    history[from..].clone_from_slice(&saved);
}

/// Run one tool call to its result, the last message its stream yields.
///
/// Whatever goes wrong (an unknown tool, a missing sandbox, a panic) becomes the result,
/// so the model gets exactly one per call and can recover.
async fn call_tool(
    id: String,
    name: String,
    args: Value,
    tool: Option<ToolFunc>,
    sandbox: Option<Sandbox>,
    cx: ToolContext,
) -> Message {
    async fn last<T>(_: Option<T>, item: T) -> Option<T> {
        Some(item)
    }
    let call_id = id.clone();
    let run = async {
        let Some(tool) = tool else {
            return Err(format!("there is no tool named '{name}'"));
        };
        let output = match tool.call_in_session(args.clone(), call_id.clone(), &cx) {
            Some(stream) => stream.fold(None, last).await,
            None => {
                let Some(sandbox) = sandbox.as_ref() else {
                    return Err(format!(
                        "tool '{name}' failed: it needs a sandbox, and the agent has none"
                    ));
                };
                // A file tool changes a file only as the session remembers it.
                let called = tool.call(args, call_id.clone(), sandbox).fold(None, last);
                crate::console::seeing(cx.files.clone(), call_id, called).await
            }
        };
        output.ok_or_else(|| format!("tool '{name}' produced no output"))
    };

    let ran = AssertUnwindSafe(run).catch_unwind().await;
    let mut message = match ran.unwrap_or_else(|_| Err(format!("tool '{name}' panicked"))) {
        Ok(output) => output.message,
        Err(text) => {
            let span = Span::current();
            span.record("otel.status_code", "ERROR");
            span.record("otel.status_description", text.as_str());
            return tool_error(id, text);
        }
    };
    message.role = Role::Tool;
    message.id.get_or_insert(id);
    cap_tool_result(fit_images_off_runtime(message).await)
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
        future::BoxFuture,
        stream::{self, BoxStream},
    };

    use super::*;
    use crate::agent::{SandboxSpec, TruncationPolicy, state::IMAGE_PLACEHOLDER};
    use crate::{
        agent::default_provider,
        datatype::Bytes,
        message::{MessageDelta, Role, TokenUsage, into_messages},
        model::set_lang_model_provider,
        suppress_panics, to_value,
        tool::{ToolDescBuilder, ToolSet},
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

    /// A reply the model refused after it had begun it with `text`.
    fn refusal(text: &str) -> anyhow::Result<MessageOutput> {
        Ok(MessageOutput {
            message: Message::new(Role::Assistant).with_contents([Part::text(text)]),
            finish_reason: FinishReason::Refusal {
                reason: "content_filtered".into(),
            },
            usage: Some(TokenUsage::default()),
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
            move |_: &str, _: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> {
                Ok(shared.clone())
            },
        );

        let tool = |name: &str| {
            ToolDescBuilder::new(name)
                .parameters(to_value!({"type": "object", "properties": {}}))
                .build()
        };
        default_provider().write().unwrap().tools.set((
            tool("echo"),
            tool_func!(|_args: Value| -> Value { Value::string("echoed") }),
        ));
        default_provider().write().unwrap().tools.set((
            tool("shot"),
            tool_func!(|_args: Value, id: String| -> Message {
                let image = Part::image_embedded("image/png", Bytes::from(vec![0u8; 4])).unwrap();
                Message::new(Role::Tool)
                    .with_contents([Part::text("the page"), image])
                    .with_id(id)
            }),
        ));
        default_provider().write().unwrap().tools.set((
            tool("boom"),
            tool_func!(|_args: Value| -> Value {
                if true {
                    panic!("boom");
                }
                Value::Null
            }),
        ));
        default_provider().write().unwrap().tools.set((
            tool("sandbox_only"),
            tool_func!(async |_args: Value, _sandbox: &Sandbox| -> Value { Value::Null }),
        ));

        let spec = AgentSpec::new(format!("{name}/any"))
            .instruction("Be brief.")
            .tools(["echo", "shot", "boom", "sandbox_only"]);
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

    #[tokio::test]
    async fn test_a_string_query_is_a_user_message() {
        let (model, spec) = scripted("test-agent-string-turns", [answer("one"), answer("two")]);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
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
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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

    /// Each message a turn adds is noted as it is added, the history up to it with it.
    #[tokio::test]
    async fn test_each_message_a_turn_adds_is_noted() {
        let name = "test-agent-on-message";
        let (_, spec) = scripted(name, [calls(&[("c1", "echo")]), answer("done")]);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
        let noted = Arc::new(std::sync::Mutex::new(Vec::new()));
        let noting = noted.clone();
        agent.on_message(move |state| noting.lock().unwrap().push(roles(&state.history)));

        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        let (system, user, assistant, tool) =
            (Role::System, Role::User, Role::Assistant, Role::Tool);
        assert_eq!(
            *noted.lock().unwrap(),
            [
                vec![system.clone(), user.clone(), assistant.clone()],
                vec![
                    system.clone(),
                    user.clone(),
                    assistant.clone(),
                    tool.clone()
                ],
                vec![system, user, assistant.clone(), tool, assistant],
            ]
        );
    }

    #[tokio::test]
    async fn test_run_stream_matches_run() {
        let name = "test-agent-run-stream";
        let (_, spec) = scripted(name, [calls(&[("c1", "echo")]), answer("done")]);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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

    /// Streams each output of its script, then its usage alone, as the OpenAI-compatible APIs
    /// do after the delta that finishes a message.
    struct TrailingUsage(StdMutex<VecDeque<MessageOutput>>);

    impl InferLangModel for TrailingUsage {
        fn infer(
            &self,
            _: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxFuture<'static, anyhow::Result<MessageOutput>> {
            unimplemented!("only streamed")
        }

        fn infer_stream(
            &self,
            _: &[Message],
            _: &[ToolDesc],
            _: &LangModelOptions,
        ) -> BoxStream<'static, anyhow::Result<MessageDeltaOutput>> {
            let output = self.0.lock().unwrap().pop_front().unwrap();
            let usage = MessageDeltaOutput {
                delta: MessageDelta::new().with_role(Role::Assistant),
                finish_reason: None,
                usage: Some(TokenUsage::default()),
            };
            Box::pin(stream::iter([Ok(output.into()), Ok(usage)]))
        }
    }

    /// A message's deltas end with the one that has its `finish_reason`, whatever the backend
    /// sends after it, so they gather into the messages `run` gives.
    #[tokio::test]
    async fn test_run_stream_ends_each_message_with_its_finish_reason() {
        let name = "test-agent-trailing-usage";
        let (_, spec) = scripted(name, []);
        let script = [calls(&[("c1", "echo")]), answer("done")];
        let script: VecDeque<_> = script.into_iter().map(Result::unwrap).collect();
        let model: Arc<dyn InferLangModel> = Arc::new(TrailingUsage(StdMutex::new(script)));
        set_lang_model_provider(
            name,
            move |_: &str, _: Option<&str>| -> anyhow::Result<Arc<dyn InferLangModel>> {
                Ok(model.clone())
            },
        );
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

        let messages: Vec<_> = into_messages(agent.run_stream(user("hi")))
            .map(Result::unwrap)
            .collect()
            .await;
        let roles: Vec<Role> = messages.iter().map(|m| m.message.role.clone()).collect();
        assert_eq!(roles, [Role::Assistant, Role::Tool, Role::Assistant]);
        assert_eq!(messages[0].finish_reason, FinishReason::ToolCall {});
        assert_eq!(text_of(&messages[2].message), "done");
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
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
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
        assert!(text_of(&results["c4"]).starts_with("error: tool 'sandbox_only' failed: "));
        assert!(text_of(&results["c4"]).contains("needs a sandbox"));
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
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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

    #[tokio::test]
    async fn test_a_refused_image_outside_the_last_batch_keeps_the_results() {
        let name = "test-agent-refused-elsewhere";
        let (model, spec) = scripted(name, [calls(&[("c1", "echo")]), refused()]);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        assert_eq!(text_of(agent.history().last().unwrap()), "done");
        assert!(text_of(&agent.history()[3]).contains("refused"));
    }

    #[tokio::test]
    async fn test_a_cut_off_reply_ends_the_turn_with_an_error() {
        let name = "test-agent-cut-off";
        let (_, spec) = scripted(name, [cut("half"), answer("rest")]);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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

    #[tokio::test]
    async fn test_run_stream_ends_a_cut_off_reply_with_an_error() {
        let name = "test-agent-cut-off-stream";
        let (_, spec) = scripted(name, [cut("half")]);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.last().unwrap().is_err());
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::Assistant]
        );
    }

    /// A turn on nothing new, after a reply cut off, asks for the rest, and takes that back if
    /// the model fails.
    #[tokio::test]
    async fn test_a_turn_goes_on_from_a_cut_off_reply() {
        let down = Err(anyhow::anyhow!("down"));
        let script = [cut("half"), down, answer("rest")];
        let (model, spec) = scripted("test-agent-cut-off-again", script);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.last().unwrap().is_err());

        let deltas: Vec<_> = agent.run_queue_stream().collect().await;
        assert!(deltas.last().unwrap().is_err());
        assert_eq!(text_of(agent.history().last().unwrap()), "half");
        assert!(agent.state.queue.is_empty());

        let deltas: Vec<_> = agent.run_queue_stream().collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        for seen in &model.seen.lock().unwrap()[1..] {
            assert_eq!(seen.last().unwrap().role, Role::User);
        }
        let texts: Vec<_> = agent.history()[1..].iter().map(text_of).collect();
        assert_eq!(texts, ["hi", "half", GO_ON, "rest"]);
    }

    /// A call its reply's output limit cut is not run, and the model is told why.
    #[tokio::test]
    async fn test_a_call_cut_off_is_told_why_it_did_not_run() {
        use Role::{Assistant, System, Tool, User};
        let cut_call = || {
            let mut output = calls(&[("c1", "echo")])?;
            output.finish_reason = FinishReason::Length {};
            Ok(output)
        };
        let script = [cut_call(), answer("done"), cut_call()];
        let (_, spec) = scripted("test-agent-cut-off-call", script);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
        let deltas: Vec<_> = agent.run_stream(user("hi")).collect().await;
        assert!(deltas.last().unwrap().is_err());
        assert_eq!(roles(agent.history()), [System, User, Assistant, Tool]);
        assert!(text_of(&agent.history()[3]).contains(CUT_CALL));

        let deltas: Vec<_> = agent.run_queue_stream().collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        assert_eq!(roles(&agent.history()[4..]), [Assistant]);

        let outputs: Vec<_> = agent.run(user("again")).collect().await;
        assert!(outputs.last().unwrap().is_err());
        assert!(text_of(agent.history().last().unwrap()).contains(CUT_CALL));
    }

    /// A refused reply goes out and ends the turn with an error saying why, and what it was
    /// refused for is in no request after it.
    #[tokio::test]
    async fn test_a_refused_reply_takes_its_query_back() {
        let script = [refusal("I"), answer("up"), refusal(""), answer("again")];
        let (model, spec) = scripted("test-agent-refusal", script);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

        let outputs: Vec<_> = agent.run(user("bad")).collect().await;
        assert_eq!(outputs.len(), 2);
        assert_eq!(text_of(&outputs[0].as_ref().unwrap().message), "I");
        let error = outputs[1].as_ref().unwrap_err().to_string();
        assert!(error.contains("content_filtered"), "{error}");
        assert_eq!(roles(agent.history()), [Role::System]);

        let deltas: Vec<_> = agent.run_stream(user("good")).collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        let tokens = agent.state.context_tokens;

        agent.state.queue = vec![user("waited")];
        let deltas: Vec<_> = agent.run_stream(user("bad")).collect().await;
        let last = deltas[deltas.len() - 2].as_ref().unwrap();
        assert!(matches!(
            last.finish_reason,
            Some(FinishReason::Refusal { .. })
        ));
        let error = deltas.last().unwrap().as_ref().unwrap_err().to_string();
        assert!(error.contains("content_filtered"), "{error}");
        assert_eq!(text_of(&agent.state.queue[0]), "waited");
        assert_eq!(agent.state.context_tokens, tokens);

        let deltas: Vec<_> = agent.run_stream(user("better")).collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        let seen = model.seen.lock().unwrap();
        let texts: Vec<_> = seen[3][1..].iter().map(text_of).collect();
        assert_eq!(texts, ["good", "up", "waited", "better"]);
    }

    /// A reply refused in the middle of a turn takes back the step that led to it, the calls
    /// and their results, and leaves those before it; a message that came meanwhile goes to the
    /// queue.
    #[tokio::test]
    async fn test_a_reply_refused_after_tools_takes_their_step_back() {
        use Role::{Assistant, System, Tool, User};
        let steps = || [calls(&[("c1", "echo")]), calls(&[("c2", "echo")])];
        let script = steps().into_iter().chain([refusal("")]);
        let (_, spec) = scripted("test-agent-refusal-step", script);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
        let outputs: Vec<_> = agent.run(user("hi")).collect().await;
        assert!(outputs.last().unwrap().is_err());
        assert_eq!(roles(agent.history()), [System, User, Assistant, Tool]);

        let script = steps().into_iter().chain([refusal(""), answer("done")]);
        let (_, spec) = scripted("test-agent-refusal-step-stream", script);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
        let (steering, steered) = futures::channel::mpsc::unbounded();
        agent.on_steer(steered);
        let mut results = 0;
        let mut turn = agent.run_stream(user("hi"));
        let mut failed = false;
        while let Some(delta) = turn.next().await {
            failed = delta.is_err();
            // As the second call's result is out, the last before the refusal.
            let role = delta.ok().and_then(|delta| delta.delta.role);
            results += usize::from(role == Some(Tool));
            if results == 2 && role == Some(Tool) {
                steering.unbounded_send(user("came")).unwrap();
            }
        }
        drop(turn);
        assert!(failed);
        assert_eq!(roles(agent.history()), [System, User, Assistant, Tool]);
        let queue: Vec<_> = agent.state.queue.iter().map(text_of).collect();
        assert_eq!(queue, ["came"]);

        let deltas: Vec<_> = agent.run_queue_stream().collect().await;
        assert!(deltas.iter().all(Result::is_ok));
        let texts: Vec<_> = agent.history()[4..].iter().map(text_of).collect();
        assert_eq!(texts, ["came", "done"]);
    }

    #[tokio::test]
    async fn test_a_failed_turn_takes_its_query_back() {
        let name = "test-agent-rollback";
        let (_, spec) = scripted(name, [Err(anyhow::anyhow!("down")), answer("up")]);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

        assert!(agent.run(user("first")).next().await.unwrap().is_err());
        assert_eq!(roles(agent.history()), [Role::System]);

        let outputs: Vec<_> = agent.run_stream(user("second")).collect().await;
        assert!(outputs.iter().all(Result::is_ok));
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::Assistant]
        );
    }

    /// A turn begins with the queue's messages, then its query, and one that fails before the
    /// model's first message puts the queue's back.
    #[tokio::test]
    async fn test_a_turn_begins_with_the_queue() {
        let script = [Err(anyhow::anyhow!("down")), answer("up"), answer("again")];
        let (_, spec) = scripted("test-agent-queue", script);
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
        agent.state.queue = vec![user("waited")];

        assert!(agent.run(user("first")).next().await.unwrap().is_err());
        assert_eq!(roles(agent.history()), [Role::System]);
        assert_eq!(text_of(&agent.state.queue[0]), "waited");

        let outputs: Vec<_> = agent.run_stream(user("second")).collect().await;
        assert!(outputs.iter().all(Result::is_ok));
        assert!(agent.state.queue.is_empty());
        let texts: Vec<_> = agent.history()[1..].iter().map(text_of).collect();
        assert_eq!(texts, ["waited", "second", "up"]);

        agent.state.queue = vec![user("alone")];
        let outputs: Vec<_> = agent.run_queue_stream().collect().await;
        assert!(outputs.iter().all(Result::is_ok));
        let texts: Vec<_> = agent.history()[4..].iter().map(text_of).collect();
        assert_eq!(texts, ["alone", "again"]);
    }

    /// A tool made with its session is told the session that calls it, each its own.
    #[tokio::test]
    async fn test_a_tool_is_told_the_session_that_calls_it() {
        let whoami = ToolFunc::new_with_session(|_args, id, cx| {
            let value = Value::string(cx.session.clone());
            crate::tool::__private::value_to_stream(id, value)
        });
        let desc = ToolDescBuilder::new("whoami")
            .parameters(to_value!({"type": "object", "properties": {}}))
            .build();
        (default_provider().write().unwrap().tools).set((desc, whoami));

        for name in ["test-agent-whoami-a", "test-agent-whoami-b"] {
            let (_, mut spec) = scripted(name, [calls(&[("c1", "whoami")]), answer("done")]);
            spec.tools.push("whoami".to_owned());
            let mut agent = AgentRuntime::try_new(spec).await.unwrap();
            let outputs: Vec<_> = agent.run(user("who")).map(Result::unwrap).collect().await;
            let told = outputs[1].message.contents[0].as_value().unwrap();
            assert_eq!(told.as_str(), Some(agent.state.id.as_str()));
        }
    }

    #[tokio::test]
    async fn test_a_given_system_message_is_kept() {
        let name = "test-agent-system";
        let (_, spec) = scripted(name, []);
        let state = AgentState::new()
            .with_history([Message::new(Role::System).with_contents([Part::text("Mine.")])]);
        let agent = AgentRuntime::try_with_state(spec, state, None)
            .await
            .unwrap();
        assert_eq!(agent.history().len(), 1);
        assert_eq!(text_of(&agent.history()[0]), "Mine.");
    }

    #[tokio::test]
    async fn test_no_instruction_and_no_sandbox_leave_nothing_to_seed() {
        let (_, mut spec) = scripted("test-agent-bare", []);
        spec.instruction = None;
        spec.tools.clear();
        let agent = AgentRuntime::try_new(spec).await.unwrap();
        assert!(agent.history().is_empty());
        assert!(agent.tool_descs.is_empty(), "no sandbox, no sandbox tools");
    }

    #[tokio::test]
    async fn test_the_instruction_goes_before_a_given_history() {
        let (_, spec) = scripted("test-agent-seeded", []);
        let state = AgentState::new().with_history([user("hello"), user("again")]);
        let agent = AgentRuntime::try_with_state(spec, state, None)
            .await
            .unwrap();
        assert_eq!(
            roles(agent.history()),
            [Role::System, Role::User, Role::User]
        );
        assert_eq!(text_of(&agent.history()[0]), "Be brief.");
    }

    /// A session's file tools change a file only as the session read it: an edit of a file not
    /// read is an error result, one after a read goes through, and what the session remembers
    /// of its files is in its state, for the next turn to go by.
    #[tokio::test]
    async fn test_a_file_is_edited_only_after_it_is_read() {
        let call = |id: &str, name: &str, args: Value| {
            Ok(MessageOutput {
                message: Message::new(Role::Assistant)
                    .with_tool_calls([Part::function(id, name, args)]),
                finish_reason: FinishReason::ToolCall {},
                usage: None,
            })
        };
        const PATH: &str = "/work/read-first.txt";
        let edit = |id: &str, old: &str, new: &str| {
            let args = to_value!({"path": PATH, "old_string": old, "new_string": new});
            call(id, "edit", args)
        };
        let script = [
            edit("c1", "one", "two"),
            call("c2", "read", to_value!({"path": PATH})),
            edit("c3", "one", "two"),
            edit("c4", "two", "three"),
            answer("done"),
            edit("c5", "three", "four"),
            answer("done"),
        ];
        let (_, spec) = scripted("test-agent-read-first", script);
        let spec = spec.sandbox(SandboxSpec::new(virtx::Recipe::new("python:3.12-slim")));
        let sandbox = crate::test_sandbox().await;
        crate::console::write(&sandbox, PATH, "one\n")
            .await
            .unwrap();
        let state = AgentState::new();
        let mut agent = (AgentRuntime::try_with_state(spec.clone(), state, Some(sandbox.clone())))
            .await
            .unwrap();
        let ran: Vec<_> = agent.run("go").collect().await;
        assert!(ran.iter().all(Result::is_ok), "{ran:?}");

        let result = |agent: &AgentRuntime, id: &str| {
            let of = |m: &&Message| m.role == Role::Tool && m.id.as_deref() == Some(id);
            let result = agent.history().iter().find(of).unwrap();
            serde_json::to_string(&result.contents).unwrap()
        };
        assert!(
            result(&agent, "c1").contains("it was not read"),
            "{}",
            result(&agent, "c1")
        );
        for id in ["c3", "c4"] {
            assert!(
                result(&agent, id).contains("\"ok\":true"),
                "{}",
                result(&agent, id)
            );
        }
        let read = String::from_utf8(crate::console::read(&sandbox, PATH).await.unwrap());
        assert_eq!(read.unwrap(), "three\n");
        let seen = &agent.state.files["work/read-first.txt"];
        assert_eq!(seen.read_by.as_deref(), Some("c4"));

        // Another changes it; the session's next turn, from its state, finds that.
        crate::console::write(&sandbox, PATH, "three and more\n")
            .await
            .unwrap();
        let state = agent.state.clone();
        let mut agent = (AgentRuntime::try_with_state(spec, state, Some(sandbox.clone())))
            .await
            .unwrap();
        let ran: Vec<_> = agent.run("again").collect().await;
        assert!(ran.iter().all(Result::is_ok), "{ran:?}");
        assert!(
            result(&agent, "c5").contains("it changed since"),
            "{}",
            result(&agent, "c5")
        );
        assert!(agent.state.files.is_empty());
    }

    /// A sandbox brings its tools without the spec naming them, and the agent runs in it.
    #[tokio::test]
    async fn test_a_sandbox_is_worked_in() {
        let (_, spec) = scripted("test-agent-sandbox", []);
        let spec = spec.sandbox(SandboxSpec::new(virtx::Recipe::new("python:3.12-slim")));
        let sandbox = crate::test_sandbox().await;
        let agent = AgentRuntime::try_with_state(spec, AgentState::new(), Some(sandbox.clone()))
            .await
            .unwrap();
        assert_eq!(agent.state.sandbox_id.as_deref(), Some(sandbox.id()));
        assert!(agent.tool_descs.iter().any(|t| t.name == "shell"));
        assert!(!agent.spec().tools.contains(&"shell".to_owned()));

        let sandbox = agent.sandbox.as_ref().unwrap();
        let result = crate::console::exec(sandbox, ["sh", "-c", "echo ok"], None)
            .await
            .unwrap();
        assert_eq!(result.stdout, "ok\n");
    }

    /// A sandbox's abins are listed as skills, at the `SKILL.md` virtx puts beside them.
    #[tokio::test]
    async fn test_the_sandbox_abins_are_listed_as_skills() {
        let sandbox = crate::test_sandbox().await;
        let with_abin = sandbox
            .client()
            .create_sandbox(&virtx::SandboxCreateArgs::new("python:3.12-slim").abin("index"))
            .await
            .expect("making a sandbox with the index abin");
        let (_, spec) = scripted("test-agent-abins", []);
        let state = AgentState::new();
        let spec = spec.sandbox(SandboxSpec::new(virtx::Recipe::new("python:3.12-slim")));
        let agent = AgentRuntime::try_with_state(spec, state, Some(with_abin.clone()))
            .await
            .unwrap();
        with_abin.remove().await.ok();
        sandbox.remove().await.ok();

        let text = text_of(&agent.history()[0]);
        assert!(text.starts_with("Be brief."), "{text}");
        assert!(
            text.contains("- `index` at /abin/skills/index/SKILL.md."),
            "{text}"
        );
    }

    /// A spec using a sandbox needs one given; one using none takes none.
    #[tokio::test]
    async fn test_a_spec_using_a_sandbox_needs_one() {
        let name = "test-agent-uses";
        let (_, spec) = scripted(name, []);
        let mut uses_sandbox = spec.clone();
        uses_sandbox.sandbox = Some(SandboxSpec::new(virtx::Recipe::new("python:3.12-slim")));
        let err = AgentRuntime::try_new(uses_sandbox).await.err().unwrap();
        assert!(err.to_string().contains("uses a sandbox"), "{err}");
        let sandbox = crate::test_sandbox().await;
        let state = AgentState::new();
        let err = AgentRuntime::try_with_state(spec, state, Some(sandbox.clone()))
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("uses none"), "{err}");
    }

    #[tokio::test]
    async fn test_a_missing_tool_fails_construction() {
        let name = "test-agent-missing-tool";
        let (_, spec) = scripted(name, []);
        let spec = spec.tool("nowhere");
        assert!(AgentRuntime::try_new(spec).await.is_err());
    }

    #[tokio::test]
    async fn test_a_failing_tool_factory_fails_construction() {
        let name = "test-agent-failing-factory";
        let (_, spec) = scripted(name, []);
        /// Describes `refusing`, and fails to make it.
        struct Refusing;
        impl ToolSet for Refusing {
            fn descs(&self) -> Vec<ToolDesc> {
                vec![ToolDescBuilder::new("refusing").build()]
            }
            fn make(&self, _name: &str) -> anyhow::Result<ToolFunc> {
                Err(anyhow::anyhow!("not today"))
            }
        }
        default_provider().write().unwrap().tools.set(Refusing);
        let spec = spec.tool("refusing");
        let err = AgentRuntime::try_new(spec).await.err().unwrap();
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
    async fn test_truncation_truncates_once_input_grows_past_its_limit() {
        let name = "test-agent-context";
        let (model, spec) = scripted(
            name,
            [
                with_input(calls(&[("c1", "echo")]), 10),
                with_input(answer("one"), 200),
                with_input(answer("two"), 10),
            ],
        );
        let spec = spec.truncation(TruncationPolicy {
            max_input_tokens: 100,
            preserve_recent_turns: 1,
            ..Default::default()
        });
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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
        let spec = spec.truncation(TruncationPolicy {
            max_input_tokens: 0,
            preserve_recent_turns: 1,
            ..Default::default()
        });
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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
            let spec = spec.truncation(TruncationPolicy {
                max_input_tokens: 100,
                preserve_recent_turns: preserve,
                ..Default::default()
            });
            let mut agent = AgentRuntime::try_new(spec).await.unwrap();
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
    async fn test_truncation_replaces_old_images_at_the_start_of_a_turn() {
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
        let spec = spec.truncation(TruncationPolicy {
            max_images: 2,
            preserve_recent_images: 1,
            ..Default::default()
        });
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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
    async fn test_images_are_capped_at_the_default_policy() {
        let name = "test-agent-images-default";
        let default = TruncationPolicy::default();
        let shots: Vec<_> = (0..=default.max_images)
            .map(|n| calls(&[(&format!("c{n}"), "shot")]))
            .collect();
        let (model, spec) = scripted(
            name,
            shots.into_iter().chain([answer("one"), answer("two")]),
        );
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
        assert_eq!(&agent.spec().truncation, &default);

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
        let spec = spec.truncation(TruncationPolicy {
            max_images: 1,
            preserve_recent_images: 0,
            ..Default::default()
        });
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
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
        default_provider().write().unwrap().tools.set((
            ToolDescBuilder::new("big_shot")
                .parameters(to_value!({"type": "object", "properties": {}}))
                .build(),
            tool_func!(|_args: Value, id: String| -> Message {
                Message::new(Role::Tool)
                    .with_contents([big_png()])
                    .with_id(id)
            }),
        ));
        let spec = spec.tool("big_shot");
        let mut agent = AgentRuntime::try_new(spec).await.unwrap();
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
            let spec = spec.truncation(TruncationPolicy {
                max_input_tokens: 100,
                preserve_recent_turns: 1,
                max_images: 1,
                preserve_recent_images: 0,
            });
            let mut agent = AgentRuntime::try_new(spec).await.unwrap();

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
        let mut agent =
            AgentRuntime::try_with_state(spec.clone().memory(&*folder), AgentState::new(), None)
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
        let agent = AgentRuntime::try_with_state(spec.memory(&*folder), AgentState::new(), None)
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
            AgentRuntime::try_with_state(spec.memory(&*blocked), AgentState::new(), None)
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
        let spec = spec.tools(["memory"]).memory(&*folder);
        let e = AgentRuntime::try_with_state(spec, AgentState::new(), None)
            .await
            .err()
            .expect("refused");
        assert!(e.to_string().contains("`memory` tool"), "{e}");
        assert!(!folder.exists());
    }
}
