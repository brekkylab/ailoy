from collections.abc import AsyncIterable, Awaitable, Callable
from os import PathLike
from types import TracebackType
from typing import Any, Generic, Literal, Protocol, Self, TypeVar

from virtx import Sandbox

from .types import (
    AgentSpec,
    Backend,
    LangModelOptions,
    LangModelServer,
    Message,
    MessageDeltaOutput,
    MessageOutput,
    ServiceTier,
    ThinkingEffort,
    ToolCall,
    ToolDesc,
    Value,
    WebSearchEngine,
)

_T = TypeVar("_T")
_Path = str | PathLike[str]

class AiloyError(Exception): ...

class ToolVerdict:
    """A pre-hook's say over a tool call: allow it, or deny it with a reason."""

    @staticmethod
    def allow() -> ToolVerdict:
        """Let the call run."""
        ...
    @staticmethod
    def deny(reason: str) -> ToolVerdict:
        """Refuse the call; the model gets ``reason`` as the result."""
        ...
    @property
    def reason(self) -> str | None:
        """Why the call is refused, or ``None`` when it is allowed."""
        ...

class TurnVerdict:
    """A turn hook's say over whether the turn goes on."""

    @staticmethod
    def proceed() -> TurnVerdict:
        """Ask the model again, with the tool results."""
        ...
    @staticmethod
    def end() -> TurnVerdict:
        """End the turn with the tool results, without a reply to them."""
        ...
    @property
    def ends(self) -> bool:
        """Whether the turn ends."""
        ...

class _ToolPreHookOfReply(Protocol):
    def __call__(
        self, call: ToolCall, context: Any, /, *, calls: list[ToolCall]
    ) -> ToolVerdict | None | Awaitable[ToolVerdict | None]: ...

#: A pre-hook: given the call and the run's ``context``, return ``ToolVerdict.deny(reason)`` to
#: refuse the call, or ``ToolVerdict.allow()`` / ``None`` to let it run. One that raises refuses
#: the call. May be a coroutine. One with a parameter ``calls`` is also given, as ``calls=``, every
#: call of the model's reply, this one included, in the model's order.
ToolPreHook = (
    Callable[[ToolCall, Any], ToolVerdict | None | Awaitable[ToolVerdict | None]] | _ToolPreHookOfReply
)
#: A post-hook: given the call, its result, and the run's ``context``, return a message to put in
#: the result's place, or ``None`` to keep it. One that raises withholds it from the
#: model, which gets an error instead. May be a coroutine.
ToolPostHook = Callable[[ToolCall, Message, Any], Message | None | Awaitable[Message | None]]
#: A turn hook, asked each time every call of the model's reply has its result, so any number of
#: times in a turn: given the turn's messages so far, from its query to those results, and the run's
#: ``context``, return ``TurnVerdict.end()`` to end the turn, or ``TurnVerdict.proceed()`` /
#: ``None`` to ask the model again. One that raises ends the turn with its error. May be a coroutine.
TurnHook = Callable[[list[Message], Any], TurnVerdict | None | Awaitable[TurnVerdict | None]]

class AgentBuilder:
    """Filled in place and emptied by ``build()``. Every setter returns this builder."""

    def __init__(self, model: str) -> None: ...
    def instruction(self, instruction: str) -> Self: ...
    def tool(self, desc: ToolDesc) -> Self: ...
    def tools(self, descs: list[ToolDesc]) -> Self: ...
    def tool_pre_hook(self, hook: ToolPreHook) -> Self: ...
    def tool_post_hook(self, hook: ToolPostHook) -> Self: ...
    def turn_hook(self, hook: TurnHook) -> Self: ...
    def web_search_tool(self, engines: list[WebSearchEngine] | None = None) -> Self: ...
    def web_fetch_tool(self) -> Self: ...
    def history(self, history: list[Message]) -> Self: ...
    def sandbox(self, sandbox: Sandbox) -> Self: ...
    def browser(
        self,
        *,
        user_browser: Literal[
            "chrome", "chrome-beta", "chrome-dev", "chrome-canary", "chromium", "edge", "brave"
        ]
        | _Path
        | None = None,
        careful: bool = True,
        start_url: str | None = None,
        isolated: bool = False,
        headless: bool = False,
        executable: _Path | None = None,
        profile: _Path | None = None,
        private_network: bool = False,
    ) -> Self:
        """A browser the agent drives with its ``browser_*`` tools over CDP from this process
        rather than the console: the person's own, or with ``isolated`` one of the agent's own.

        ``isolated`` starts a browser on first use and closes it with the agent: in a window
        unless ``headless``; ``executable`` if given, else a Chromium-based browser installed
        here (Chrome, Chromium, Edge or Brave); on the user data directory ``profile`` if given,
        so sign-ins last, else a fresh one. It opens only pages of the public internet, unless
        ``private_network`` lets it open those on this machine (``localhost``) and its private
        network, as to test a site under development.

        The person's own needs remote debugging on (in Chrome 144 or later, the default, at
        ``chrome://inspect/#remote-debugging``), and asks the person before it lets the agent
        in. ``user_browser`` names which, or gives any other's user data directory as a path;
        with none, it is whichever turned remote debugging on last.

        ``careful`` tells the agent to use sites as a person would, so sites checking for bots
        are less likely to turn it away.

        ``start_url`` is the page the agent's tab opens on.
        """
        ...
    def memory(self, dir: _Path, *, limit: int | None = None) -> Self:
        """Keep short notes on the user in ``MEMORY.md`` in the folder ``dir`` on this host,
        which the system message shows as they were at ``build()``, and give the ``memory``
        tool to change them. ``limit`` bounds the file in characters (3,000 by default)."""
        ...
    def skill(self, dir: str) -> Self: ...
    def context_manager(
        self,
        max_input_tokens: int | None = None,
        preserve_recent_turns: int | None = None,
        max_images: int | None = None,
        preserve_recent_images: int | None = None,
    ) -> Self: ...
    def thinking_effort(self, effort: ThinkingEffort) -> Self: ...
    def output_schema(self, schema: dict[str, Value]) -> Self: ...
    def openai_options(self, *, service_tier: ServiceTier | None = None) -> Self: ...
    async def build(self) -> Agent: ...

class AgentRun(Generic[_T]):
    """One turn, iterated with ``async for``. Nothing runs until it is iterated."""

    def __aiter__(self) -> Self: ...
    async def __anext__(self) -> _T: ...
    async def aclose(self) -> None:
        """End the turn where it stands, cancelling what it waits on, and return once the coroutines
        cancelled have cleaned up. Called by one of those, as by a tool that ends its own turn, it
        does not wait for them. Cancelling the task that waits for the next output ends the turn
        too, without waiting."""
        ...

class Agent:
    @staticmethod
    async def from_spec(
        spec: AgentSpec,
        *,
        history: list[Message] | None = None,
        sandbox: Sandbox | None = None,
    ) -> Agent: ...
    @property
    def history(self) -> list[Message]: ...
    async def start_browser(self) -> None:
        """Connect the browser now rather than on the agent's first use.

        This is when the browser asks the person, so call it while they are at their screen; a
        refusal raises. A no-op once connected. Raises during a turn.
        """
        ...
    def run(
        self, query: str | Message, *, context: Any = None
    ) -> AgentRun[MessageOutput]: ...
    def run_stream(
        self, query: str | Message, *, context: Any = None
    ) -> AgentRun[MessageDeltaOutput]: ...
    async def close(self) -> None: ...
    async def __aenter__(self) -> Self: ...
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...

class LangModel:
    """A model built from its desc, as an ``Agent`` builds one, run directly."""

    @staticmethod
    async def create(desc: str) -> LangModel: ...
    async def infer(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDesc] | None = None,
        options: LangModelOptions | None = None,
    ) -> MessageOutput: ...
    def infer_stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDesc] | None = None,
        options: LangModelOptions | None = None,
    ) -> AgentRun[MessageDeltaOutput]: ...

class CustomLangModel(Protocol):
    """A model of your own, as a factory given to ``set_lang_model_provider`` returns it.
    ``infer_stream`` is optional: without it, streaming gives ``infer``'s output as one delta."""

    def infer(
        self, messages: list[Message], tools: list[ToolDesc], options: LangModelOptions
    ) -> MessageOutput | Awaitable[MessageOutput]: ...

class StreamingCustomLangModel(CustomLangModel, Protocol):
    def infer_stream(
        self, messages: list[Message], tools: list[ToolDesc], options: LangModelOptions
    ) -> AsyncIterable[MessageDeltaOutput]: ...

LangModelFactory = Callable[[str, str | None], LangModel | CustomLangModel]

def set_lang_model_provider(
    org: str, provider: Backend | LangModelServer | LangModelFactory
) -> None: ...
def get_lang_model_provider(desc: str) -> Backend | Literal["custom"] | None: ...
def remove_lang_model_provider(org: str) -> bool: ...
def set_tool_provider(name: str, func: Callable[..., Any | Awaitable[Any]]) -> None: ...
def remove_tool_provider(name: str) -> bool: ...
def register_tool(desc: ToolDesc, func: Callable[..., Any | Awaitable[Any]]) -> ToolDesc:
    """Build the tool ``desc`` describes by calling ``func``, and hand ``desc`` back.

    A parameter of ``func`` named ``context`` gets the run's context, and one named ``cancelled`` a
    ``threading.Event`` set when the turn is stopped before ``func`` returned, unless ``desc`` has
    a parameter of that name.

    ``func`` returns JSON-compatible data, or a tool message (``{"role": "tool", "contents":
    [...]}``) whose parts, images included, the model gets as they are."""
    ...
async def register_mcp_stdio(prefix: str, command: str, args: list[str] = ...) -> list[ToolDesc]: ...
async def register_mcp_streamable_http(prefix: str, url: str) -> list[ToolDesc]: ...
def unregister_mcp(prefix: str) -> int: ...
