"""The shapes of the dicts ailoy's Python API takes and gives.

Each is the JSON form of the Rust type of the same name, as ``serde`` writes it — a
``TypedDict`` here only so that an editor can say what the keys are. Nothing checks a dict
against these at runtime; the Rust side does, when the dict arrives.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict, Union

Role = Literal["system", "user", "assistant", "tool"]

# Anything JSON can hold.
Value = Any


class TextPart(TypedDict):
    type: Literal["text"]
    text: str


class PartFunction(TypedDict):
    name: str
    arguments: Value


class FunctionPart(TypedDict):
    type: Literal["function"]
    id: str
    function: PartFunction


class ValuePart(TypedDict):
    type: Literal["value"]
    value: Value


class EmbeddedImage(TypedDict):
    type: Literal["embedded"]
    mime_type: str
    data: bytes


class UrlImage(TypedDict):
    type: Literal["url"]
    url: str


class ImagePart(TypedDict):
    type: Literal["image"]
    image: Union[EmbeddedImage, UrlImage]


Part = Union[TextPart, FunctionPart, ValuePart, ImagePart]


class Message(TypedDict):
    role: Role
    contents: list[Part]
    thinking: NotRequired[str]
    tool_calls: NotRequired[list[FunctionPart]]
    id: NotRequired[str]
    signature: NotRequired[str]


class FinishReason(TypedDict):
    """``{"type": "stop"}``, ``"length"``, ``"tool_call"``, or ``"refusal"`` with a
    ``reason``."""

    type: Literal["stop", "length", "tool_call", "refusal"]
    reason: NotRequired[str]


class TokenUsage(TypedDict):
    """``input_tokens`` is every token of input the call processed, cached or not;
    ``cache_creation_input_tokens`` and ``cache_read_input_tokens`` are the parts of it
    written to and read from a prompt cache."""

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: NotRequired[int]
    cache_read_input_tokens: NotRequired[int]


class MessageOutput(TypedDict):
    """What ``Agent.run`` yields: one complete message."""

    message: Message
    finish_reason: FinishReason
    usage: NotRequired[TokenUsage]


class PartDelta(TypedDict):
    """A piece of a part: ``text``, ``function``, ``value``, ``image`` or ``null``, with the
    fields of that part as far as they have arrived."""

    type: Literal["text", "function", "value", "image", "null"]
    text: NotRequired[str]


class MessageDelta(TypedDict):
    role: NotRequired[Role]
    contents: list[PartDelta]
    id: NotRequired[str]
    thinking: NotRequired[str]
    tool_calls: list[PartDelta]
    signature: NotRequired[str]


class MessageDeltaOutput(TypedDict):
    """What ``Agent.run_stream`` yields. A ``finish_reason`` marks the end of a message."""

    delta: MessageDelta
    finish_reason: FinishReason | None
    usage: TokenUsage | None


class ToolDesc(TypedDict):
    name: str
    description: NotRequired[str]
    parameters: Value
    returns: NotRequired[Value]


ThinkingEffort = Literal["low", "medium", "high"]


class LangModelOptions(TypedDict):
    thinking_effort: NotRequired[ThinkingEffort]
    output_schema: NotRequired[Value]


class TruncationPolicy(TypedDict):
    """How old tool results in the history are replaced by placeholders as each turn begins.
    A setting left out takes its default."""

    max_input_tokens: NotRequired[int]
    preserve_recent_turns: NotRequired[int]
    max_images: NotRequired[int]
    preserve_recent_images: NotRequired[int]


class SandboxSpec(TypedDict):
    """The sandbox each session works in. The rest is as virtx's ``POST /sandboxes/`` takes it,
    but a ``name``; ``{user}`` in a volume's name is the session's user."""

    image: dict[str, Any]
    """The recipe of its image, as virtx writes one, built where virtx has no image of it:
    ``{"v": 1, "base": "python:3.12-slim", "steps": [{"run": "pip install numpy"}]}``."""
    processes: NotRequired[list[list[str]]]
    """Commands started in the background once it is made, each an argv with no shell; none
    is waited on."""
    network: NotRequired[bool]
    ports: NotRequired[list[int | dict[str, Any]]]
    vcpus: NotRequired[int]
    memory_mib: NotRequired[int]
    disk_gib: NotRequired[int]
    gpu: NotRequired[bool]
    gpu_memory_mib: NotRequired[int]
    volumes: NotRequired[list[dict[str, Any]]]
    abins: NotRequired[list[str]]


class Memory(TypedDict):
    """A folder on this host whose ``MEMORY.md`` the agent keeps notes on the user in, and how
    many characters the file may hold (3,000 by default)."""

    dir: str
    limit: NotRequired[int]


class AgentSpec(TypedDict):
    model: str
    instruction: NotRequired[str]
    tools: NotRequired[list[str]]
    model_options: NotRequired[LangModelOptions]
    skills: NotRequired[list[str]]
    sandbox: NotRequired[SandboxSpec]
    truncation: NotRequired[TruncationPolicy]
    memory: NotRequired[Memory]


Backend = Literal["cli", "api", "bedrock", "openrouter", "self-hosted"]


class LangModelServer(TypedDict):
    """The ``self-hosted`` backend on a server of your own, given to
    ``set_lang_model_provider`` in place of a backend's name. A model keeps its name; the id
    the server is sent is the one ``models`` maps the name to, else the one the server lists
    that equals ``<org>/<name>`` or ``<name>`` alone, ignoring case, else ``<org>/<name>`` as
    it is."""

    backend: Literal["self-hosted"]
    base_url: str
    api_key: NotRequired[str]
    models: NotRequired[dict[str, str]]

WebSearchProvider = Literal["web", "brave", "tavily", "exa", "naver"]

__all__ = [
    "AgentSpec",
    "Backend",
    "EmbeddedImage",
    "FinishReason",
    "FunctionPart",
    "ImagePart",
    "LangModelOptions",
    "LangModelServer",
    "Memory",
    "Message",
    "MessageDelta",
    "MessageDeltaOutput",
    "MessageOutput",
    "Part",
    "PartDelta",
    "PartFunction",
    "Role",
    "TextPart",
    "ThinkingEffort",
    "TokenUsage",
    "ToolDesc",
    "SandboxSpec",
    "TruncationPolicy",
    "UrlImage",
    "Value",
    "ValuePart",
    "WebSearchProvider",
]
