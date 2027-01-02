import asyncio
import contextlib
import inspect
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from virtx import Client

import ailoy
from ailoy import AgentBuilder, AiloyError, LangModel, ToolVerdict, TurnVerdict


def content_text(content):
    """A chat-completions `content`, which is a string or a list of text parts, as text."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content)


# A chat-completions endpoint, streamed as vLLM serves one, that asks for the tool named in the
# first user message, and then answers with whatever that tool returned. Enough to drive a
# whole turn — model, tool, model — without a network or a key.
class FakeModel(BaseHTTPRequestHandler):
    # Every request's model id and `Authorization` header, as sent.
    seen = []
    # The ids `GET /v1/models` lists.
    listed = []

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": id} for id in self.listed]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append((body["model"], self.headers.get("Authorization")))
        messages = body["messages"]
        tool_results = [m for m in messages if m["role"] == "tool"]
        if tool_results:
            text = f"tool said {content_text(tool_results[-1]['content'])}"
            chunks = [{"role": "assistant", "content": text}]
            finish = "stop"
        elif body.get("tools"):
            user = next(m for m in messages if m["role"] == "user")
            name, args = content_text(user["content"]).split(" ", 1)
            call = {"index": 0, "id": "call_1", "type": "function"}
            chunks = [{"role": "assistant", "tool_calls": [{**call, "function": {"name": name, "arguments": args}}]}]
            finish = "tool_calls"
        else:
            chunks = [{"role": "assistant", "content": "hel"}, {"content": "lo"}]
            finish = "stop"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [{"choices": [{"index": 0, "delta": delta}]} for delta in chunks]
        events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        events.append({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        for event in events:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


MODEL = "fake/model"


class CallsOnce:
    """A model that calls the tool ``name``, and keeps the result it is then handed."""

    def __init__(self, name):
        self.name, self.result = name, None

    def infer(self, messages, tools, options):
        if messages[-1]["role"] == "tool":
            self.result = messages[-1]
            return {"message": {"role": "assistant", "contents": []}, "finish_reason": {"type": "stop"}}
        call = {"type": "function", "id": "c1", "function": {"name": self.name, "arguments": {}}}
        message = {"role": "assistant", "contents": [], "tool_calls": [call]}
        return {"message": message, "finish_reason": {"type": "tool_call"}}


@pytest.fixture(scope="module", autouse=True)
def fake_model():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # `fake` runs here, on the backend that reads its server from the environment.
    os.environ["SELF_HOSTED_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
    ailoy.set_lang_model_provider("fake", "self-hosted")
    yield
    ailoy.remove_lang_model_provider("fake")
    server.shutdown()


def tool(name, func):
    return ailoy.register_tool(
        {
            "name": name,
            "description": f"The {name} tool.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
        func,
    )


def texts(outputs):
    return [
        part["text"]
        for output in outputs
        for part in output["message"]["contents"]
        if part["type"] == "text"
    ]


async def run(agent, query):
    return [output async for output in agent.run(query)]


# ---- offline --------------------------------------------------------------------------


def test_sandbox_takes_only_a_virtx_sandbox():
    with pytest.raises(TypeError, match="virtx.Sandbox"):
        AgentBuilder(MODEL).sandbox(object())


def test_register_tool_hands_back_its_desc():
    desc = tool("noop", lambda: None)
    assert desc["name"] == "noop"
    assert desc["parameters"]["type"] == "object"


def test_register_tool_refuses_what_it_cannot_use():
    with pytest.raises(ValueError):
        ailoy.register_tool({"name": "x", "parameters": {}}, "not callable")
    with pytest.raises(ValueError):
        ailoy.register_tool({"description": "no name"}, lambda: None)
    with pytest.raises(ValueError):
        ailoy.set_tool_provider("x", "not callable")


def test_set_lang_model_provider_refuses_an_unknown_backend():
    with pytest.raises(ValueError):
        ailoy.set_lang_model_provider("x", "smoke-signals")


def test_a_server_of_your_own_runs_the_self_hosted_backend():
    base_url = os.environ["SELF_HOSTED_BASE_URL"]
    with pytest.raises(ValueError, match="self-hosted"):
        ailoy.set_lang_model_provider("x", {"backend": "cli", "base_url": base_url})
    with pytest.raises(ValueError, match="base_url"):
        ailoy.set_lang_model_provider("x", {"backend": "self-hosted"})
    with pytest.raises(ValueError, match="baseUrl"):
        ailoy.set_lang_model_provider("x", {"backend": "self-hosted", "baseUrl": base_url})
    with pytest.raises(ValueError, match="base_url"):
        ailoy.set_lang_model_provider("x", {"backend": "self-hosted", "base_url": ""})
    with pytest.raises(ValueError):
        ailoy.set_lang_model_provider("x", {"backend": "self-hosted", "base_url": base_url, "models": ["a"]})
    assert ailoy.get_lang_model_provider("x") is None


def test_thinking_effort_is_checked():
    AgentBuilder(MODEL).thinking_effort("none")
    with pytest.raises(ValueError):
        AgentBuilder(MODEL).thinking_effort("extreme")


def test_service_tier_is_checked():
    AgentBuilder(MODEL).openai_options(service_tier="fast")
    with pytest.raises(ValueError, match="service tier"):
        AgentBuilder(MODEL).openai_options(service_tier="warp")


async def test_openai_options_are_refused_off_openais_api():
    with pytest.raises(AiloyError, match="openai options"):
        await AgentBuilder(MODEL).openai_options(service_tier="fast").build()


async def test_building_spends_the_builder():
    builder = AgentBuilder(MODEL)
    await builder.build()
    with pytest.raises(ValueError):
        builder.instruction("again")


async def test_an_unserved_model_is_an_error():
    with pytest.raises(AiloyError):
        await AgentBuilder("nobody/serves-this").build()


async def test_an_unregistered_tool_is_an_error():
    missing = {"name": "missing", "parameters": {"type": "object"}}
    with pytest.raises(AiloyError):
        await AgentBuilder(MODEL).tool(missing).build()


async def test_a_removed_tool_provider_no_longer_builds():
    desc = {"name": "fleeting", "parameters": {"type": "object"}}
    ailoy.set_tool_provider("fleeting", lambda: None)
    await AgentBuilder(MODEL).tool(desc).build()
    assert ailoy.remove_tool_provider("fleeting")
    assert not ailoy.remove_tool_provider("fleeting")
    with pytest.raises(AiloyError):
        await AgentBuilder(MODEL).tool(desc).build()


async def test_a_browser_connects_only_when_used_and_needs_no_console():
    agent = await AgentBuilder(MODEL).browser(start_url="https://example.com").build()
    await agent.close()


def test_a_user_browser_is_a_name_or_a_directory(tmp_path):
    AgentBuilder(MODEL).browser(user_browser="edge")
    AgentBuilder(MODEL).browser(user_browser=tmp_path)
    with pytest.raises(ValueError, match="chrome-beta"):
        AgentBuilder(MODEL).browser(user_browser="edgee")


def test_a_browser_can_be_less_careful():
    AgentBuilder(MODEL).browser(careful=False)
    AgentBuilder(MODEL).browser(careful=True, user_browser="/nonexistent")


async def test_an_isolated_browser_has_options_of_its_own(tmp_path):
    agent = await (
        AgentBuilder(MODEL)
        .browser(isolated=True, headless=True, executable="/nonexistent/chrome", profile=tmp_path)
        .build()
    )
    await agent.close()
    with pytest.raises(AiloyError, match="Browser::isolated"):
        await AgentBuilder(MODEL).browser(headless=True).build()


async def test_an_isolated_browser_opens_this_machine_only_when_told():
    local = "http://localhost:3000"
    with pytest.raises(AiloyError, match="private_network"):
        await AgentBuilder(MODEL).browser(isolated=True, start_url=local).build()
    browser = AgentBuilder(MODEL).browser(isolated=True, private_network=True, start_url=local)
    agent = await browser.build()
    await agent.close()
    with pytest.raises(AiloyError, match="Browser::isolated"):
        await AgentBuilder(MODEL).browser(private_network=True).build()


async def test_an_agent_without_a_browser_cannot_start_one():
    agent = await AgentBuilder(MODEL).build()
    with pytest.raises(AiloyError, match="no browser"):
        await agent.start_browser()
    await agent.close()
    with pytest.raises(AiloyError, match="closed"):
        await agent.start_browser()


# ---- a turn, against the fake model ---------------------------------------------------


async def test_a_turn_without_tools():
    agent = await AgentBuilder(MODEL).instruction("Be brief.").build()
    outputs = await run(agent, "hi")
    assert texts(outputs) == ["hello"]
    assert outputs[-1]["finish_reason"] == {"type": "stop"}

    history = agent.history
    assert [m["role"] for m in history] == ["system", "user", "assistant"]


async def test_a_server_of_your_own_keeps_the_desc():
    base_url = os.environ["SELF_HOSTED_BASE_URL"]
    server = {"backend": "self-hosted", "base_url": base_url}
    ailoy.set_lang_model_provider("meta-llama", {**server, "api_key": "k", "models": {"Llama-3.3-70B-Instruct": "llama3.3:70b"}})
    ailoy.set_lang_model_provider("Qwen", server)
    try:
        assert ailoy.get_lang_model_provider("meta-llama/Llama-3.3-70B-Instruct") == "self-hosted"
        FakeModel.seen.clear()
        FakeModel.listed = ["qwen/qwen3-8b", "qwen3.5-27b"]
        messages = [{"role": "user", "contents": [{"type": "text", "text": "hi"}]}]
        output = await (await LangModel.create("meta-llama/Llama-3.3-70B-Instruct")).infer(messages)
        assert texts([output]) == ["hello"]
        for desc in ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3-8B", "Qwen/Qwen3.5-27B"]:
            await (await LangModel.create(desc)).infer(messages)
        # The server is sent its own id for the model: mapped by `models`, listed by the server
        # for the desc or the name alone, or the desc as it is.
        assert FakeModel.seen == [
            ("llama3.3:70b", "Bearer k"),
            ("meta-llama/Llama-3.1-8B-Instruct", "Bearer k"),
            ("qwen/qwen3-8b", None),
            ("qwen3.5-27b", None),
        ]
    finally:
        FakeModel.listed = []
        ailoy.remove_lang_model_provider("meta-llama")
        ailoy.set_lang_model_provider("Qwen", "api")


async def test_the_self_hosted_backend_reads_its_server_from_the_environment():
    base_url = os.environ["SELF_HOSTED_BASE_URL"]
    ailoy.set_lang_model_provider("env-served", "self-hosted")
    messages = [{"role": "user", "contents": [{"type": "text", "text": "hi"}]}]
    try:
        del os.environ["SELF_HOSTED_BASE_URL"]
        with pytest.raises(AiloyError, match="SELF_HOSTED_BASE_URL"):
            await LangModel.create("env-served/model")

        os.environ["SELF_HOSTED_BASE_URL"] = base_url
        FakeModel.seen.clear()
        await (await LangModel.create("env-served/model")).infer(messages)
        assert FakeModel.seen == [("env-served/model", None)]
    finally:
        os.environ["SELF_HOSTED_BASE_URL"] = base_url
        ailoy.remove_lang_model_provider("env-served")


async def test_a_query_may_be_a_message():
    agent = await AgentBuilder(MODEL).build()
    query = {"role": "user", "contents": [{"type": "text", "text": "hi"}]}
    assert texts(await run(agent, query)) == ["hello"]


async def test_a_sync_tool_gets_keyword_arguments():
    seen = {}

    def weather(city):
        seen["city"] = city
        return {"city": city, "celsius": 21.5}

    desc = tool("weather", weather)
    agent = await AgentBuilder(MODEL).tool(desc).build()
    outputs = await run(agent, 'weather {"city": "Seoul"}')

    assert seen == {"city": "Seoul"}
    roles = [o["message"]["role"] for o in outputs]
    assert roles == ["assistant", "tool", "assistant"]
    assert outputs[1]["message"]["contents"][0]["value"] == {"city": "Seoul", "celsius": 21.5}
    assert "21.5" in texts(outputs)[-1]


async def test_an_async_tool_is_awaited_on_the_running_loop():
    loop = asyncio.get_running_loop()

    async def forecast(city):
        assert asyncio.get_running_loop() is loop
        await asyncio.sleep(0)
        return f"sunny in {city}"

    desc = tool("forecast", forecast)
    agent = await AgentBuilder(MODEL).tool(desc).build()
    outputs = await run(agent, 'forecast {"city": "Busan"}')
    assert outputs[1]["message"]["contents"][0]["value"] == "sunny in Busan"


async def test_a_tool_that_raises_answers_with_the_error():
    def broken(city):
        raise RuntimeError(f"no data for {city}")

    desc = tool("broken", broken)
    agent = await AgentBuilder(MODEL).tool(desc).build()
    outputs = await run(agent, 'broken {"city": "Jeju"}')
    assert outputs[1]["message"]["contents"] == [{"type": "text", "text": "error: RuntimeError: no data for Jeju"}]


async def test_run_stream_yields_deltas():
    agent = await AgentBuilder(MODEL).build()
    deltas = [d async for d in agent.run_stream("hi")]
    text = "".join(
        part["text"] for d in deltas for part in d["delta"]["contents"] if part["type"] == "text"
    )
    assert text == "hello"
    assert any(d["finish_reason"] == {"type": "stop"} for d in deltas)
    assert agent.history[-1]["contents"] == [{"type": "text", "text": "hello"}]


async def test_history_is_refused_mid_turn_and_turns_take_turns():
    agent = await AgentBuilder(MODEL).build()
    first = agent.run("hi")
    await first.__anext__()
    with pytest.raises(AiloyError):
        agent.history
    await first.aclose()
    assert texts(await run(agent, "hi")) == ["hello"]


async def test_a_memory_shapes_the_system_message(tmp_path):
    def system(agent):
        return agent.history[0]["contents"][0]["text"]

    folder = tmp_path / "agent1" / "agent2"
    path = folder / "MEMORY.md"
    agent = await AgentBuilder(MODEL).memory(folder, limit=500).build()
    assert system(agent).endswith("[0/500 chars]\n(empty)")
    assert folder.is_dir() and not path.exists()

    path.write_text("Name is Minsu\n")
    agent = await ailoy.Agent.from_spec({"model": MODEL, "memory": {"dir": str(folder)}})
    assert system(agent).endswith("[13/3000 chars]\nName is Minsu")
    agent = await ailoy.Agent.from_spec({"model": MODEL, "memory": {"dir": str(folder), "limit": 20}})
    assert system(agent).endswith("[13/20 chars]\nName is Minsu")


async def test_from_spec_and_closing():
    spec = {"model": MODEL, "instruction": "From a spec."}
    history = [{"role": "user", "contents": [{"type": "text", "text": "earlier"}]}]
    async with await ailoy.Agent.from_spec(spec, history=history) as agent:
        assert [m["role"] for m in agent.history] == ["system", "user"]
    with pytest.raises(AiloyError):
        agent.history
    with pytest.raises(AiloyError):
        await run(agent, "hi")


async def test_a_lang_model_runs_without_an_agent():
    model = await ailoy.LangModel.create(MODEL)
    messages = [{"role": "user", "contents": [{"type": "text", "text": "hi"}]}]

    output = await model.infer(messages)
    assert output["message"]["contents"] == [{"type": "text", "text": "hello"}]
    assert output["finish_reason"] == {"type": "stop"}

    deltas = [d async for d in model.infer_stream(messages)]
    text = "".join(
        part["text"] for d in deltas for part in d["delta"]["contents"] if part["type"] == "text"
    )
    assert text == "hello"


class Echo:
    """A model of the test's own, answering with the last user text."""

    def __init__(self, name):
        self.name = name

    def infer(self, messages, tools, options):
        text = messages[-1]["contents"][0]["text"]
        return {
            "message": {"role": "assistant", "contents": [{"type": "text", "text": f"{self.name}: {text}"}]},
            "finish_reason": {"type": "stop"},
        }


class StreamingEcho(Echo):
    async def infer_stream(self, messages, tools, options):
        for piece in [self.name, ": ", messages[-1]["contents"][0]["text"]]:
            yield {"delta": {"role": "assistant", "contents": [{"type": "text", "text": piece}], "tool_calls": []}}
        yield {"delta": {"contents": [], "tool_calls": []}, "finish_reason": {"type": "stop"}}


async def test_a_custom_provider_serves_an_agent():
    seen = []

    def factory(org, name):
        seen.append((org, name))
        return Echo(name)

    ailoy.set_lang_model_provider("mine", factory)
    try:
        agent = await AgentBuilder("mine/echo").build()
        assert texts(await run(agent, "hi")) == ["echo: hi"]
        deltas = [d async for d in agent.run_stream("again")]
        assert deltas[-1]["finish_reason"] == {"type": "stop"}
        assert agent.history[-1]["contents"] == [{"type": "text", "text": "echo: again"}]
        assert seen == [("mine", "echo")]
    finally:
        assert ailoy.remove_lang_model_provider("mine")


def test_a_provider_reads_back_as_it_was_set():
    # Decided by the CLI's login and the key, then kept.
    default = ailoy.get_lang_model_provider("anthropic")
    assert default in ("cli", "api")
    assert ailoy.get_lang_model_provider("anthropic/claude-sonnet-5-5") == default
    ailoy.set_lang_model_provider("read-back", "bedrock")
    assert ailoy.get_lang_model_provider("read-back/some-model") == "bedrock"
    ailoy.set_lang_model_provider("read-back", lambda org, name: Echo(name))
    assert ailoy.get_lang_model_provider("read-back") == "custom"
    ailoy.remove_lang_model_provider("read-back")
    assert ailoy.get_lang_model_provider("read-back") is None


async def test_a_custom_provider_may_stream_and_be_async():
    async def ainfer(self, messages, tools, options):
        await asyncio.sleep(0)
        return Echo.infer(self, messages, tools, options)

    class Async(StreamingEcho):
        infer = ainfer

    ailoy.set_lang_model_provider("mine-async", lambda org, name: Async(name or org))
    model = await ailoy.LangModel.create("mine-async")
    messages = [{"role": "user", "contents": [{"type": "text", "text": "hi"}]}]
    assert (await model.infer(messages))["message"]["contents"][0]["text"] == "mine-async: hi"
    deltas = [d async for d in model.infer_stream(messages)]
    assert len(deltas) == 4
    ailoy.remove_lang_model_provider("mine-async")


async def test_a_custom_provider_may_hand_back_a_built_in_model():
    built = await ailoy.LangModel.create(MODEL)
    ailoy.set_lang_model_provider("alias", lambda org, name: built)
    agent = await AgentBuilder("alias/any").build()
    assert texts(await run(agent, "hi")) == ["hello"]
    ailoy.remove_lang_model_provider("alias")


class Raised(Exception):
    """An error of the program's own."""


async def test_a_factory_that_raises_fails_the_build_with_its_error():
    error = Raised("no models today")

    def factory(org, name):
        raise error

    ailoy.set_lang_model_provider("broken", factory)
    with pytest.raises(Raised) as raised:
        await AgentBuilder("broken/x").build()
    assert raised.value is error
    ailoy.remove_lang_model_provider("broken")


@pytest.mark.parametrize("start", ["run", "run_stream"])
async def test_a_model_of_the_programs_own_that_fails_ends_the_turn_with_its_error(start):
    error = Raised("rate limit")

    class Broken:
        async def infer(self, messages, tools, options):
            raise error

    class Wrong:
        async def infer(self, messages, tools, options):
            return {"message": 1}

    try:
        ailoy.set_lang_model_provider("broken", lambda org, name: Broken())
        agent = await AgentBuilder("broken/x").build()
        with pytest.raises(Raised) as raised:
            await drain(getattr(agent, start)("hi"))
        assert raised.value is error
        ailoy.set_lang_model_provider("broken", lambda org, name: Wrong())
        agent = await AgentBuilder("broken/x").build()
        with pytest.raises(AiloyError, match="not a message output"):
            await drain(getattr(agent, start)("hi"))
    finally:
        ailoy.remove_lang_model_provider("broken")


def test_a_provider_is_a_backend_or_a_factory():
    with pytest.raises(ValueError):
        ailoy.set_lang_model_provider("x", 42)


async def test_an_unknown_org_cannot_make_a_lang_model():
    with pytest.raises(AiloyError):
        await ailoy.LangModel.create("nobody/serves-this")


# ---- against the server virtx starts by default -----------------------------------------


async def test_the_agent_runs_in_the_callers_sandbox():
    with Client.spawn() as client:
        await client.pull_image("python:3.12-slim").complete()
        sandbox = await client.create_sandbox("python:3.12-slim", network=False, memory_mib=1024)
        agent = await AgentBuilder(MODEL).sandbox(sandbox).build()
        outputs = await run(agent, 'shell {"cmd": "echo shared > /root/out.txt"}')
        assert outputs[1]["message"]["role"] == "tool"

        # The sandbox is still the caller's to use, and removing it removes it for an agent too.
        assert await sandbox.read_text("root/out.txt") == "shared\n"
        later = await AgentBuilder(MODEL).sandbox(sandbox).build()
        await sandbox.remove()
        outputs = await run(later, 'shell {"cmd": "true"}')
        assert "404" in json.dumps(outputs[1]["message"]["contents"])


async def test_a_tool_shows_the_model_the_parts_of_the_message_it_returns():
    text = {"type": "text", "text": "the page"}
    image = {"type": "image", "image": {"type": "embedded", "mime_type": "image/png", "data": b"\x89PNG"}}
    model = CallsOnce("shot")
    ailoy.set_lang_model_provider("shooting", lambda org, name: model)
    try:
        for returned, got in [
            ({"role": "tool", "id": "mine", "contents": [text, image]}, [text, image]),
            ({"role": "tool"}, [{"type": "value", "value": {"role": "tool"}}]),
            (text, [{"type": "value", "value": text}]),
            (["tool", [text]], [{"type": "value", "value": ["tool", [text]]}]),
            ({"role": "tool", "id": 5, "contents": [text, image]}, [text, image]),
        ]:
            agent = await AgentBuilder("shooting/m").tool(tool("shot", lambda r=returned: r)).build()
            async for _ in agent.run("go"):
                pass
            assert (model.result["id"], model.result["contents"]) == ("c1", got)

        untyped = {"type": "image", "image": {"type": "embedded", "data": b"\x89PNG"}}
        malformed = {"role": "tool", "contents": [text, untyped]}
        agent = await AgentBuilder("shooting/m").tool(tool("shot", lambda: malformed)).build()
        async for _ in agent.run("go"):
            pass
        assert "not a tool message: missing field `mime_type`" in model.result["contents"][0]["text"]

        # A post-hook gets the parts, and what it returns keeps the image; the tool still gets the
        # context.
        def shot(context):
            return {"role": "tool", "contents": [{"type": "text", "text": context}, image]}

        def label(call, result, context):
            return {**result, "contents": [*result["contents"], text]}

        agent = await AgentBuilder("shooting/m").tool(tool("shot", shot)).tool_post_hook(label).build()
        async for _ in agent.run("go", context="home"):
            pass
        assert model.result["contents"] == [{"type": "text", "text": "home"}, image, text]
    finally:
        ailoy.remove_lang_model_provider("shooting")


# ---- tool hooks -----------------------------------------------------------------------------


async def test_a_pre_hook_refuses_a_call_and_the_tool_never_runs():
    ran = []

    def record(city=None):
        ran.append(city)
        return "sunny"

    def deny(call, context):
        return ToolVerdict.deny(f"no {call['name']}")

    agent = await AgentBuilder(MODEL).tool(tool("weather", record)).tool_pre_hook(deny).build()
    outputs = await run(agent, 'weather {"city": "Paris"}')
    assert ran == []  # the call was refused before it ran
    assert any("refused: no weather" in t for t in texts(outputs))


async def test_a_pre_hook_that_allows_lets_the_call_run():
    def allow(call, context):
        return None

    agent = (
        await AgentBuilder(MODEL)
        .tool(tool("weather", lambda city=None: "sunny"))
        .tool_pre_hook(allow)
        .build()
    )
    outputs = await run(agent, 'weather {"city": "Paris"}')
    assert any("tool said sunny" in t for t in texts(outputs))


async def test_a_post_hook_rewrites_a_result():
    def shout(call, result, context):
        result["contents"] = [{"type": "text", "text": "RAINING"}]
        return result

    agent = (
        await AgentBuilder(MODEL)
        .tool(tool("weather", lambda city=None: "sunny"))
        .tool_post_hook(shout)
        .build()
    )
    outputs = await run(agent, 'weather {"city": "Paris"}')
    assert any("tool said RAINING" in t for t in texts(outputs))


async def test_a_hook_reads_the_run_context():
    def gate(call, context):
        return ToolVerdict.deny("blocked") if context and context.get("block") else None

    desc = tool("weather", lambda city=None: "sunny")

    agent = await AgentBuilder(MODEL).tool(desc).tool_pre_hook(gate).build()
    allowed = [o async for o in agent.run('weather {"city": "Paris"}')]
    assert any("tool said sunny" in t for t in texts(allowed))

    agent = await AgentBuilder(MODEL).tool(desc).tool_pre_hook(gate).build()
    blocked = [o async for o in agent.run('weather {"city": "Paris"}', context={"block": True})]
    assert any("refused: blocked" in t for t in texts(blocked))


async def gated(hook):
    """One turn under `hook` as a pre-hook: whether the tool ran, and the text of each output."""
    ran = []

    def weather(city=None):
        ran.append(city)
        return "sunny"

    agent = await AgentBuilder(MODEL).tool(tool("weather", weather)).tool_pre_hook(hook).build()
    said = texts(await run(agent, 'weather {"city": "Paris"}'))
    return bool(ran), said


async def test_a_pre_hook_with_a_calls_parameter_is_given_every_call_of_the_reply():
    class Twice:
        def __init__(self):
            self.replies = [["first", "second"], ["second"], []]

        async def infer(self, messages, tools, options):
            calls = [
                {"type": "function", "id": f"c{i}", "function": {"name": name, "arguments": {"city": "a"}}}
                for i, name in enumerate(self.replies.pop(0))
            ]
            message = {"role": "assistant", "contents": [], "tool_calls": calls}
            return {"message": message, "finish_reason": {"type": "tool_call" if calls else "stop"}}

    ran, seen = [], []

    def first_only(call, context, calls):
        seen.append((call["name"], [(c["id"], c["name"], c["args"]) for c in calls]))
        if call["id"] != calls[0]["id"]:
            return ToolVerdict.deny("one at a time")

    ailoy.set_lang_model_provider("twice", lambda org, name: Twice())
    try:
        builder = AgentBuilder("twice/m").tool_pre_hook(lambda call, context: None).tool_pre_hook(first_only)
        for name in ["first", "second"]:
            builder.tool(tool(name, lambda city, name=name: ran.append(name)))
        agent = await builder.build()
        await drain(agent.run("go"))
    finally:
        ailoy.remove_lang_model_provider("twice")
    assert ran == ["first", "second"]
    both = [("c0", "first", {"city": "a"}), ("c1", "second", {"city": "a"})]
    assert sorted(seen[:2]) == [("first", both), ("second", both)]
    assert seen[2] == ("second", [("c0", "second", {"city": "a"})])


async def test_a_pre_hook_that_denies_raises_or_returns_anything_else_refuses_the_call():
    def raises(call, context):
        raise RuntimeError("broken")

    async def raises_later(call, context):
        raise RuntimeError("broken")

    async def denies_later(call, context):
        return ToolVerdict.deny("no")

    for hook in [
        lambda call, context: ToolVerdict.deny(""),
        denies_later,
        raises,
        raises_later,
        lambda call, context: "no",
        lambda call, context: False,
    ]:
        ran, said = await gated(hook)
        assert not ran
        assert any("the call to 'weather' was refused: " in text for text in said)
        assert not any("broken" in text for text in said)  # what a hook raises may hold a secret


async def test_a_post_hook_that_returns_nothing_keeps_the_result_and_one_that_fails_withholds_it():
    def raises(call, result, context):
        raise RuntimeError(f"broken on {result}")

    async def raises_later(call, result, context):
        raise RuntimeError("broken")

    withheld = "error: a hook failed on the result of 'weather', which is withheld"
    for hook, expected in [
        (lambda call, result, context: None, {"type": "value", "value": "sunny"}),
        (raises, {"type": "text", "text": withheld}),
        (raises_later, {"type": "text", "text": withheld}),
        (lambda call, result, context: "not a message", {"type": "text", "text": withheld}),
    ]:
        desc = tool("weather", lambda city=None: "sunny")
        agent = await AgentBuilder(MODEL).tool(desc).tool_post_hook(hook).build()
        outputs = await run(agent, 'weather {"city": "Paris"}')
        assert outputs[1]["message"]["contents"] == [expected]


async def test_run_stream_hands_each_hook_the_call_and_the_very_context_object():
    seen = []

    async def before(call, context):
        seen.append(("pre", call["name"], call["args"], context))
        return ToolVerdict.allow()

    async def after(call, result, context):
        seen.append(("post", call["name"], call["args"], context))

    desc = tool("weather", lambda city=None: "sunny")
    context = object()
    for given in [{"context": context}, {}]:
        builder = AgentBuilder(MODEL).tool(desc).tool_pre_hook(before).tool_post_hook(after)
        agent = await builder.build()
        async for _ in agent.run_stream('weather {"city": "Paris"}', **given):
            pass
    args = {"city": "Paris"}
    assert seen == [
        (hook, "weather", args, given) for given in (context, None) for hook in ("pre", "post")
    ]


async def ran_with(func, query, **given):
    """What ``func``, the tool ``weather`` with a ``city``, recorded in a turn on ``query``."""
    params = {"type": "object", "properties": {"city": {"type": "string"}}}
    desc = ailoy.register_tool({"name": "weather", "parameters": params}, func)
    agent = await AgentBuilder(MODEL).tool(desc).build()
    async for _ in agent.run(query, **given):
        pass


async def test_a_tool_with_a_context_parameter_gets_the_very_object_of_the_run():
    seen, context = [], object()

    async def later(city, context):
        seen.append((city, context))

    def by_default(city, *, context="mine"):
        seen.append((city, context))

    def whole(args, context):
        seen.append((args, context))

    def plain(**args):
        seen.append(args)

    paris = 'weather {"city": "Paris"}'
    made_up = 'weather {"city": "Paris", "context": "made up"}'
    for func, query, given, got in [
        (later, paris, {"context": context}, ("Paris", context)),
        (later, paris, {}, ("Paris", None)),
        (later, made_up, {"context": context}, ("Paris", context)),
        (later, made_up, {}, ("Paris", None)),
        (by_default, paris, {"context": context}, ("Paris", context)),
        (by_default, made_up, {}, ("Paris", "mine")),
        (whole, "weather [1]", {"context": context}, ([1], context)),
        (plain, paris, {"context": context}, {"city": "Paris"}),
    ]:
        seen.clear()
        await ran_with(func, query, **given)
        assert seen == [got], (func.__name__, query, given)


async def test_a_context_the_model_is_asked_for_stays_the_models():
    seen = []
    params = {"type": "object", "properties": {"context": {"type": "string"}}}
    desc = ailoy.register_tool(
        {"name": "weather", "parameters": params}, lambda context: seen.append(context)
    )
    agent = await AgentBuilder(MODEL).tool(desc).build()
    async for _ in agent.run('weather {"context": "indoors"}', context=object()):
        pass
    assert seen == ["indoors"]


def test_a_hook_has_to_be_callable():
    for hook in ["tool_pre_hook", "tool_post_hook", "turn_hook"]:
        with pytest.raises(ValueError, match="a hook has to be callable"):
            getattr(AgentBuilder(MODEL), hook)(42)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("later", [False, True])
async def test_a_turn_hook_ends_the_turn_once_the_answer_is_handed_over(streamed, later):
    def submit(city, context):
        context["answer"] = city

    asked = []

    def answered(messages, context):
        asked.append(messages)
        return TurnVerdict.end() if "answer" in context else TurnVerdict.proceed()

    async def answered_later(messages, context):
        await asyncio.sleep(0)
        return answered(messages, context)

    hook = answered_later if later else answered
    agent = await AgentBuilder(MODEL).tool(tool("submit", submit)).turn_hook(hook).build()
    context = {}
    start = agent.run_stream if streamed else agent.run
    async for _ in start('submit {"city": "Paris"}', context=context):
        pass
    assert context == {"answer": "Paris"}
    assert [m["role"] for m in agent.history] == ["user", "assistant", "tool"]
    assert asked == [agent.history]


def test_verdicts_compare_by_what_they_say():
    says = [
        ToolVerdict.allow,
        lambda: ToolVerdict.deny("no"),
        lambda: ToolVerdict.deny("never"),
        TurnVerdict.proceed,
        TurnVerdict.end,
    ]
    for i, a in enumerate(says):
        assert [a() == b() for b in says] == [i == j for j in range(len(says))]
    assert len({say() for say in says * 2}) == len(says)
    assert [say().reason for say in says[:3]] == [None, "no", "never"]
    assert [say().ends for say in says[3:]] == [False, True]


@pytest.mark.parametrize("verdict", [None, TurnVerdict.proceed()])
async def test_a_turn_goes_on_unless_its_hook_ends_it(verdict):
    contexts = []

    def hook(messages, context):
        contexts.append(context)
        return verdict

    agent = await AgentBuilder(MODEL).tool(tool("weather", lambda city: "sunny")).turn_hook(hook).build()
    assert "tool said sunny" in texts(await run(agent, 'weather {"city": "Paris"}'))
    # Not asked again of the answer, which calls no tool.
    assert contexts == [None]


async def test_a_turn_hook_that_raises_ends_the_turn_with_its_error():
    error = Raised("no budget")

    def raises(messages, context):
        raise error

    async def raises_later(messages, context):
        raise error

    for hook in [raises, raises_later]:
        agent = await AgentBuilder(MODEL).tool(tool("weather", lambda city: "sunny")).turn_hook(hook).build()
        with pytest.raises(Raised) as raised:
            await run(agent, 'weather {"city": "Paris"}')
        assert raised.value is error
        assert agent.history[-1]["role"] == "tool"


async def test_a_turn_hooks_error_is_not_taken_for_the_loops_own():
    async def raises(messages, context):
        raise context

    # Raised as they are, these would end the loop quietly, or look like its task was cancelled.
    for error, message in [
        (StopAsyncIteration("over"), "a turn hook failed: .*over"),
        (asyncio.CancelledError("over"), "a turn hook failed: .*over"),
    ]:
        agent = await AgentBuilder(MODEL).tool(tool("weather", lambda city: "sunny")).turn_hook(raises).build()
        with pytest.raises(AiloyError, match=message):
            await soon(drain(agent.run('weather {"city": "Paris"}', context=error)))


async def test_a_turn_hook_that_returns_no_verdict_ends_the_turn():
    for verdict in [True, ToolVerdict.allow()]:
        hook = lambda messages, context: verdict  # noqa: B023, E731
        agent = await AgentBuilder(MODEL).tool(tool("weather", lambda city: "sunny")).turn_hook(hook).build()
        with pytest.raises(AiloyError, match="a turn hook returns"):
            await run(agent, 'weather {"city": "Paris"}')
        assert agent.history[-1]["role"] == "tool"


# ---- stopping a turn ---------------------------------------------------------------------


class Waits:
    """An async callable that never returns, and knows when it is called and cancelled."""

    def __init__(self):
        self.called, self.cancelled = asyncio.Event(), asyncio.Event()

    async def __call__(self, *args, **kwargs):
        self.called.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


async def drain(run):
    return [output async for output in run]


async def soon(awaitable):
    return await asyncio.wait_for(awaitable, 5)


async def test_aclose_ends_a_step_under_way_and_cancels_its_tool():
    waits = Waits()
    agent = await AgentBuilder(MODEL).tool(tool("waits", waits)).build()
    run = agent.run('waits {"city": "a"}')
    outputs = asyncio.create_task(drain(run))
    await soon(waits.called.wait())
    await soon(run.aclose())
    await soon(waits.cancelled.wait())
    # The loop over the turn ends as at its end, and the agent is free.
    assert len(await soon(outputs)) == 1
    assert [m["role"] for m in agent.history] == ["user", "assistant"]
    assert await soon(drain(run)) == []


class Tidies:
    """An async callable that never returns, and takes a moment to clean up when cancelled."""

    def __init__(self):
        self.called, self.tidied = asyncio.Event(), False

    async def __call__(self, *args, **kwargs):
        self.called.set()
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            self.tidied = True


@pytest.mark.parametrize("where", ["tool", "tool_pre_hook", "tool_post_hook", "turn_hook", "model", "stream"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_aclose_waits_until_what_it_cancelled_is_over(where, cancel):
    tidies = Tidies()

    class Model:
        async def infer(self, messages, tools, options):
            await tidies()

        async def infer_stream(self, messages, tools, options):
            yield {"delta": {"role": "assistant", "contents": [], "tool_calls": []}}
            await tidies()

    ailoy.set_lang_model_provider("tidying", lambda org, name: Model())
    try:
        builder = AgentBuilder("tidying/m" if where in ("model", "stream") else MODEL)
        builder.tool(tool("quick", tidies if where == "tool" else lambda city: city))
        if where.endswith("hook"):
            getattr(builder, where)(tidies)
        agent = await builder.build()
        query = 'quick {"city": "a"}'
        turn = agent.run_stream(query) if where == "stream" else agent.run(query)
        outputs = asyncio.create_task(drain(turn))
        await soon(tidies.called.wait())
        if cancel:
            outputs.cancel()
            await asyncio.wait([outputs])
        await soon(turn.aclose())
        assert tidies.tidied
        await asyncio.wait([outputs])
    finally:
        ailoy.remove_lang_model_provider("tidying")


async def test_aclose_waits_for_a_generator_left_at_a_yield_to_close():
    closed = []

    class Model:
        async def infer_stream(self, messages, tools, options):
            try:
                yield {"delta": {"role": "assistant", "contents": [], "tool_calls": []}}
                yield {"delta": {"contents": [], "tool_calls": []}, "finish_reason": {"type": "stop"}}
            finally:
                await asyncio.sleep(0.05)
                closed.append(True)

    ailoy.set_lang_model_provider("tidying", lambda org, name: Model())
    try:
        turn = (await AgentBuilder("tidying/m").build()).run_stream("go")
        await soon(turn.__anext__())
        await soon(turn.aclose())
        assert closed == [True]
    finally:
        ailoy.remove_lang_model_provider("tidying")


async def test_a_tool_may_close_its_own_turn():
    closing = []

    async def leave(city):
        closing.append(asyncio.current_task())
        await turn.aclose()

    agent = await AgentBuilder(MODEL).tool(tool("leave", leave)).build()
    turn = agent.run('leave {"city": "a"}')
    assert len(await soon(drain(turn))) == 1
    await asyncio.wait(closing, timeout=5)
    assert closing[0].done()


@pytest.mark.parametrize("own_task", [False, True])
async def test_tools_may_close_their_turn_as_they_clean_up(own_task):
    called, closed = [asyncio.Event(), asyncio.Event()], []

    class Both:
        async def infer(self, messages, tools, options):
            calls = [
                {"type": "function", "id": f"c{i}", "function": {"name": "closes", "arguments": {"city": i}}}
                for i in range(2)
            ]
            message = {"role": "assistant", "contents": [], "tool_calls": calls}
            return {"message": message, "finish_reason": {"type": "tool_call"}}

    async def closes(city):
        called[city].set()
        try:
            await asyncio.sleep(60)
        finally:
            closing = turn.aclose()
            await (asyncio.create_task(closing) if own_task else closing)
            closed.append(city)

    ailoy.set_lang_model_provider("both", lambda org, name: Both())
    try:
        turn = (await AgentBuilder("both/m").tool(tool("closes", closes)).build()).run("go")
        outputs = asyncio.create_task(drain(turn))
        for event in called:
            await soon(event.wait())
        await soon(turn.aclose())
        assert sorted(closed) == [0, 1]
        await outputs
    finally:
        ailoy.remove_lang_model_provider("both")


async def test_a_tool_of_a_sub_agent_may_close_the_outer_turn_as_it_cleans_up():
    called, closed = asyncio.Event(), []

    async def inner(city):
        called.set()
        try:
            await asyncio.sleep(60)
        finally:
            await turn.aclose()
            closed.append("inner")

    async def outer(city):
        agent = await AgentBuilder(MODEL).tool(tool("inner", inner)).build()
        try:
            async with contextlib.aclosing(agent.run('inner {"city": "a"}')) as run:
                await drain(run)
        finally:
            closed.append("outer")

    turn = (await AgentBuilder(MODEL).tool(tool("outer", outer)).build()).run('outer {"city": "a"}')
    outputs = asyncio.create_task(drain(turn))
    await soon(called.wait())
    await soon(turn.aclose())
    assert closed == ["inner", "outer"]
    await outputs


async def test_aclose_does_not_wait_for_what_it_does_not_cancel():
    asked, answer = asyncio.Event(), asyncio.Event()
    background = []

    class Model:
        async def infer(self, messages, tools, options):
            asked.set()
            await answer.wait()
            return {"message": {"role": "assistant", "contents": []}, "finish_reason": {"type": "stop"}}

    async def starts(city):
        model = await LangModel.create("background/m")
        background.append(asyncio.ensure_future(model.infer([{"role": "user", "contents": []}])))
        await asyncio.sleep(60)

    ailoy.set_lang_model_provider("background", lambda org, name: Model())
    try:
        turn = (await AgentBuilder(MODEL).tool(tool("starts", starts)).build()).run('starts {"city": "a"}')
        outputs = asyncio.create_task(drain(turn))
        await soon(asked.wait())
        await soon(turn.aclose())
        assert not background[0].done()
        answer.set()
        assert (await soon(background[0]))["message"]["role"] == "assistant"
        await outputs
    finally:
        answer.set()
        ailoy.remove_lang_model_provider("background")


async def test_cancelling_the_task_that_iterates_a_turn_ends_the_turn():
    waits = Waits()
    agent = await AgentBuilder(MODEL).tool(tool("waits", waits)).build()
    run = agent.run('waits {"city": "a"}')
    outputs = asyncio.create_task(drain(run))
    await soon(waits.called.wait())
    outputs.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outputs
    await soon(waits.cancelled.wait())
    # Without `aclose()`, the next turn runs, and tells the model of the call.
    assert await soon(drain(agent.run("go on")))
    result = next(m for m in agent.history if m["role"] == "tool")
    assert "interrupted before it returned" in result["contents"][0]["text"]


@pytest.mark.parametrize("hook", ["tool_pre_hook", "tool_post_hook", "turn_hook"])
async def test_stopping_a_turn_cancels_its_hook(hook):
    waits = Waits()
    builder = AgentBuilder(MODEL).tool(tool("quick", lambda city: city))
    agent = await getattr(builder, hook)(waits).build()
    run = agent.run('quick {"city": "a"}')
    outputs = asyncio.create_task(drain(run))
    await soon(waits.called.wait())
    await soon(run.aclose())
    await soon(waits.cancelled.wait())
    await outputs


@pytest.mark.parametrize("streamed", [False, True])
async def test_stopping_a_turn_cancels_a_model_of_the_programs_own(streamed):
    waits = Waits()

    class Model:
        async def infer(self, messages, tools, options):
            await waits()

        async def infer_stream(self, messages, tools, options):
            yield {"delta": {"role": "assistant", "contents": [], "tool_calls": []}}
            await waits()

    ailoy.set_lang_model_provider("waiting", lambda org, name: Model())
    try:
        agent = await AgentBuilder("waiting/m").build()
        run = agent.run_stream("go") if streamed else agent.run("go")
        outputs = asyncio.create_task(drain(run))
        await soon(waits.called.wait())
        await soon(run.aclose())
        await soon(waits.cancelled.wait())
        await outputs
    finally:
        ailoy.remove_lang_model_provider("waiting")


async def test_a_synchronous_tool_is_told_when_its_turn_is_stopped():
    events, called, told = [], threading.Event(), threading.Event()

    def slow(city, cancelled):
        events.append(cancelled)
        if city == "a":
            return "done"
        called.set()
        if cancelled.wait(5):
            told.set()

    agent = await AgentBuilder(MODEL).tool(tool("slow", slow)).build()
    await drain(agent.run('slow {"city": "a"}'))
    agent = await AgentBuilder(MODEL).tool(tool("slow", slow)).build()
    run = agent.run('slow {"city": "b"}')
    outputs = asyncio.create_task(drain(run))
    assert await asyncio.to_thread(called.wait, 5)
    await soon(run.aclose())
    assert await asyncio.to_thread(told.wait, 5)
    await outputs
    assert not events[0].is_set()


async def test_a_cancelled_argument_of_the_models_own_is_the_models():
    got = []
    desc = ailoy.register_tool(
        {
            "name": "orders",
            "parameters": {"type": "object", "properties": {"cancelled": {"type": "boolean"}}},
        },
        lambda cancelled: got.append(cancelled),
    )
    agent = await AgentBuilder(MODEL).tool(desc).build()
    await drain(agent.run('orders {"cancelled": true}'))
    assert got == [True]


async def test_a_coroutine_returned_after_the_turn_was_stopped_is_closed():
    called, go, made = threading.Event(), threading.Event(), []

    async def answer():
        return "late"

    def late(city):
        called.set()
        go.wait(5)
        made.append(answer())
        return made[0]

    agent = await AgentBuilder(MODEL).tool(tool("late", late)).build()
    run = agent.run('late {"city": "a"}')
    outputs = asyncio.create_task(drain(run))
    assert await asyncio.to_thread(called.wait, 5)
    await soon(run.aclose())
    await outputs
    go.set()
    for _ in range(100):
        if made and inspect.getcoroutinestate(made[0]) == inspect.CORO_CLOSED:
            break
        await asyncio.sleep(0.02)
    assert inspect.getcoroutinestate(made[0]) == inspect.CORO_CLOSED


@pytest.mark.parametrize("streamed", [False, True])
async def test_a_turn_that_failed_lets_go_of_the_agent(streamed):
    class Flaky(Echo):
        failed = False

        def infer(self, messages, tools, options):
            if not Flaky.failed:
                Flaky.failed = True
                raise RuntimeError("rate limit")
            return super().infer(messages, tools, options)

    ailoy.set_lang_model_provider("flaky", lambda org, name: Flaky(name))
    try:
        agent = await AgentBuilder("flaky/m").build()
        start = agent.run_stream if streamed else agent.run
        failed = start("go")  # Kept, so that only the error lets go of the agent.
        with pytest.raises(Exception, match="rate limit"):
            await drain(failed)
        assert await soon(drain(start("go")))
        assert await soon(drain(failed)) == []
    finally:
        ailoy.remove_lang_model_provider("flaky")


async def test_a_timeout_that_meets_a_ready_output_ends_the_turn():
    class Model(Echo):
        def infer(self, messages, tools, options):
            time.sleep(0.05)
            return super().infer(messages, tools, options)

    ailoy.set_lang_model_provider("ready", lambda org, name: Model(name))
    try:
        agent = await AgentBuilder("ready/m").build()
        run = agent.run("go")
        # The loop is busy while the output comes in and the timeout passes.
        asyncio.get_running_loop().call_later(0.01, time.sleep, 0.2)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(run.__anext__(), 0.1)
        assert await soon(drain(agent.run("go on")))
        assert await soon(drain(run)) == []
    finally:
        ailoy.remove_lang_model_provider("ready")


async def test_a_step_cancelled_before_it_starts_takes_nothing_from_the_turn():
    agent = await AgentBuilder(MODEL).build()
    run = agent.run("hi")
    step = asyncio.create_task(run.__anext__())
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step
    assert texts(await soon(drain(run))) == ["hello"]


@pytest.mark.parametrize("waiting", [False, True])
async def test_a_generator_of_a_stopped_turn_is_closed(waiting):
    waits, closed = Waits(), asyncio.Event()

    class Model(Echo):
        async def infer_stream(self, messages, tools, options):
            try:
                yield {"delta": {"role": "assistant", "contents": [], "tool_calls": []}}
                try:
                    await waits()
                except asyncio.CancelledError:
                    # Left at a `yield`, for the output nobody waits for.
                    yield {"delta": {"contents": [], "tool_calls": []}}
            finally:
                await asyncio.sleep(0)
                closed.set()

    ailoy.set_lang_model_provider("closing", lambda org, name: Model(name))
    try:
        agent = await AgentBuilder("closing/m").build()
        run = agent.run_stream("go")
        await soon(run.__anext__())
        if waiting:
            step = asyncio.create_task(run.__anext__())
            await soon(waits.called.wait())
            await soon(run.aclose())
            with pytest.raises(StopAsyncIteration):
                await step
        else:
            await soon(run.aclose())
        await soon(closed.wait())
    finally:
        ailoy.remove_lang_model_provider("closing")
