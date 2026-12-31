import signal
import threading
from collections.abc import Callable

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_harness.agent import Agent, RunLimits, StopReason
from jarvis_harness.events import Event, EventType, MemoryStore
from jarvis_harness.messages import ToolMessage, Usage, UserMessage
from jarvis_harness.model import ModelError, ModelLimits, request_size
from jarvis_harness.tools import Tool, tool


def make_tool(name: str, function: Callable[..., str]) -> Tool:
    return tool(function, name=name, description=name)


def make_agent(model: FakeModel, *tools: Tool, store: MemoryStore | None = None) -> Agent:
    return Agent(model, store or MemoryStore(), system_prompt="Be brief.", tools=tools)


def test_answer_without_tools_takes_one_model_call() -> None:
    model = FakeModel(answer("Hello"))

    response = make_agent(model).run("Hi")

    assert response.text == "Hello"
    assert response.stop_reason is StopReason.ANSWERED
    assert response.model_calls == 1
    assert [message.role for message in model.requests[0]] == ["system", "user"]


def test_tool_result_is_sent_back_to_the_model() -> None:
    model = FakeModel(ask_tools(call("ping", id_="x1")), answer("Done"))

    response = make_agent(model, make_tool("ping", lambda: "pong")).run("Ping")

    assert model.requests[1][-1] == ToolMessage(tool_call_id="x1", name="ping", content="pong")
    assert [message.role for message in response.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [c.name for c in response.tool_calls] == ["ping"]
    assert response.usage == Usage(input_tokens=20, output_tokens=10)


def test_tools_run_at_the_same_time_and_results_keep_the_order_of_the_calls() -> None:
    both_running = threading.Barrier(2, timeout=5)
    second_done = threading.Event()

    def first() -> str:
        both_running.wait()
        second_done.wait(5)
        return "one"

    def second() -> str:
        both_running.wait()
        second_done.set()
        return "two"

    model = FakeModel(ask_tools(call("first", id_="1"), call("second", id_="2")), answer("Done"))
    agent = make_agent(model, make_tool("first", first), make_tool("second", second))

    agent.run("Go")

    assert [message.content for message in model.requests[1][-2:]] == ["one", "two"]


def test_one_failing_tool_does_not_affect_the_others() -> None:
    def fail() -> str:
        raise RuntimeError("broken")

    model = FakeModel(ask_tools(call("fail", id_="1"), call("ping", id_="2")), answer("Done"))
    agent = make_agent(model, make_tool("fail", fail), make_tool("ping", lambda: "pong"))

    assert agent.run("Go").text == "Done"

    failed, worked = model.requests[1][-2:]
    assert isinstance(failed, ToolMessage)
    assert failed.is_error
    assert failed.content == "RuntimeError: broken"
    assert worked.content == "pong"


def test_run_continues_until_the_model_answers() -> None:
    model = FakeModel(*[ask_tools(call("ping")) for _ in range(30)], answer("Done"))

    response = make_agent(model, make_tool("ping", lambda: "pong")).run("Go")

    assert response.text == "Done"
    assert response.model_calls == 31


def test_context_carries_the_conversation_to_the_next_run() -> None:
    model = FakeModel(answer("Hi Ana"), answer("Ana"))
    agent = make_agent(model)
    context = agent.new_context()

    agent.run("I am Ana", context)
    response = agent.run("Who am I?", context)

    assert [m.role for m in model.requests[1]] == ["system", "user", "assistant", "user"]
    assert response.messages[0] == UserMessage(content="Who am I?")
    assert len(response.messages) == 2


def test_runs_without_a_context_are_separate() -> None:
    model = FakeModel(answer("1"), answer("2"))
    agent = make_agent(model)

    agent.run("One")
    agent.run("Two")

    assert len(model.requests[1]) == 2


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [(1000, "reached its limit of 1,000 tokens"), (5, "no longer fits in the model")],
)
def test_a_cut_off_answer_is_explained(tokens: int, expected: str) -> None:
    usage = Usage(input_tokens=10, output_tokens=tokens)
    model = FakeModel(answer("Half an ans", "length").model_copy(update={"usage": usage}))
    model.server_limits = ModelLimits(context_tokens=4000)
    store = MemoryStore()

    response = make_agent(model, store=store).run("Hi")

    assert response.stop_reason is StopReason.CUT_OFF
    assert response.text == "Half an ans"
    assert expected in response.notice
    assert store.events[-1].data["notice"] == response.notice


def test_model_failure_ends_the_run_and_the_context_still_works() -> None:
    agent = make_agent(FakeModel(ModelError("offline"), answer("Back")))
    context = agent.new_context()

    failed = agent.run("Hi", context)

    assert failed.stop_reason is StopReason.MODEL_FAILED
    assert failed.text == "offline"
    assert agent.run("Hi again", context).text == "Back"


def test_ctrl_c_during_a_model_call_cancels_the_run() -> None:
    agent = make_agent(FakeModel(KeyboardInterrupt(), answer("Back")))
    context = agent.new_context()

    assert agent.run("Hi", context).stop_reason is StopReason.CANCELLED
    assert agent.run("Hi again", context).text == "Back"


class InterruptingStore(MemoryStore):
    """Presses Ctrl-C while an event of this type is being saved."""

    def __init__(self, type_: EventType) -> None:
        super().__init__()
        self._type: EventType | None = type_

    def write(self, event: Event) -> None:
        if event.type is self._type:
            self._type = None
            signal.raise_signal(signal.SIGINT)
        super().write(event)


OTHER_TESTS = (EventType.RUN_RESUMED, EventType.APPROVAL_NEEDED, EventType.CONTEXT_REDUCED)


@pytest.mark.parametrize("type_", [t for t in EventType if t not in OTHER_TESTS])
def test_ctrl_c_at_any_moment_leaves_a_chat_that_still_works(type_: EventType) -> None:
    if type_ is EventType.MODEL_FAILED:
        model = FakeModel(ModelError("offline"), answer("Back"))
    else:
        model = FakeModel(ask_tools(call("ping", id_="1"), call("ping", id_="2")), answer("Back"))
    store = InterruptingStore(type_)
    agent = make_agent(model, make_tool("ping", lambda: "pong"), store=store)
    context = agent.new_context()

    response = agent.run("Go", context)

    if type_ is not EventType.RUN_FINISHED:
        assert response.stop_reason is StopReason.CANCELLED
    assert context.open_calls == ()
    assert agent.load(context.id).messages == context.messages
    model = FakeModel(answer("Back"))
    assert make_agent(model, store=store).run("Hi again", context).text == "Back"
    assert agent.load(context.id).messages == context.messages


def test_every_input_and_output_is_logged() -> None:
    store = MemoryStore()
    model = FakeModel(ask_tools(call("ping", '{"x": 1}')), answer("Done"))

    def ping(x: int) -> str:
        return f"pong {x}"

    response = make_agent(model, make_tool("ping", ping), store=store).run("Go")

    assert [event.type for event in store.events] == [
        EventType.RUN_STARTED,
        EventType.MODEL_REQUESTED,
        EventType.MODEL_RESPONDED,
        EventType.TOOL_STARTED,
        EventType.TOOL_FINISHED,
        EventType.MODEL_REQUESTED,
        EventType.MODEL_RESPONDED,
        EventType.RUN_FINISHED,
    ]
    assert [event.seq for event in store.events] == list(range(1, 9))
    assert {event.run_id for event in store.events} == {response.run_id}

    data = [event.data for event in store.events]
    assert data[0]["input"] == "Go"
    assert data[1]["messages"] == 2
    assert data[1]["context_tokens"] == 16_384
    assert data[1]["max_tokens"] == model.max_tokens[0] == 4096
    assert data[1]["tools"] == [
        {
            "name": "ping",
            "description": "ping",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
                "additionalProperties": False,
            },
        }
    ]
    assert data[3]["arguments"] == '{"x": 1}'
    assert data[4]["content"] == "pong 1"
    assert data[5]["messages"] == 4
    assert data[5]["size"] == request_size(model.requests[1]) + int(str(data[5]["tools_size"]))
    assert "tools" not in data[5]  # They did not change.
    assert data[7]["text"] == "Done"


def test_two_tools_cannot_share_a_name() -> None:
    ping = make_tool("ping", lambda: "pong")

    with pytest.raises(ValueError, match="same name"):
        make_agent(FakeModel(), ping, ping)


def test_the_agent_recovers_from_a_bad_tool_call() -> None:
    def ping(x: int) -> str:
        return f"pong {x}"

    model = FakeModel(
        ask_tools(call("ping", '{"y": 1}')), ask_tools(call("ping", '{"x": 1}')), answer("Done")
    )

    response = make_agent(model, make_tool("ping", ping)).run("Go")

    assert response.text == "Done"
    assert model.requests[1][-1].content == (
        "Invalid arguments for ping: `x` is missing; `y` is not known. Known arguments: `x`."
    )
    assert model.requests[2][-1].content == "pong 1"


def test_a_slow_tool_is_stopped_at_its_time_limit_and_the_run_continues() -> None:
    release = threading.Event()

    def slow() -> str:
        release.wait(5)
        return "too late"

    model = FakeModel(ask_tools(call("slow", id_="1"), call("ping", id_="2")), answer("Done"))
    store = MemoryStore()
    agent = Agent(
        model,
        store,
        system_prompt="",
        tools=[make_tool("slow", slow), make_tool("ping", lambda: "pong")],
        tool_timeout_seconds=0.05,
    )

    response = agent.run("Go")
    release.set()

    assert response.text == "Done"
    late, worked = model.requests[1][-2:]
    assert "no result within 0.05 seconds" in late.content
    assert worked.content == "pong"
    finished = [e.data for e in store.events if e.type is EventType.TOOL_FINISHED]
    assert [data["is_error"] for data in finished] == [False, True]


def run_with_limits(limits: RunLimits) -> tuple[StopReason, str, FakeModel]:
    model = FakeModel(ask_tools(call("ping")), ask_tools(call("ping")), answer("Done"))
    agent = Agent(
        model,
        MemoryStore(),
        system_prompt="",
        tools=[make_tool("ping", lambda: "pong")],
        limits=limits,
    )
    response = agent.run("Go")
    return response.stop_reason, response.text, model


def test_a_run_ends_with_a_clear_reason_at_its_token_limit() -> None:
    # Each fake reply uses 15 tokens.
    reason, text, model = run_with_limits(RunLimits(tokens=30))

    assert reason is StopReason.TOKEN_LIMIT
    assert text == "I stopped: this run used 30 tokens and its limit is 30."
    assert len(model.requests) == 2


def test_a_run_ends_with_a_clear_reason_at_its_time_limit() -> None:
    reason, text, model = run_with_limits(RunLimits(seconds=0.000001))

    assert reason is StopReason.TIME_LIMIT
    assert "limit of 1e-06 s" in text
    assert len(model.requests) == 1


def test_an_answer_is_kept_even_if_it_goes_over_the_limit() -> None:
    agent = Agent(
        FakeModel(answer("Hello")), MemoryStore(), system_prompt="", limits=RunLimits(tokens=1)
    )

    assert agent.run("Hi").stop_reason is StopReason.ANSWERED


def test_a_chat_can_continue_after_a_limit() -> None:
    model = FakeModel(ask_tools(call("ping")), answer("Back"))
    agent = Agent(
        model,
        MemoryStore(),
        system_prompt="",
        tools=[make_tool("ping", lambda: "pong")],
        limits=RunLimits(tokens=10),
    )
    context = agent.new_context()

    assert agent.run("Go", context).stop_reason is StopReason.TOKEN_LIMIT
    assert agent.run("Hi again", context).text == "Back"


def test_an_empty_answer_is_explained() -> None:
    response = make_agent(FakeModel(answer(" "))).run("Hi")

    assert response.stop_reason is StopReason.ANSWERED
    assert "empty answer" in response.notice
