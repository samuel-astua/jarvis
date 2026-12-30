"""What happens when the program stops at any point of a run."""

import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_harness.agent import (
    AfterCrash,
    Agent,
    AgentResponse,
    RunLimits,
    StopReason,
    UnknownOutcomeError,
)
from jarvis_harness.events import Event, EventStore, EventType, FileStore, MemoryStore, StoreError
from jarvis_harness.messages import Message, ToolCall
from jarvis_harness.model import ModelInfo, ModelLimits, ModelResponse, request_size
from jarvis_harness.postgres import PostgresStore
from jarvis_harness.tools import RequestId, Tool, tool


class Crash(BaseException):
    """Stands for the program being killed."""


class CrashingStore(MemoryStore):
    """Crashes when it should save an event, just before or just after saving it."""

    def __init__(self, number: int, *, saved: bool) -> None:
        super().__init__()
        self._number = number
        self._saved = saved

    def write(self, event: Event) -> None:
        crash = len(self.events) + 1 == self._number
        if not crash or self._saved:
            super().write(event)
        if crash:
            raise Crash


class RecordedModel:
    """Gives the replies stored in a run, and checks that it is asked the same things."""

    def __init__(self, events: Sequence[Event]) -> None:
        self.info = ModelInfo(name="recorded", base_url="http://recorded")
        self._requests = [e.data for e in events if e.type is EventType.MODEL_REQUESTED]
        self._replies = [e.data for e in events if e.type is EventType.MODEL_RESPONDED]

    def limits(self) -> ModelLimits:
        return ModelLimits(context_tokens=16_384)

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        max_tokens: int,
        think: bool | None = None,
    ) -> ModelResponse:
        number = len(self._requests) - len(self._replies)
        self._replies, reply = self._replies[1:], self._replies[0]
        request = self._requests[number]
        assert request["messages"] == len(messages)
        assert request["size"] == request_size(messages, tools)
        assert request["max_tokens"] == max_tokens
        return ModelResponse.model_validate(reply)


def make_tools(ran: list[str], *, safe: bool) -> list[Tool]:
    def one() -> str:
        """Do one."""
        ran.append("one")
        return "1"

    def two() -> str:
        """Do two."""
        ran.append("two")
        return "2"

    return [tool(one, safe_to_repeat=safe), tool(two, safe_to_repeat=safe)]


def run_again(_call: ToolCall, _request_id: str) -> AfterCrash:
    return AfterCrash.RUN_AGAIN


def skip(_call: ToolCall, _request_id: str) -> AfterCrash:
    return AfterCrash.SKIP


def make_agent(store: EventStore, tools: Sequence[Tool], *replies: ModelResponse) -> Agent:
    return Agent(FakeModel(*replies), store, system_prompt="Be brief.", tools=tools)


# This run saves 14 events: two tools at the same time, then one more, then the answer.
REPLIES = (
    ask_tools(call("one", id_="a"), call("two", id_="b")),
    ask_tools(call("one", id_="a")),
    answer("Done"),
)
EVENTS = 14


def full_run() -> MemoryStore:
    store = MemoryStore()
    make_agent(store, make_tools([], safe=True), *REPLIES).run("Go")
    return store


def test_the_example_run_has_the_expected_size() -> None:
    assert len(full_run().events) == EVENTS


def crash_and_resume(
    number: int, *, saved: bool, safe: bool
) -> tuple[MemoryStore, list[str], list[ToolCall]]:
    """Kill the example run at one event, then finish it with a new agent."""
    ran: list[str] = []
    asked: list[ToolCall] = []
    crashed = CrashingStore(number, saved=saved)
    with pytest.raises(Crash):
        make_agent(crashed, make_tools(ran, safe=safe), *REPLIES).run("Go")

    store = MemoryStore()
    store.events = crashed.events.copy()
    if not store.events:
        return store, ran, asked
    replies = sum(event.type is EventType.MODEL_RESPONDED for event in store.events)
    agent = make_agent(store, make_tools(ran, safe=safe), *REPLIES[replies:])

    def skip_and_note(call: ToolCall, _: str) -> AfterCrash:
        asked.append(call)
        return AfterCrash.SKIP

    finished = agent.resume(store.context_ids()[0], skip_and_note)
    if finished:
        assert finished.text == "Done"
        assert finished.stop_reason is StopReason.ANSWERED
    return store, ran, asked


@pytest.mark.parametrize("saved", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("number", range(1, EVENTS + 1))
def test_a_run_killed_at_any_step_finishes_after_a_restart(number: int, saved: bool) -> None:
    store, _, asked = crash_and_resume(number, saved=saved, safe=True)

    if not store.events:
        return  # Killed before anything was saved, so there is no run.
    agent = make_agent(store, [])
    expected = full_run()
    chat = agent.load(store.context_ids()[0])
    assert chat.messages == make_agent(expected, []).load(expected.context_ids()[0]).messages
    assert store.events[-1].type is EventType.RUN_FINISHED
    assert asked == []
    assert agent.resume(chat.id) is None


@pytest.mark.parametrize("saved", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("number", range(1, EVENTS + 1))
def test_a_tool_that_is_not_safe_to_repeat_never_runs_twice(number: int, saved: bool) -> None:
    _, ran, asked = crash_and_resume(number, saved=saved, safe=False)

    # The model asked for `one` twice and `two` once. Skipped calls may be missing.
    assert ran.count("one") <= 2
    assert ran.count("two") <= 1
    assert len(ran) + len(asked) >= 3 or not ran


def test_a_finished_tool_does_not_run_again() -> None:
    # Event 6 is the first result. The other tool of the same reply may run again.
    store, ran, _ = crash_and_resume(6, saved=True, safe=True)
    first = str(next(e for e in store.events if e.type is EventType.TOOL_FINISHED).data["name"])

    assert ran.count(first) == (2 if first == "one" else 1)


def stopped_during_a_tool(*, safe: bool) -> tuple[MemoryStore, list[str], Agent]:
    """Return a run that was killed after a tool did its work, but before that was saved."""
    ran: list[str] = []
    crashed = CrashingStore(5, saved=False)
    first = make_agent(crashed, make_tools(ran, safe=safe), ask_tools(call("one")), answer("Done"))
    with pytest.raises(Crash):
        first.run("Go")
    store = MemoryStore()
    store.events = crashed.events.copy()
    return store, ran, make_agent(store, make_tools(ran, safe=safe), answer("Done"))


def test_a_safe_tool_with_an_unknown_outcome_runs_again() -> None:
    store, ran, agent = stopped_during_a_tool(safe=True)

    assert agent.resume(store.context_ids()[0])
    assert ran == ["one", "one"]


def test_the_owner_decides_about_an_unsafe_tool_with_an_unknown_outcome() -> None:
    store, ran, agent = stopped_during_a_tool(safe=False)
    chat, before = store.context_ids()[0], len(store.events)

    with pytest.raises(UnknownOutcomeError, match="may have done its work"):
        agent.resume(chat)
    assert len(store.events) == before
    assert ran == ["one"]

    response = agent.resume(chat, skip)
    assert response
    assert ran == ["one"]
    assert "Unknown outcome" in response.messages[2].content

    store, ran, agent = stopped_during_a_tool(safe=False)
    assert agent.resume(store.context_ids()[0], run_again)
    assert ran == ["one", "one"]


def test_an_unfinished_run_must_be_resumed_before_the_chat_continues() -> None:
    store, _, agent = stopped_during_a_tool(safe=True)
    chat = store.context_ids()[0]

    with pytest.raises(StoreError, match="Resume it first"):
        agent.load(chat)

    agent.resume(chat)
    again = make_agent(store, [], answer("Hi"))
    assert again.run("More", again.load(chat)).text == "Hi"
    assert len(store.context_ids()) == 1


def test_the_time_when_the_program_was_off_does_not_count() -> None:
    store, _, _ = stopped_during_a_tool(safe=True)
    old = store.events
    store.events = [e.model_copy(update={"time": e.time.replace(year=2020)}) for e in old]
    agent = Agent(
        FakeModel(answer("Done")),
        store,
        system_prompt="",
        tools=make_tools([], safe=True),
        limits=RunLimits(seconds=60),
    )

    response = agent.resume(store.context_ids()[0])

    assert response
    assert response.stop_reason is StopReason.ANSWERED


def test_tokens_used_before_the_crash_count() -> None:
    store, _, _ = stopped_during_a_tool(safe=True)
    agent = Agent(
        FakeModel(),
        store,
        system_prompt="",
        tools=make_tools([], safe=True),
        limits=RunLimits(tokens=15),
    )

    response = agent.resume(store.context_ids()[0])

    assert response
    assert response.stop_reason is StopReason.TOKEN_LIMIT


def test_a_stored_run_can_be_replayed() -> None:
    recorded = full_run()
    store = MemoryStore()
    agent = Agent(
        RecordedModel(recorded.events),
        store,
        system_prompt="Be brief.",
        tools=make_tools([], safe=True),
    )

    assert agent.run("Go").text == "Done"
    kinds = [e.type for e in recorded.events]
    assert [e.type for e in store.events] == kinds


def test_events_of_another_version_are_refused() -> None:
    store = full_run()
    store.events = [event.model_copy(update={"version": 1}) for event in store.events]

    with pytest.raises(StoreError, match="another version"):
        make_agent(store, []).load(store.context_ids()[0])


def test_a_tool_gets_the_same_unique_id_when_it_is_repeated_after_a_crash() -> None:
    received: list[str] = []

    @tool
    def pay(euros: int, request: RequestId) -> str:
        """Pay."""
        received.append(request)
        return f"Paid {euros}"

    # The model uses the same ID for every call, which some model servers do.
    ask = ask_tools(call("pay", '{"euros": 5}', "a"))
    crashed = CrashingStore(9, saved=False)  # The second payment ran, but was not saved.
    with pytest.raises(Crash):
        make_agent(crashed, [pay], ask, ask).run("Go")
    store = MemoryStore()
    store.events = crashed.events.copy()
    chat = store.context_ids()[0]
    agent = make_agent(store, [pay], answer("Done"))

    with pytest.raises(UnknownOutcomeError) as unknown:
        agent.resume(chat)
    agent.resume(chat, run_again)
    make_agent(store, [pay], ask, answer("Done")).run("Go")

    first, second, repeated, other_run = received
    assert repeated == second == unknown.value.request_id
    assert len({first, second, other_run}) == 3
    logged = [e.data["request_id"] for e in store.events if e.type is EventType.TOOL_STARTED]
    assert logged == received


PROGRAM = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from fakes import FakeModel, ask_tools, call
from jarvis_harness.agent import Agent
from jarvis_harness.events import FileStore
from jarvis_harness.postgres import PostgresStore
from jarvis_harness.tools import tool

@tool
def slow() -> str:
    "Wait."
    print("running", flush=True)
    time.sleep(60)
    return ""

model = FakeModel(ask_tools(call("slow")))
kind, place = sys.argv[1].split(":", 1)
store = FileStore(Path(place)) if kind == "files" else PostgresStore(place)
Agent(model, store, system_prompt="", tools=[slow]).run("Go")
"""


@pytest.mark.parametrize("kind", ["files", "postgres"])
def test_a_program_that_was_really_killed_can_be_resumed(
    kind: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    @tool
    def slow() -> str:
        """Wait."""
        return "done"

    place = str(tmp_path) if kind == "files" else str(request.getfixturevalue("postgres_url"))
    arguments = [sys.executable, "-c", PROGRAM, f"{kind}:{place}", str(Path(__file__).parent)]
    with (
        nullcontext(FileStore(tmp_path)) if kind == "files" else PostgresStore(place) as store,
        subprocess.Popen(arguments, stdout=subprocess.PIPE) as process,  # noqa: S603
    ):
        assert process.stdout
        assert process.stdout.readline() == b"running\n"
        chat = store.context_ids()[0]
        agent = make_agent(store, [slow], answer("Done"))
        with pytest.raises(StoreError, match="Another program"):
            agent.resume(chat, run_again)

        process.send_signal(signal.SIGKILL)
        process.wait()
        response = resume_when_free(agent, chat)

    assert response
    assert response.text == "Done"


def resume_when_free(agent: Agent, chat: str) -> AgentResponse | None:
    """Postgres needs a moment to notice that a program is gone."""
    for _ in range(100):
        try:
            return agent.resume(chat, run_again)
        except StoreError:
            time.sleep(0.05)
    return None
