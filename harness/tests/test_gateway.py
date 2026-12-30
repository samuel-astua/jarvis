"""The agent with a real tool gateway."""

import os
import pty
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_evals.world import World
from jarvis_harness.agent import Agent, AgentResponse, RunLimits, StopReason
from jarvis_harness.events import Event, EventType, MemoryStore, StoreError
from jarvis_harness.gateway import Approvals, GatewayError, ToolGateway
from jarvis_harness.history import restore
from jarvis_harness.model import ModelResponse
from jarvis_harness.prompt import TerminalPrompt
from jarvis_harness.tools import Owner, ToolsUnavailableError

DELETE = ask_tools(call("notes_delete_note", '{"name": "groceries.md"}'))


class ScriptedOwner:
    """Answers after a while, or does something else in the meantime."""

    def __init__(self, act: Callable[[str], None]) -> None:
        self.act = act
        self.asked: list[str] = []
        self.stopped = 0

    def ask(self, approval: str) -> None:
        self.asked.append(approval)
        self.act(approval)

    def check(self) -> None:
        pass

    def stop(self) -> None:
        self.stopped += 1


def make_agent(
    world: World,
    *replies: ModelResponse,
    owner: Owner | None = None,
    store: MemoryStore | None = None,
    limits: RunLimits | None = None,
    model: FakeModel | None = None,
) -> Agent:
    return Agent(
        model or FakeModel(*replies),
        store or MemoryStore(),
        system_prompt="Be brief.",
        tools=ToolGateway(world.url, world.keys),
        tool_timeout_seconds=5,
        limits=limits or RunLimits(),
        owner=owner,
    )


def result_of(response: AgentResponse) -> str:
    return next(message.content for message in response.messages if message.role == "tool")


def note(world: World) -> Path:
    return world.folder / "notes" / "groceries.md"


def approvals(world: World) -> Approvals:
    return Approvals(world.url, world.keys)


def wait_until(done: Callable[[], bool]) -> None:
    end = time.monotonic() + 10
    while not done():
        assert time.monotonic() < end, "it did not happen in 10 seconds"
        time.sleep(0.02)


def test_reading_needs_no_approval(world: World) -> None:
    calls = ask_tools(
        call("time_get_time", '{"timezone": "Asia/Tokyo"}', "1"),
        call("notes_read_note", '{"name": "groceries.md"}', "2"),
        call("notes_read_note", '{"name": "todo.md"}', "3"),
        call("notes_read_note", "{broken", "4"),
        call("notes_read_note", "{}", "5"),
    )

    response = make_agent(world, calls, answer("Done")).run("Go")

    results = [m for m in response.messages if m.role == "tool"]
    assert results[0].content == "2026-01-02T12:04:05+09:00"
    assert results[1].content == "Milk"
    assert [result.is_error for result in results] == [False, False, True, True, True]
    assert "Existing notes: groceries.md" in results[2].content
    assert "not valid JSON" in results[3].content
    assert "name" in results[4].content


@pytest.mark.parametrize(
    ("said", "expected", "deleted"),
    [("yes", "Deleted groceries.md.", True), ("no", "said no", False), ("Keep it", "Keep", False)],
)
def test_the_answer_of_the_owner_decides(
    world: World, said: str, expected: str, deleted: bool
) -> None:
    owner = ScriptedOwner(lambda id_: void(approvals(world).answer(id_, said, "test")))

    response = make_agent(world, DELETE, answer("Done"), owner=owner).run("Delete it")

    assert expected in result_of(response)
    assert note(world).exists() is not deleted
    assert (len(owner.asked), owner.stopped) == (1, 1)


def void(_: object) -> None:
    pass


def test_waiting_for_the_owner_does_not_count_as_time(world: World) -> None:
    def answer_later(id_: str) -> None:
        threading.Timer(1.5, lambda: approvals(world).answer(id_, "yes", "test")).start()

    store = MemoryStore()
    agent = make_agent(
        world,
        DELETE,
        answer("Done"),
        owner=ScriptedOwner(answer_later),
        store=store,
        limits=RunLimits(seconds=1),
    )

    response = agent.run("Delete it")

    assert response.stop_reason is StopReason.ANSWERED
    assert EventType.APPROVAL_NEEDED in [event.type for event in store.events]


def test_ctrl_c_takes_the_question_back(world: World) -> None:
    owner = ScriptedOwner(lambda _: signal.raise_signal(signal.SIGINT))

    response = make_agent(world, DELETE, owner=owner).run("Delete it")

    assert response.stop_reason is StopReason.CANCELLED
    with pytest.raises(GatewayError, match="already withdrawn"):
        approvals(world).answer(owner.asked[0], "yes", "test")
    assert note(world).exists()


class CrashingStore(MemoryStore):
    """Stops the program, as a crash would, when it should save an event of this type."""

    def __init__(self, type_: EventType) -> None:
        super().__init__()
        self.type = type_

    def write(self, event: Event) -> None:
        if event.type is self.type:
            raise StoreError("crash")
        super().write(event)


@pytest.mark.parametrize("answered", ["before the restart", "after the restart"])
def test_a_waiting_call_survives_a_crash_of_the_agent(world: World, answered: str) -> None:
    before = CrashingStore(EventType.APPROVAL_NEEDED)
    with pytest.raises(StoreError, match="crash"):
        make_agent(world, DELETE, store=before).run("Delete it")
    waiting = [path.stem for path in (world.folder / "state" / "requests").glob("*.json")]
    assert len(waiting) == 1
    if answered == "before the restart":
        approvals(world).answer(waiting[0], "yes", "test")

    after = MemoryStore()
    after.events = before.events
    owner = ScriptedOwner(lambda id_: void(approvals(world).answer(id_, "yes", "test")))
    response = make_agent(world, answer("Done"), store=after, owner=owner).resume(
        after.context_ids()[0]
    )

    assert response
    assert result_of(response) == "Deleted groceries.md."
    assert owner.asked == ([] if answered == "before the restart" else waiting)


def test_a_deleted_note_is_not_deleted_twice_after_a_crash(world: World) -> None:
    before = CrashingStore(EventType.TOOL_FINISHED)
    owner = ScriptedOwner(lambda id_: void(approvals(world).answer(id_, "yes", "test")))
    with pytest.raises(StoreError, match="crash"):
        make_agent(world, DELETE, store=before, owner=owner).run("Delete it")
    note(world).write_text("A new note with the same name")

    after = MemoryStore()
    after.events = before.events
    response = make_agent(world, answer("Done"), store=after).resume(after.context_ids()[0])

    assert response
    assert result_of(response) == "Deleted groceries.md."
    assert note(world).exists()


def test_no_tools_without_the_gateway(world: World) -> None:
    elsewhere = World("http://127.0.0.1:1", world.folder)
    model, store = FakeModel(answer("I cannot use tools now.")), MemoryStore()

    response = make_agent(elsewhere, model=model, store=store).run("What time is it?")

    assert response.stop_reason is StopReason.ANSWERED
    assert "cannot be reached at http://127.0.0.1:1" in response.notice
    assert "tell the user this" in model.requests[0][0].content
    assert restore(store.events).context.system_prompt == "Be brief."


def test_a_wrong_key_is_explained(world: World) -> None:
    (world.keys / "jarvis.key").write_text("wrong")

    with pytest.raises(ToolsUnavailableError, match="a valid key is needed"):
        ToolGateway(world.url, world.keys).tools()


PROMPT = """
import sys
from pathlib import Path
sys.path.insert(0, "tests")
from fakes import FakeModel, answer
from test_gateway import DELETE
from jarvis_harness.cli import main
main(["Delete it", "--steps", "--logs", sys.argv[1], "--gateway", sys.argv[2],
      "--keys", sys.argv[3]], FakeModel(DELETE, answer("Finished")))
"""


def run_in_terminal(
    world: World, tmp_path: Path, act: Callable[[Callable[[str], None], str], None]
) -> str:
    """Run the agent in a real terminal. `act` gets a way to type and the approval ID."""
    main_end, other_end = pty.openpty()
    arguments = [PROMPT, str(tmp_path / "logs"), world.url, str(world.keys)]
    process = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", *arguments], stdin=other_end, stdout=other_end, stderr=other_end
    )
    os.close(other_end)
    shown = b""

    def read() -> None:
        nonlocal shown
        try:
            while more := os.read(main_end, 4096):
                shown += more
        except OSError:
            pass  # The program ended.

    reader = threading.Thread(target=read)
    reader.start()
    try:
        wait_until(lambda: b"tell the agent what to do" in shown)
        waiting = next((world.folder / "state" / "requests").glob("*.json")).stem
        act(lambda text: void(os.write(main_end, text.encode())), waiting)
        process.wait(20)
    finally:
        process.kill()
        process.wait()
        reader.join(5)
        os.close(main_end)
    return shown.decode()


def test_the_owner_answers_in_the_terminal(world: World, tmp_path: Path) -> None:
    shown = run_in_terminal(world, tmp_path, lambda type_, _: type_("\nyes\n"))

    assert 'jarvis wants to run notes_delete_note\r\n  "name": "groceries.md"' in shown
    assert "Finished" in shown
    assert not note(world).exists()
    log = (world.folder / "state" / "calls.jsonl").read_text()
    assert '"via":"agent prompt"' in log


def test_an_answer_in_another_terminal_closes_the_question(world: World, tmp_path: Path) -> None:
    def other_terminal(_: object, waiting: str) -> None:
        approvals(world).answer(waiting, "Ask me tomorrow", "terminal")

    shown = run_in_terminal(world, tmp_path, other_terminal)

    assert "This question is closed" in shown
    assert "The user did not approve it and now says: Ask me tomorrow" in shown
    assert note(world).exists()


def test_text_from_a_pipe_cannot_approve(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    prompt = TerminalPrompt(approvals(world))
    seen: list[str] = []

    class Watcher(ScriptedOwner):
        def ask(self, approval: str) -> None:
            prompt.ask(approval)
            seen.append(capsys.readouterr().err)
            approvals(world).answer(approval, "no", "test")

    make_agent(world, DELETE, answer("Done"), owner=Watcher(void)).run("Delete it")

    assert "so you cannot answer here. Answer in another terminal: tool-gateway answer" in seen[0]


def test_the_model_never_gets_a_key(world: World) -> None:
    model = FakeModel(DELETE, answer("Done"))
    owner = ScriptedOwner(lambda id_: void(approvals(world).answer(id_, "yes", "test")))
    store = MemoryStore()

    make_agent(world, model=model, owner=owner, store=store).run("Delete it")

    sent = str(model.requests) + str(store.events)
    for key in world.keys.iterdir():
        assert key.read_text().strip() not in sent
