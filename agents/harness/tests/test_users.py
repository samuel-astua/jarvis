"""Users, their preferences and the commands for them, with a real tool gateway."""

from pathlib import Path

import pytest
from fakes import FakeModel, answer, ask_tools, call
from test_gateway import DELETE, ScriptedOwner, note, result_of, run_in_terminal, void

from jarvis_evals.world import World
from jarvis_harness.agent import Agent
from jarvis_harness.cli import main
from jarvis_harness.commands import AUTO_USAGE, run_command
from jarvis_harness.context import Context
from jarvis_harness.events import MemoryStore
from jarvis_harness.gateway import Approvals, ToolGateway
from jarvis_harness.model import ModelResponse


@pytest.fixture(autouse=True)
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)


def as_user(world: World, user: str) -> Approvals:
    return Approvals(world.url, world.keys, user)


def make_agent(world: World, user: str, said: str, *replies: ModelResponse) -> Agent:
    owner = ScriptedOwner(lambda id_: void(as_user(world, user).answer(id_, said, "test")))
    return Agent(
        FakeModel(*replies),
        MemoryStore(),
        system_prompt="Be brief.",
        tools=ToolGateway(world.url, world.keys, user),
        tool_timeout_seconds=5,
        owner=owner,
    )


def delete(world: World, user: str, said: str = "no", context: Context | None = None) -> str:
    """Delete the note in a new chat, or in this one. Return what the model sees."""
    note(world).write_text("Milk")
    agent = make_agent(world, user, said, DELETE, answer("Done"))
    return result_of(agent.run("Delete it", context))


def test_always_counts_in_every_chat_of_one_user(world: World) -> None:
    assert "said no" in delete(world, "owner")
    assert delete(world, "owner", "always") == "Deleted groceries.md."
    assert delete(world, "owner") == "Deleted groceries.md."  # Nobody was asked.
    assert "said no" in delete(world, "guest")


def test_auto_mode_counts_in_every_chat_of_one_user(world: World) -> None:
    owner = as_user(world, "owner")
    assert run_command("/auto", owner) == "Auto mode is off."
    assert "AUTO MODE is on:" in str(run_command("/auto on", owner))
    assert delete(world, "owner") == "Deleted groceries.md."
    assert "said no" in delete(world, "guest")
    assert run_command("/auto off", owner) == "Auto mode is off."
    assert "said no" in delete(world, "owner")


@pytest.mark.parametrize(
    ("text", "seconds"), [("1h", 3600), ("30m", 1800), ("1h30m", 5400), ("90s", 90)]
)
def test_auto_mode_can_have_a_time_limit(
    monkeypatch: pytest.MonkeyPatch, world: World, text: str, seconds: int
) -> None:
    owner = as_user(world, "owner")
    asked: list[int] = []
    set_auto = owner.set_auto

    def watch(*, on: bool, for_seconds: int = 0) -> object:
        asked.append(for_seconds)
        return set_auto(on=on, for_seconds=for_seconds)

    monkeypatch.setattr(owner, "set_auto", watch)

    assert "AUTO MODE is on until 20" in str(run_command(f"/auto on {text}", owner))
    assert asked == [seconds]


@pytest.mark.parametrize("text", ["/auto yes", "/auto on soon", "/auto on 0s", "/auto on 1h x"])
def test_a_wrong_command_changes_nothing(world: World, text: str) -> None:
    owner = as_user(world, "owner")

    assert run_command(text, owner) == AUTO_USAGE
    assert not owner.preferences().auto


def test_a_pipe_cannot_turn_on_auto_mode(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    owner = as_user(world, "owner")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    for text in ("/auto on", "/auto on 1h"):
        assert "Only a real terminal" in str(run_command(text, owner))
    assert not owner.preferences().auto


def test_only_commands_are_kept_from_the_model(world: World) -> None:
    owner = as_user(world, "owner")

    assert "no command /atuo" in str(run_command("/atuo on", owner))
    for message in ("auto on", "/etc/hosts is what?", "Say /auto on", ""):
        assert run_command(message, owner) is None


def test_commands_in_a_chat(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    typed = iter(["/auto on", "Delete it"])

    def fake_input(_: str) -> str:
        try:
            return next(typed)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    options = ["--logs", str(tmp_path), "--gateway", world.url, "--keys", str(world.keys)]
    model = FakeModel(DELETE, answer("Finished"))

    assert main(options, model) == 0
    assert not note(world).exists()
    assert "/auto" not in str(model.requests)
    assert "AUTO MODE is on" in capsys.readouterr().out

    # The next start says it. Another user has their own setting.
    assert main([*options, "Hi"], FakeModel(answer("Hello"))) == 0
    assert "AUTO MODE is on" in capsys.readouterr().err
    assert main([*options, "--user", "guest", "Hi"], FakeModel(answer("Hello"))) == 0
    assert "AUTO MODE" not in capsys.readouterr().err
    assert main([*options, "/auto off"], FakeModel()) == 0
    assert "Auto mode is off." in capsys.readouterr().out


def test_always_in_the_terminal(world: World, tmp_path: Path) -> None:
    assert "Finished" in run_in_terminal(world, tmp_path, lambda type_, _: type_("always\n"))
    assert delete(world, "owner") == "Deleted groceries.md."


def test_a_chat_of_another_user_cannot_use_tools(world: World) -> None:
    agent = make_agent(world, "owner", "no", DELETE, answer("Done"))
    context = agent.new_context()
    agent.run("Delete it", context)
    calls = ask_tools(call("notes_read_note", '{"name": "groceries.md"}'))

    response = make_agent(world, "guest", "yes", calls, answer("Done")).run("Read it", context)

    assert "this chat belongs to another user" in response.messages[-2].content


def test_without_a_user_key_the_first_user_is_asked(world: World) -> None:
    as_user(world, "owner").set_auto(on=True)
    owner = ScriptedOwner(lambda id_: void(as_user(world, "owner").answer(id_, "no", "test")))
    agent = Agent(
        FakeModel(DELETE, answer("Done")),
        MemoryStore(),
        system_prompt="Be brief.",
        tools=ToolGateway(world.url, world.keys, "stranger"),
        owner=owner,
    )

    assert "said no" in result_of(agent.run("Delete it"))
