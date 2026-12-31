from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_evals.world import World
from jarvis_harness.cli import DATABASE_VARIABLE, main
from jarvis_harness.model import ModelError


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never use the database or the tool gateway of the person who runs the tests."""
    monkeypatch.delenv(DATABASE_VARIABLE, raising=False)
    monkeypatch.setattr("jarvis_harness.cli.DEFAULT_KEYS", tmp_path / "no-keys")


def test_version_is_shown(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])

    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith("agent ")


def test_one_question_prints_the_answer_and_writes_a_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["Hi", "--logs", str(tmp_path)], FakeModel(answer("Hello"))) == 0

    assert capsys.readouterr().out == "Hello\n"
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_steps_shows_the_tool_calls(
    tmp_path: Path, world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FakeModel(ask_tools(call("time_get_time", '{"timezone": "UTC"}')), answer("Noon"))
    gateway = ["--gateway", world.url, "--keys", str(world.keys)]

    main(["Time?", "--steps", "--logs", str(tmp_path), *gateway], model)

    out = capsys.readouterr().out
    assert '-> time_get_time({"timezone": "UTC"})' in out
    assert "[tool: time_get_time]" in out
    assert "Noon" in out


def test_a_failure_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["Hi", "--logs", str(tmp_path)], FakeModel(ModelError("offline"))) == 1

    printed = capsys.readouterr()
    assert "offline" in printed.out
    assert "model_failed" in printed.err


def test_chat_remembers_earlier_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines: Iterator[str] = iter(["I am Ana", "  ", "Who am I?"])

    def fake_input(_: str) -> str:
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    model = FakeModel(answer("Hi"), answer("Ana"))

    assert main(["--small-model", "--logs", str(tmp_path)], model) == 0
    assert len(model.requests) == 2
    assert [m.role for m in model.requests[1]] == ["system", "user", "assistant", "user"]


def test_a_run_limit_can_be_set(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = FakeModel(ask_tools(call("time_get_time", '{"timezone": "UTC"}')))

    assert main(["Time?", "--max-tokens", "5", "--logs", str(tmp_path)], model) == 1
    assert "token_limit" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--tool-timeout", "--max-seconds", "--max-tokens"])
def test_a_limit_must_be_positive(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["Hi", option, "0"], FakeModel())

    assert "more than 0" in capsys.readouterr().err


def test_a_saved_chat_can_be_listed_and_continued(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    logs = ["--small-model", "--logs", str(tmp_path)]
    main(["I am Ana", *logs], FakeModel(answer("Hi")))
    capsys.readouterr()

    assert main(["--list", *logs], FakeModel()) == 0
    listed = capsys.readouterr().out
    assert "finished" in listed
    assert "I am Ana" in listed

    model = FakeModel(answer("Ana"))
    assert main(["Who am I?", "--resume", listed.split()[0], *logs], model) == 0
    assert [m.role for m in model.requests[0]] == ["system", "user", "assistant", "user"]
    assert main(["Again?", "--resume", "last", *logs], FakeModel(answer("Ana"))) == 0
    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_a_chat_that_cannot_be_resumed_is_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for chat, expected in [("last", "no saved chats"), ("../x", "not a chat ID")]:
        assert main(["--resume", chat, "--logs", str(tmp_path)], FakeModel()) == 2
        assert expected in capsys.readouterr().err


def test_chats_go_to_postgres_when_its_address_is_set(
    tmp_path: Path,
    postgres_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(DATABASE_VARIABLE, postgres_url)
    logs = ["--small-model", "--logs", str(tmp_path)]

    assert main(["I am Ana", *logs], FakeModel(answer("Hi"))) == 0
    model = FakeModel(answer("Ana"))
    assert main(["Who am I?", "--resume", "last", *logs], model) == 0

    assert len(model.requests[0]) == 4
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv(DATABASE_VARIABLE, f"host={tmp_path}")
    assert main(["Hi", *logs], FakeModel()) == 2
    assert "Cannot use the database" in capsys.readouterr().err


def test_a_cut_off_answer_is_shown_with_the_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FakeModel(answer("Half an ans", "length"))

    assert main(["Hi", "--logs", str(tmp_path)], model) == 1

    printed = capsys.readouterr()
    assert printed.out == "Half an ans\n"
    assert "The answer was cut off" in printed.err


def test_without_the_gateway_the_agent_still_answers_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FakeModel(answer("Hello"))

    assert main(["Hi", "--logs", str(tmp_path)], model) == 0

    printed = capsys.readouterr()
    assert printed.out == "Hello\n"
    assert "No tools can be used right now. There is no key in" in printed.err
    assert "No tools can be used right now." in model.requests[0][0].content
