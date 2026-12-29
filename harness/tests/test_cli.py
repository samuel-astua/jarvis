from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_harness.cli import main
from jarvis_harness.model import ModelError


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


def test_steps_shows_the_tool_calls(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = FakeModel(ask_tools(call("get_time", '{"timezone": "UTC"}')), answer("Noon"))

    main(["Time?", "--steps", "--logs", str(tmp_path)], model)

    out = capsys.readouterr().out
    assert '-> get_time({"timezone": "UTC"})' in out
    assert "[tool: get_time]" in out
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

    assert main(["--logs", str(tmp_path)], model) == 0
    assert len(model.requests) == 2
    assert [m.role for m in model.requests[1]] == ["system", "user", "assistant", "user"]


def test_a_run_limit_can_be_set(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = FakeModel(ask_tools(call("get_time", '{"timezone": "UTC"}')))

    assert main(["Time?", "--max-tokens", "5", "--logs", str(tmp_path)], model) == 1
    assert "token_limit" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--tool-timeout", "--max-seconds", "--max-tokens"])
def test_a_limit_must_be_positive(option: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["Hi", option, "0"], FakeModel())

    assert "more than 0" in capsys.readouterr().err
