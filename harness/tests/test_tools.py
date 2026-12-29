import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import pytest
from fakes import call
from pydantic import Field

from jarvis_harness.messages import ToolCall, ToolMessage
from jarvis_harness.tools import RequestId, Tool, Toolbox, get_time_tool, read_note_tool, tool


@pytest.fixture
def notes(tmp_path: Path) -> Path:
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "groceries.md").write_text("Milk and jalapeños", encoding="utf-8")
    (tmp_path / "secret.md").write_text("TOP SECRET", encoding="utf-8")
    return folder


def run(tested: Tool, call: ToolCall) -> ToolMessage:
    return next(Toolbox([tested]).run([call], lambda _: "request-1"))


def read(notes: Path, name: str) -> ToolMessage:
    return run(read_note_tool(notes), call("read_note", json.dumps({"name": name})))


def get_time(timezone: str) -> ToolMessage:
    get_time = get_time_tool(now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC))
    return run(get_time, call("get_time", json.dumps({"timezone": timezone})))


def test_get_time_uses_the_timezone() -> None:
    assert get_time("Asia/Tokyo").content == "2026-01-02T12:04:05+09:00"


@pytest.mark.parametrize("timezone", ["Mars/Base", "", "../../etc/passwd", "America"])
def test_get_time_reports_an_unknown_timezone(timezone: str) -> None:
    result = get_time(timezone)

    assert result.is_error
    assert "Unknown timezone" in result.content


def test_read_note_returns_the_text(notes: Path) -> None:
    result = read(notes, "groceries.md")

    assert result.content == "Milk and jalapeños"
    assert not result.is_error


def test_read_note_lists_the_notes_when_one_is_missing(notes: Path) -> None:
    result = read(notes, "todo.md")

    assert result.is_error
    assert "groceries.md" in result.content


def test_read_note_reports_a_missing_folder(tmp_path: Path) -> None:
    assert "Existing notes: none" in read(tmp_path / "nothing", "a.md").content


def test_read_note_stays_inside_the_folder(notes: Path) -> None:
    (notes / "link.md").symlink_to(notes.parent / "secret.md")

    for name in ["../secret.md", str(notes.parent / "secret.md"), "link.md", "/etc/passwd"]:
        result = read(notes, name)
        assert result.is_error, name
        assert "only be read from the notes folder" in result.content, name

    assert "link.md" not in read(notes, "todo.md").content.split("Existing notes:")[1]


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("delete_all", "{}", "Available tools: get_time"),
        ("get_time", "{broken", "not valid JSON"),
        ("get_time", "[1]", "must be a JSON object"),
        ("get_time", '{"zone": "UTC"}', "`timezone` is missing; `zone` is not known"),
        ("get_time", '{"timezone": 5}', "`timezone`: Input should be a valid string"),
        ("get_time", "{}", "`timezone` is missing. Known arguments: `timezone`"),
    ],
)
def test_a_bad_call_returns_an_error_to_the_model(name: str, arguments: str, expected: str) -> None:
    result = run(get_time_tool(), call(name, arguments))

    assert result.is_error
    assert result.tool_call_id == "a"
    assert expected in result.content


def test_a_tool_is_described_from_its_function() -> None:
    @tool
    def search(
        text: Annotated[str, "What to look for"],
        kind: Literal["note", "mail"] = "note",
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> str:
        """Find something."""
        return f"{text} {kind} {limit}"

    assert search.describe() == {
        "name": "search",
        "description": "Find something.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "What to look for"},
                "kind": {"type": "string", "enum": ["note", "mail"], "default": "note"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    }
    assert run(search, call("search", '{"text": "a"}')).content == "a note 10"
    bad = run(search, call("search", '{"text": "a", "kind": "x", "limit": 99}')).content
    assert "`kind`: Input should be 'note' or 'mail'" in bad
    assert "`limit`: Input should be less than or equal to 50" in bad


def test_bad_arguments_never_reach_the_tool() -> None:
    ran: list[int] = []

    @tool
    def count(number: int) -> str:
        """Count."""
        ran.append(number)
        return "ok"

    assert run(count, call("count", '{"number": "many"}')).is_error
    assert ran == []


def test_a_function_that_cannot_be_described_is_refused() -> None:
    def no_docstring() -> str:
        return ""

    def any_arguments(*names: str) -> str:
        """Take anything."""
        return str(names)

    with pytest.raises(TypeError, match="needs a docstring"):
        tool(no_docstring)
    with pytest.raises(TypeError, match="cannot be named: names"):
        tool(any_arguments)


def test_the_time_limit_of_a_tool_replaces_the_general_one() -> None:
    release = threading.Event()

    @tool(timeout_seconds=0.05)
    def slow() -> str:
        """Wait."""
        release.wait(5)
        return "too late"

    @tool(timeout_seconds=5)
    def patient() -> str:
        """Wait a little."""
        time.sleep(0.1)
        return "done"

    quick, late = Toolbox([slow], 5), Toolbox([patient], 0.01)

    assert "within 0.05 seconds" in next(quick.run([call("slow")], lambda _: "request-1")).content
    assert next(late.run([call("patient")], lambda _: "request-1")).content == "done"
    release.set()


def test_a_time_limit_must_be_positive() -> None:
    for seconds in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="more than 0"):
            Toolbox([], seconds)
        with pytest.raises(ValueError, match="more than 0"):
            tool(lambda: "", name="a", description="a", timeout_seconds=seconds)


def test_the_model_does_not_see_the_request_id_and_cannot_set_it() -> None:
    @tool
    def pay(euros: int, request: RequestId) -> str:
        """Pay."""
        return f"{euros} {request}"

    assert "request" not in str(pay.describe())
    assert run(pay, call("pay", '{"euros": 5}')).content == "5 request-1"
    assert run(pay, call("pay", '{"euros": 5, "request": "x"}')).is_error
