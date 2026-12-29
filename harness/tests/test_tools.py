import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fakes import call

from jarvis_harness.messages import ToolMessage
from jarvis_harness.tools import Toolbox, get_time_tool, read_note_tool


@pytest.fixture
def notes(tmp_path: Path) -> Path:
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "groceries.md").write_text("Milk and jalapeños", encoding="utf-8")
    (tmp_path / "secret.md").write_text("TOP SECRET", encoding="utf-8")
    return folder


def read(notes: Path, name: str) -> ToolMessage:
    return Toolbox([read_note_tool(notes)]).run(call("read_note", json.dumps({"name": name})))


def get_time(timezone: str) -> ToolMessage:
    tool = get_time_tool(now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC))
    return Toolbox([tool]).run(call("get_time", json.dumps({"timezone": timezone})))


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
        ("get_time", '{"zone": "UTC"}', "unexpected keyword argument"),
        ("get_time", "{}", "missing 1 required"),
    ],
)
def test_a_bad_call_returns_an_error_to_the_model(name: str, arguments: str, expected: str) -> None:
    result = Toolbox([get_time_tool()]).run(call(name, arguments))

    assert result.is_error
    assert result.tool_call_id == "a"
    assert expected in result.content
