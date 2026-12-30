import threading
import time
from typing import Annotated, Literal

import pytest
from fakes import call
from pydantic import Field

from jarvis_harness.messages import ToolCall, ToolMessage
from jarvis_harness.tools import RequestId, Tool, Toolbox, tool


def run(tested: Tool, call: ToolCall, toolbox: Toolbox | None = None) -> ToolMessage:
    result = next((toolbox or Toolbox([tested])).run([call], lambda _: "request-1"))
    assert isinstance(result, ToolMessage)
    return result


@tool
def get_time(timezone: str) -> str:
    """Tell the time."""
    return timezone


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
    result = run(get_time, call(name, arguments))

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

    assert "within 0.05 seconds" in run(slow, call("slow"), quick).content
    assert run(patient, call("patient"), late).content == "done"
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
