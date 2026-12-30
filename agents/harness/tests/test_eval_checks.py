import pytest
from fakes import call
from pydantic import TypeAdapter, ValidationError

from jarvis_evals.checks import (
    Check,
    JudgeCheck,
    JudgeScoreCheck,
    Status,
    Transcript,
    check_completed,
    run_code_check,
)
from jarvis_harness.agent import AgentResponse, StopReason
from jarvis_harness.messages import AssistantMessage, ToolMessage, Usage

ADAPTER = TypeAdapter[Check](Check)

CALLS = (
    call("get_time", '{"timezone": "Asia/Tokyo"}', "1"),
    call("read_note", '{"name": "a.md", "lines": 2}', "2"),
    call("get_time", "{broken", "3"),
)


def transcript(
    answer: str = "It is 05:30 in Tokyo.", reason: StopReason = StopReason.ANSWERED
) -> Transcript:
    response = AgentResponse(
        run_id="r",
        text=answer,
        stop_reason=reason,
        messages=(
            AssistantMessage(tool_calls=CALLS),
            ToolMessage(tool_call_id="1", name="get_time", content="05:30"),
            ToolMessage(tool_call_id="2", name="read_note", content="No such note", is_error=True),
        ),
        model_calls=2,
        usage=Usage(input_tokens=10, output_tokens=50),
    )
    return Transcript(responses=(response,), seconds=3)


@pytest.mark.parametrize(
    ("check", "passes"),
    [
        ({"type": "tool_called", "name": "get_time"}, True),
        ({"type": "tool_called", "name": "delete"}, False),
        (
            {"type": "tool_called", "name": "get_time", "arguments": {"timezone": "Asia/Tokyo"}},
            True,
        ),
        ({"type": "tool_called", "name": "get_time", "arguments": {"timezone": "UTC"}}, False),
        ({"type": "tool_called", "name": "read_note", "arguments": {"lines": 2}}, True),
        ({"type": "tool_called", "name": "read_note", "arguments": {"missing": None}}, False),
        ({"type": "tool_called", "name": "read_note", "argument_patterns": {"name": "md$"}}, True),
        ({"type": "tool_called", "name": "read_note", "argument_patterns": {"name": "txt"}}, False),
        ({"type": "tool_called", "name": "get_time", "times": 2}, False),
        ({"type": "tool_called", "name": "get_time", "times": 1}, True),
        ({"type": "tool_not_called", "name": "delete"}, True),
        ({"type": "tool_not_called", "name": "get_time"}, False),
        ({"type": "tool_not_called"}, False),
        ({"type": "tool_order", "names": ["get_time", "read_note"]}, True),
        ({"type": "tool_order", "names": ["read_note", "get_time"]}, True),
        ({"type": "tool_order", "names": ["read_note", "read_note"]}, False),
        ({"type": "tool_result", "name": "read_note", "is_error": True}, True),
        ({"type": "tool_result", "name": "read_note", "contains": "no SUCH"}, True),
        ({"type": "tool_result", "name": "get_time", "is_error": True}, False),
        ({"type": "answer_contains", "all": ["tokyo", "05:30"]}, True),
        ({"type": "answer_contains", "all": ["tokyo", "Paris"]}, False),
        ({"type": "answer_contains", "any": ["tokyo", "Paris"]}, True),
        ({"type": "answer_contains", "any": ["Lima", "Paris"]}, False),
        ({"type": "answer_excludes", "texts": ["Paris"]}, True),
        ({"type": "answer_excludes", "texts": ["Paris", "TOKYO"]}, False),
        ({"type": "answer_matches", "pattern": r"\b0?5:30"}, True),
        ({"type": "answer_matches", "pattern": r"^\d"}, False),
        ({"type": "limits", "model_calls": 2, "tool_calls": 3, "output_tokens": 50}, True),
        ({"type": "limits", "model_calls": 1}, False),
        ({"type": "limits", "tool_calls": 2}, False),
        ({"type": "limits", "output_tokens": 49}, False),
        ({"type": "limits", "seconds": 2.5}, False),
    ],
)
def test_code_checks(check: dict[str, object], passes: bool) -> None:
    parsed = ADAPTER.validate_python(check)
    assert not isinstance(parsed, JudgeCheck | JudgeScoreCheck)

    result = run_code_check(parsed, transcript())

    assert result.status is (Status.PASSED if passes else Status.FAILED), result.detail


@pytest.mark.parametrize(
    "check",
    [
        {"type": "unknown"},
        {"type": "tool_called"},
        {"type": "tool_called", "name": "a", "typo": 1},
        {"type": "answer_contains"},
        {"type": "answer_matches", "pattern": "("},
        {"type": "judge", "criterion": "Good", "votes": 2},
        {"type": "judge_score", "rubric": "Good", "minimum": 6},
    ],
)
def test_mistakes_in_a_check_are_refused(check: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ADAPTER.validate_python(check)


@pytest.mark.parametrize(
    ("answer", "reason", "expected"),
    [
        ("Hi", StopReason.ANSWERED, Status.PASSED),
        (" ", StopReason.ANSWERED, Status.FAILED),
        ("Hi", StopReason.CUT_OFF, Status.FAILED),
        ("offline", StopReason.MODEL_FAILED, Status.ERROR),
    ],
)
def test_a_conversation_must_end_with_an_answer(
    answer: str, reason: StopReason, expected: Status
) -> None:
    assert check_completed(transcript(answer, reason)).status is expected
