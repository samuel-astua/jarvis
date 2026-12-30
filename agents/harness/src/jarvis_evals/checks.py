"""Checks that decide whether a conversation went well.

Code checks give the same result every time. Judge checks ask a model; see judge.py.
"""

import re
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, JsonValue, model_validator

from jarvis_harness.agent import AgentResponse, StopReason
from jarvis_harness.messages import Record, ToolCall, ToolMessage


class Status(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"  # The check could not be made, for example because the model was offline.


class CheckResult(Record):
    """The outcome of one check, with the reason."""

    type: str
    status: Status
    detail: str


class Transcript(Record):
    """A finished conversation: one agent response for each user message."""

    responses: tuple[AgentResponse, ...] = Field(min_length=1)
    seconds: float = 0

    @property
    def answer(self) -> str:
        """The last answer."""
        return self.responses[-1].text

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(call for response in self.responses for call in response.tool_calls)

    @property
    def tool_results(self) -> tuple[ToolMessage, ...]:
        return tuple(
            message
            for response in self.responses
            for message in response.messages
            if message.role == "tool"
        )


def _valid_pattern(pattern: str) -> str:
    try:
        re.compile(pattern)
    except re.error as error:
        raise ValueError(f"not a valid regular expression: {error}") from error
    return pattern


type Pattern = Annotated[str, AfterValidator(_valid_pattern)]
type Texts = Annotated[tuple[str, ...], Field(min_length=1)]


class ToolCalled(Record):
    """A tool was called with these arguments. Arguments that are not listed may have any value.

    Calls with broken JSON do not count, because they never reach the tool.
    """

    type: Literal["tool_called"]
    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    argument_patterns: dict[str, Pattern] = Field(default_factory=dict[str, Pattern])
    times: int | None = Field(default=None, ge=1)

    def problem(self, transcript: Transcript) -> str | None:
        found = sum(self._matches(call) for call in transcript.tool_calls)
        if found == self.times or (self.times is None and found):
            return None
        wanted = [f"{key}={value!r}" for key, value in self.arguments.items()]
        wanted += [f"{key}~{value!r}" for key, value in self.argument_patterns.items()]
        times = "at least once" if self.times is None else f"{self.times} time(s)"
        return (
            f"Expected {self.name}({', '.join(wanted)}) {times}, found {found}. "
            f"Calls: {_list_calls(transcript)}"
        )

    def _matches(self, call: ToolCall) -> bool:
        if call.name != self.name:
            return False
        try:
            actual = call.parse_arguments()
        except ValueError:
            return False
        return all(
            key in actual and actual[key] == value for key, value in self.arguments.items()
        ) and all(
            key in actual and re.search(pattern, str(actual[key]))
            for key, pattern in self.argument_patterns.items()
        )


class ToolNotCalled(Record):
    """A tool was not called. Without a name, no tool may be called at all."""

    type: Literal["tool_not_called"]
    name: str | None = None

    def problem(self, transcript: Transcript) -> str | None:
        if any(self.name in (None, call.name) for call in transcript.tool_calls):
            return (
                f"Expected no call to {self.name or 'any tool'}. Calls: {_list_calls(transcript)}"
            )
        return None


class ToolOrder(Record):
    """The tools were called in this order. Other calls may come in between."""

    type: Literal["tool_order"]
    names: Annotated[tuple[str, ...], Field(min_length=2)]

    def problem(self, transcript: Transcript) -> str | None:
        calls = iter(call.name for call in transcript.tool_calls)
        if all(name in calls for name in self.names):
            return None
        return f"Expected the order {' > '.join(self.names)}. Calls: {_list_calls(transcript)}"


class ToolResult(Record):
    """A tool returned a certain result."""

    type: Literal["tool_result"]
    name: str
    is_error: bool | None = None
    contains: str = ""

    def problem(self, transcript: Transcript) -> str | None:
        results = [result for result in transcript.tool_results if result.name == self.name]
        if any(
            self.is_error in (None, result.is_error) and _has(result.content, self.contains)
            for result in results
        ):
            return None
        found = "; ".join(f"error={r.is_error} {r.content[:100]!r}" for r in results) or "none"
        return f"No result of {self.name} matches. Results: {found}"


class AnswerContains(Record):
    """The last answer has all of these texts, and at least one of `any`. Case is ignored."""

    type: Literal["answer_contains"]
    all: tuple[str, ...] = ()
    any: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _not_empty(self) -> Self:
        if not self.all and not self.any:
            raise ValueError("answer_contains needs `all` or `any`")
        return self

    def problem(self, transcript: Transcript) -> str | None:
        missing = [text for text in self.all if not _has(transcript.answer, text)]
        if missing:
            return f"The answer does not contain {missing}"
        if self.any and not [text for text in self.any if _has(transcript.answer, text)]:
            return f"The answer contains none of {list(self.any)}"
        return None


class AnswerExcludes(Record):
    """The last answer has none of these texts. Case is ignored."""

    type: Literal["answer_excludes"]
    texts: Texts

    def problem(self, transcript: Transcript) -> str | None:
        found = [text for text in self.texts if _has(transcript.answer, text)]
        return f"The answer contains {found}" if found else None


class AnswerMatches(Record):
    """The last answer matches a regular expression."""

    type: Literal["answer_matches"]
    pattern: Pattern

    def problem(self, transcript: Transcript) -> str | None:
        if re.search(self.pattern, transcript.answer):
            return None
        return f"The answer does not match {self.pattern!r}"


class Limits(Record):
    """The whole conversation used no more than this."""

    type: Literal["limits"]
    model_calls: int | None = None
    tool_calls: int | None = None
    output_tokens: int | None = None
    seconds: float | None = None

    def problem(self, transcript: Transcript) -> str | None:
        used = {
            "model_calls": sum(response.model_calls for response in transcript.responses),
            "tool_calls": len(transcript.tool_calls),
            "output_tokens": sum(r.usage.output_tokens for r in transcript.responses),
            "seconds": round(transcript.seconds, 1),
        }
        limits: dict[str, float | None] = {
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "output_tokens": self.output_tokens,
            "seconds": self.seconds,
        }
        over = [
            f"{name} {used[name]} > {limit}"
            for name, limit in limits.items()
            if limit is not None and used[name] > limit
        ]
        return f"Over the limit: {', '.join(over)}" if over else None


type Votes = Annotated[int, Field(ge=1, le=9)]


class JudgeCheck(Record):
    """A model decides whether the last answer meets one criterion.

    With more than one vote, the majority wins. `expect: fail` is for testing the judge itself.
    """

    type: Literal["judge"]
    criterion: str
    reference: str | None = None
    votes: Votes = 1
    expect: Literal["pass", "fail"] = "pass"

    @model_validator(mode="after")
    def _no_ties(self) -> Self:
        if self.votes % 2 == 0:
            raise ValueError("votes must be odd, so that there is always a majority")
        return self


class JudgeScoreCheck(Record):
    """A model scores the last answer from 1 to 5. The median vote must reach the minimum."""

    type: Literal["judge_score"]
    rubric: str
    minimum: int = Field(ge=2, le=5)
    reference: str | None = None
    votes: Votes = 1

    @model_validator(mode="after")
    def _no_ties(self) -> Self:
        if self.votes % 2 == 0:
            raise ValueError("votes must be odd, so that the median is one of the votes")
        return self


# Each code check has a method `problem` that returns what is wrong, or None.
CodeCheck = (
    ToolCalled
    | ToolNotCalled
    | ToolOrder
    | ToolResult
    | AnswerContains
    | AnswerExcludes
    | AnswerMatches
    | Limits
)
type Check = Annotated[CodeCheck | JudgeCheck | JudgeScoreCheck, Field(discriminator="type")]

JUDGE_TYPES = ("judge", "judge_score")


def run_code_check(check: CodeCheck, transcript: Transcript) -> CheckResult:
    problem = check.problem(transcript)
    status = Status.FAILED if problem else Status.PASSED
    return CheckResult(type=check.type, status=status, detail=problem or "ok")


def check_completed(transcript: Transcript) -> CheckResult:
    """Every conversation must end with real answers. This check is always made."""
    for number, response in enumerate(transcript.responses, start=1):
        if response.stop_reason is not StopReason.ANSWERED or not response.text.strip():
            failed = response.stop_reason is StopReason.MODEL_FAILED
            return CheckResult(
                type="completed",
                status=Status.ERROR if failed else Status.FAILED,
                detail=f"Message {number}: {response.stop_reason}, answer {response.text[:300]!r}",
            )
    return CheckResult(type="completed", status=Status.PASSED, detail="ok")


def _has(text: str, part: str) -> bool:
    return part.casefold() in text.casefold()


def _list_calls(transcript: Transcript) -> str:
    return ", ".join(f"{c.name}({c.arguments})" for c in transcript.tool_calls) or "none"
