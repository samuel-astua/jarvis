"""Runs the cases of a suite and checks the results."""

import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Protocol

from jarvis_evals.checks import (
    Check,
    CheckResult,
    JudgeCheck,
    JudgeScoreCheck,
    Status,
    Transcript,
    check_completed,
    run_code_check,
)
from jarvis_evals.judge import Judge
from jarvis_evals.report import Report, Trial
from jarvis_evals.suite import Case, Suite
from jarvis_evals.world import PreparedOwner, open_world
from jarvis_harness.agent import AgentResponse, StopReason
from jarvis_harness.default_agent import create_agent
from jarvis_harness.events import MemoryStore
from jarvis_harness.gateway import Approvals, ToolGateway
from jarvis_harness.messages import AssistantMessage, Message, Usage, UserMessage
from jarvis_harness.model import Model, ModelInfo, ModelLimits, ModelResponse
from jarvis_harness.tools import Tool


class Target(Protocol):
    """What is being tested. Other kinds of agents can be added by implementing this."""

    @property
    def info(self) -> ModelInfo: ...

    def run(self, suite: Suite, case: Case) -> Transcript: ...


class TooManyCallsError(Exception):
    """The agent did not finish within the calls that the suite allows."""


class AgentTarget:
    """Runs our agent in the made-up world of the suite."""

    def __init__(self, model: Model) -> None:
        self._model = model

    @property
    def info(self) -> ModelInfo:
        return self._model.info

    def run(self, suite: Suite, case: Case) -> Transcript:
        with open_world(suite.time, suite.notes | case.notes) as world:
            agent = create_agent(
                _LimitedModel(self._model, suite.max_model_calls),
                MemoryStore(),  # The report already holds every message.
                tools=ToolGateway(world.url, world.keys),
                owner=PreparedOwner(Approvals(world.url, world.keys), case.owner_answer),
                tool_timeout_seconds=suite.tool_timeout_seconds,
            )
            context = agent.new_context()
            started = time.monotonic()
            responses: list[AgentResponse] = []
            for text in case.inputs:
                response = agent.run(text, context)
                if response.stop_reason is StopReason.CANCELLED:
                    raise KeyboardInterrupt
                responses.append(response)
                if response.stop_reason is StopReason.MODEL_FAILED:
                    break
            return Transcript(responses=tuple(responses), seconds=time.monotonic() - started)


class _LimitedModel:
    """Ends a run that never stops. The agent has no such limit, but evals run unattended."""

    def __init__(self, model: Model, max_calls: int) -> None:
        self._model = model
        self._calls_left = max_calls

    @property
    def info(self) -> ModelInfo:
        return self._model.info

    def limits(self) -> ModelLimits:
        return self._model.limits()

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        max_tokens: int,
        think: bool | None = None,
    ) -> ModelResponse:
        if not self._calls_left:
            raise TooManyCallsError
        self._calls_left -= 1
        return self._model.complete(messages, tools, max_tokens=max_tokens, think=think)


def run_suite(
    suite: Suite,
    target: Target,
    judge: Judge,
    *,
    cases: Sequence[Case] | None = None,
    runs: int | None = None,
    label: str = "",
    on_trial: Callable[[Trial], None] = lambda _: None,
) -> Report:
    """Run every case several times and return all the results."""
    started = datetime.now(UTC)
    trials: list[Trial] = []
    for case in suite.cases if cases is None else cases:
        for number in range(1, (runs or suite.runs) + 1):
            trial = _run_trial(suite, case, number, target, judge)
            trials.append(trial)
            on_trial(trial)
    return Report(
        suite=suite.name,
        suite_fingerprint=suite.fingerprint,
        label=label,
        started=started,
        model=target.info,
        judge=judge.info,
        trials=tuple(trials),
    )


def _run_trial(suite: Suite, case: Case, number: int, target: Target, judge: Judge) -> Trial:
    try:
        transcript = _prepared(case) if case.answers else target.run(suite, case)
    except TooManyCallsError:
        result = CheckResult(
            type="completed",
            status=Status.FAILED,
            detail=f"No answer after {suite.max_model_calls} model calls",
        )
        return Trial(case_id=case.id, number=number, transcript=None, checks=(result,))

    results = [check_completed(transcript)]
    if results[0].status is Status.PASSED:
        results += [_check(check, transcript, judge) for check in case.checks]
    return Trial(case_id=case.id, number=number, transcript=transcript, checks=tuple(results))


def _check(check: Check, transcript: Transcript, judge: Judge) -> CheckResult:
    if isinstance(check, JudgeCheck | JudgeScoreCheck):
        return judge.check(check, transcript)
    return run_code_check(check, transcript)


def _prepared(case: Case) -> Transcript:
    return Transcript(
        responses=tuple(
            AgentResponse(
                run_id="prepared",
                text=answer,
                stop_reason=StopReason.ANSWERED,
                messages=(UserMessage(content=text), AssistantMessage(content=answer)),
                model_calls=0,
                usage=Usage(),
            )
            for text, answer in zip(case.inputs, case.answers or (), strict=True)
        )
    )
