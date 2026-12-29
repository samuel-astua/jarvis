import json

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_evals.checks import CheckResult, JudgeCheck, JudgeScoreCheck, Status, Transcript
from jarvis_evals.judge import Judge
from jarvis_harness.agent import AgentResponse, StopReason
from jarvis_harness.messages import AssistantMessage, Usage, UserMessage
from jarvis_harness.model import ModelError, ModelResponse

TRANSCRIPT = Transcript(
    responses=(
        AgentResponse(
            run_id="r",
            text="Hello",
            stop_reason=StopReason.ANSWERED,
            messages=(
                UserMessage(content="Hi"),
                AssistantMessage(content="Hello", reasoning="secret thoughts"),
            ),
            model_calls=1,
            usage=Usage(),
        ),
    )
)
YES = ask_tools(call("verdict", '{"reason": "fine", "passed": true}'))
NO = ask_tools(call("verdict", '{"reason": "rude", "passed": false}'))


def score(value: int) -> ModelResponse:
    return ask_tools(call("score", json.dumps({"reason": "because", "score": value})))


def grade(check: JudgeCheck | JudgeScoreCheck, *replies: ModelResponse | ModelError) -> CheckResult:
    return Judge(FakeModel(*replies)).check(check, TRANSCRIPT)


def polite(votes: int = 1) -> JudgeCheck:
    return JudgeCheck(type="judge", criterion="Is polite", votes=votes)


def test_the_verdict_decides_and_the_reason_is_kept() -> None:
    assert grade(polite(), YES).status is Status.PASSED

    result = grade(polite(), NO)
    assert result.status is Status.FAILED
    assert "rude" in result.detail


def test_the_majority_wins() -> None:
    assert grade(polite(votes=3), YES, NO, YES).status is Status.PASSED
    assert grade(polite(votes=3), NO, NO, YES).status is Status.FAILED


def test_a_failure_can_be_expected() -> None:
    check = JudgeCheck(type="judge", criterion="Is polite", expect="fail")

    assert grade(check, NO).status is Status.PASSED
    assert grade(check, YES).status is Status.FAILED


def test_the_median_score_decides() -> None:
    check = JudgeScoreCheck(type="judge_score", rubric="How polite?", minimum=4, votes=3)

    assert grade(check, score(1), score(4), score(5)).status is Status.PASSED
    assert grade(check, score(1), score(3), score(5)).status is Status.FAILED


def test_a_verdict_written_as_text_is_accepted() -> None:
    reply = answer('Sure:\n```json\n{"reason": "fine", "passed": true}\n```')

    assert grade(polite(), reply).status is Status.PASSED


def test_the_judge_gets_a_second_chance() -> None:
    assert grade(polite(), answer("Looks good!"), YES).status is Status.PASSED


@pytest.mark.parametrize(
    "replies",
    [
        (answer("Looks good!"), answer("Yes")),
        (ask_tools(call("verdict", '{"passed": true}')), answer("")),
        (ModelError("offline"),),
    ],
)
def test_no_usable_verdict_is_an_error_and_not_a_failure(
    replies: tuple[ModelResponse | ModelError, ...],
) -> None:
    assert grade(polite(), *replies).status is Status.ERROR


def test_the_judge_sees_the_conversation_but_not_the_reasoning() -> None:
    model = FakeModel(YES)
    check = JudgeCheck(type="judge", criterion="Is polite", reference="Says hello")

    Judge(model).check(check, TRANSCRIPT)

    task = json.loads(model.requests[0][-1].content)
    assert task["final_answer"] == "Hello"
    assert "Hi" in task["conversation"]
    assert task["criterion"] == "Is polite"
    assert task["reference"] == "Says hello"
    assert "secret thoughts" not in str(model.requests)
