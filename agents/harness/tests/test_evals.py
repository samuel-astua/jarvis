import json
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_evals.checks import Status
from jarvis_evals.cli import main
from jarvis_evals.judge import Judge
from jarvis_evals.report import Report, format_comparison
from jarvis_evals.runner import AgentTarget, run_suite
from jarvis_evals.suite import Suite, SuiteError, load_suite
from jarvis_harness.agent import Agent
from jarvis_harness.default_agent import create_agent
from jarvis_harness.events import EventStore
from jarvis_harness.model import Model, ModelError, ModelResponse

SHIPPED = [
    p for p in sorted((Path(__file__).parent.parent / "evals").glob("*.yaml")) if p.stem != "memory"
]

SUITE = """
name: small
runs: 2
time: 2026-01-15T20:30:00Z
notes: {a.md: Milk}
cases:
  - id: greeting
    tags: [chat]
    input: Hi
    checks: [{type: answer_contains, all: [hello]}]
"""


def suite(cases: list[dict[str, object]], **settings: object) -> Suite:
    return Suite.model_validate({"name": "test", "runs": 1, "cases": cases, **settings})


def run(
    suite: Suite, *replies: ModelResponse | BaseException, judge: FakeModel | None = None
) -> Report:
    return run_suite(suite, AgentTarget(FakeModel(*replies)), Judge(judge or FakeModel()))


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_shipped_suites_are_valid(path: Path) -> None:
    assert load_suite(path).name == path.stem


def test_yaml_and_json_give_the_same_suite(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(SUITE)
    loaded = load_suite(tmp_path / "a.yaml")
    (tmp_path / "a.json").write_text(loaded.model_dump_json())

    assert load_suite(tmp_path / "a.json") == loaded
    assert load_suite(tmp_path / "a.json").fingerprint == loaded.fingerprint


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("name: [", "not valid YAML"),
        ("", "mistakes"),
        (SUITE.replace("answer_contains", "answer_has"), "cases.0.checks.0"),
        (SUITE + "  - {id: greeting, input: Hi, checks: [{type: tool_not_called}]}", "more than"),
        (SUITE.replace("    input: Hi", "    input: Hi\n    answers: [a, b]"), "one answer for"),
    ],
)
def test_mistakes_in_a_suite_are_explained(tmp_path: Path, text: str, expected: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text)

    with pytest.raises(SuiteError, match=expected):
        load_suite(path)


def test_the_agent_runs_with_the_time_and_notes_of_the_suite() -> None:
    tools = ask_tools(
        call("time_get_time", '{"timezone": "UTC"}', "1"),
        call("notes_read_note", '{"name": "a.md"}', "2"),
        call("notes_read_note", '{"name": "b.md"}', "3"),
    )
    checks = [
        {"type": "tool_result", "name": "time_get_time", "contains": "2026-01-15T20:30:00"},
        {"type": "tool_result", "name": "notes_read_note", "contains": "Milk"},
        {"type": "tool_result", "name": "notes_read_note", "contains": "Eggs"},
    ]
    tested = suite(
        [{"id": "tools", "input": "Go", "notes": {"b.md": "Eggs"}, "checks": checks}],
        time="2026-01-15T20:30:00Z",
        notes={"a.md": "Milk"},
    )

    report = run(tested, tools, answer("Done"))

    assert report.trials[0].status is Status.PASSED, report.trials[0].checks


@pytest.mark.parametrize(
    ("owner_answer", "expected"), [("yes", "Deleted a.md"), (None, "said no"), ("Later", "Later")]
)
def test_the_suite_answers_for_the_owner(owner_answer: str | None, expected: str) -> None:
    check = {"type": "tool_result", "name": "notes_delete_note", "contains": expected}
    case: dict[str, object] = {"id": "a", "input": "Go", "checks": [check]}
    if owner_answer:
        case["owner_answer"] = owner_answer
    delete = ask_tools(call("notes_delete_note", '{"name": "a.md"}'))

    report = run(suite([case], notes={"a.md": "Milk"}), delete, answer("Done"))

    assert report.trials[0].status is Status.PASSED, report.trials[0].checks


def test_several_inputs_are_one_conversation() -> None:
    model = FakeModel(answer("Hi Ana"), answer("Ana"))
    tested = suite(
        [
            {
                "id": "name",
                "input": ["I am Ana", "Who am I?"],
                "checks": [{"type": "tool_not_called"}],
            }
        ]
    )

    report = run_suite(tested, AgentTarget(model), Judge(FakeModel()))

    assert report.score == 1
    assert [message.role for message in model.requests[1]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


CASE: dict[str, object] = {"id": "a", "input": "Hi", "checks": [{"type": "tool_not_called"}]}


def test_an_agent_that_never_stops_fails_and_the_next_run_continues() -> None:
    tested = suite([CASE], max_model_calls=2, runs=2)
    again = ask_tools(call("time_get_time", '{"timezone": "UTC"}'))

    report = run(tested, again, again, answer("Hello"))

    assert [trial.status for trial in report.trials] == [Status.FAILED, Status.PASSED]
    assert "2 model calls" in report.trials[0].checks[0].detail


def test_an_offline_model_is_an_error() -> None:
    report = run(suite([CASE]), ModelError("offline"))

    assert report.errors == 1
    assert report.score == 0


def test_ctrl_c_stops_the_whole_suite() -> None:
    with pytest.raises(KeyboardInterrupt):
        run(suite([CASE], runs=2), KeyboardInterrupt())


def test_prepared_answers_test_the_judge_without_the_agent() -> None:
    checks = [{"type": "judge", "criterion": "Is polite", "expect": "fail"}]
    tested = suite([{"id": "rude", "input": "Hi", "answers": ["Go away"], "checks": checks}])
    judge = FakeModel(ask_tools(call("verdict", '{"reason": "rude", "passed": false}')))

    assert run(tested, judge=judge).score == 1


def test_command_prints_failures_and_a_score_and_saves_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "small.yaml"
    path.write_text(SUITE)
    results = tmp_path / "results"
    arguments = ["run", str(path), "--results", str(results)]

    code = main(arguments, FakeModel(answer("Hello"), answer("Bye")), FakeModel())

    out = capsys.readouterr().out
    assert code == 0
    assert "greeting  1/2" in out
    assert "Score: 1/2 (50%)" in out
    assert "The answer does not contain ['hello']" in out
    assert "[assistant]\nBye" in out
    saved = Report.model_validate_json(next(results.glob("*.json")).read_bytes())
    assert saved.score == 0.5

    failing = FakeModel(answer("Hello"), answer("Bye"))
    assert main([*arguments, "--min-score", "80"], failing, FakeModel()) == 1


def test_mistakes_on_the_command_line_are_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "small.yaml"
    path.write_text(SUITE)

    for arguments, expected in [
        (["run", str(tmp_path / "none.yaml")], "Cannot read"),
        (["run", str(path), "--case", "typo"], "no case named typo"),
        (["run", str(path), "--tag", "typo"], "No case matches"),
        (["run", str(path), "--runs", "0"], "at least 1"),
        (["compare", str(path), str(path)], "not a result file"),
    ]:
        assert main(arguments, FakeModel(), FakeModel()) == 2
        assert expected in capsys.readouterr().err


def test_two_reports_can_be_compared() -> None:
    old = run(suite([CASE, CASE | {"id": "b"}]), answer("Hi"), answer(""))
    new = run(suite([CASE, CASE | {"id": "b"}]), answer(""), answer("Hi"))
    other = run(suite([CASE]), answer("Hi"))

    lines = [line.split() for line in format_comparison(old, new).splitlines()]
    assert ["a", "1/1", "0/1", "worse"] in lines
    assert ["b", "0/1", "1/1", "better"] in lines
    assert "Warning" not in format_comparison(old, new)
    assert "suites are different" in format_comparison(old, other)


def test_a_report_survives_a_trip_through_json() -> None:
    report = run(suite([CASE]), ask_tools(call("time_get_time", "{}")), answer("Hi"))

    assert Report.model_validate_json(report.model_dump_json()) == report
    assert json.loads(report.model_dump_json())["trials"][0]["case_id"] == "a"


def test_the_suite_sets_the_time_limit_for_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    limits: list[float] = []

    def spy(
        model: Model,
        store: EventStore,
        *,
        tool_timeout_seconds: float,
        **others: Any,  # noqa: ANN401
    ) -> Agent:
        limits.append(tool_timeout_seconds)
        return create_agent(model, store, tool_timeout_seconds=tool_timeout_seconds, **others)

    monkeypatch.setattr("jarvis_evals.runner.create_agent", spy)

    run(suite([CASE], tool_timeout_seconds=7), answer("Hi"))
    run(suite([CASE]), answer("Hi"))

    assert limits == [7, 30]
