"""Results of an eval run: saving, showing and comparing them."""

from pathlib import Path

from pydantic import AwareDatetime

from jarvis_evals.checks import JUDGE_TYPES, CheckResult, Status, Transcript
from jarvis_harness.messages import Record, format_messages
from jarvis_harness.model import ModelInfo


class Trial(Record):
    """One run of one case. The transcript is missing if the agent never finished."""

    case_id: str
    number: int
    transcript: Transcript | None
    checks: tuple[CheckResult, ...]

    @property
    def status(self) -> Status:
        """A failed check counts more than an error, because it is a known bad result."""
        statuses = {check.status for check in self.checks}
        for status in (Status.FAILED, Status.ERROR):
            if status in statuses:
                return status
        return Status.PASSED


class Report(Record):
    """All the results of one eval run."""

    suite: str
    suite_fingerprint: str
    label: str
    started: AwareDatetime
    model: ModelInfo
    judge: ModelInfo
    trials: tuple[Trial, ...]

    @property
    def score(self) -> float:
        """The share of trials that passed, from 0 to 1."""
        return sum(t.status is Status.PASSED for t in self.trials) / len(self.trials)

    @property
    def errors(self) -> int:
        return sum(trial.status is Status.ERROR for trial in self.trials)

    def by_case(self) -> dict[str, list[Trial]]:
        cases: dict[str, list[Trial]] = {}
        for trial in self.trials:
            cases.setdefault(trial.case_id, []).append(trial)
        return cases

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        model = "".join(c if c.isalnum() or c in ".-" else "_" for c in self.model.name)
        path = folder / f"{self.started:%Y%m%dT%H%M%S%f}-{self.suite}-{model}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


def _passed(trials: list[Trial]) -> str:
    return f"{sum(trial.status is Status.PASSED for trial in trials)}/{len(trials)}"


def format_trial(trial: Trial) -> str:
    """Show a trial that did not pass, in full, so that a person can judge it."""
    lines = [f"--- {trial.case_id}, run {trial.number}: {trial.status}"]
    lines += [
        f"{check.status}: {check.type}: {check.detail}"
        for check in trial.checks
        if check.status is not Status.PASSED
    ]
    if trial.transcript:
        lines += ["", *(format_messages(r.messages) for r in trial.transcript.responses)]
    return "\n".join(lines)


def format_report(report: Report) -> str:
    cases = report.by_case()
    width = max(len(case_id) for case_id in cases)
    lines = [f"{case_id:<{width}}  {_passed(trials)}" for case_id, trials in cases.items()]
    checks = [check for trial in report.trials for check in trial.checks]
    lines += ["", f"Score: {_passed(list(report.trials))} ({report.score:.0%})"]
    for title, by_judge in (("Checks by code", False), ("Checks by the judge", True)):
        group = [check for check in checks if (check.type in JUDGE_TYPES) == by_judge]
        if group:
            passed = sum(check.status is Status.PASSED for check in group)
            lines.append(f"{title}: {passed}/{len(group)}")
    if report.errors:
        lines.append(f"Errors: {report.errors} runs could not be graded")
    lines.append(f"Model: {report.model.name}, judge: {report.judge.name}")
    return "\n".join(lines)


def format_comparison(old: Report, new: Report) -> str:
    """Show how each case changed between two reports."""
    old_cases, new_cases = old.by_case(), new.by_case()
    case_ids = list(old_cases | new_cases)
    width = max(len(case_id) for case_id in case_ids)
    lines = [f"{'':<{width}}  {'old':>5}  {'new':>5}"]
    for case_id in case_ids:
        before, after = old_cases.get(case_id), new_cases.get(case_id)
        row = f"{case_id:<{width}}  {_passed(before) if before else '-':>5}"
        row += f"  {_passed(after) if after else '-':>5}"
        if before and after:
            change = _rate(after) - _rate(before)
            row += "  better" if change > 0 else "  worse" if change < 0 else ""
        lines.append(row)
    lines += ["", f"Old: {_describe(old)}", f"New: {_describe(new)}"]
    if old.suite_fingerprint != new.suite_fingerprint:
        lines.append("Warning: the suites are different, so the scores may not be comparable.")
    if old.judge != new.judge:
        lines.append("Warning: the judges are different.")
    lines.append("A change of one run in a case can be chance. Use more runs to be sure.")
    return "\n".join(lines)


def _rate(trials: list[Trial]) -> float:
    return sum(trial.status is Status.PASSED for trial in trials) / len(trials)


def _describe(report: Report) -> str:
    label = f" [{report.label}]" if report.label else ""
    return f"{report.score:.0%}, {report.model.name}, {report.started:%Y-%m-%d %H:%M} UTC{label}"
