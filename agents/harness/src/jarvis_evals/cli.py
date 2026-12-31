"""Command line for the evals."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from jarvis_evals.checks import Status
from jarvis_evals.judge import Judge
from jarvis_evals.memory import PARTS, load_memory_suite, run_memory_suite
from jarvis_evals.report import Report, Trial, format_comparison, format_report, format_trial
from jarvis_evals.runner import AgentTarget, run_suite
from jarvis_evals.suite import SuiteError, load_suite
from jarvis_harness.cli import KEY_VARIABLE
from jarvis_harness.embeddings import DEFAULT_EMBEDDING_MODEL, ApiEmbedder
from jarvis_harness.model import ChatCompletionsModel, Model, ModelInfo


def main(
    argv: Sequence[str] | None = None, model: Model | None = None, judge: Model | None = None
) -> int:
    parser = argparse.ArgumentParser(prog="evals", description="Measure how well the agent works.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run a suite and print a score")
    run.add_argument("suite", type=Path, help="YAML or JSON file")
    run.add_argument("--case", action="append", default=[], help="run only this case; repeatable")
    run.add_argument("--tag", action="append", default=[], help="run only this tag; repeatable")
    run.add_argument("--runs", type=int, help="runs for each case, default: set by the suite")
    run.add_argument("--model", default="lfm3:1.7b", help="default: %(default)s")
    run.add_argument("--url", default="http://127.0.0.1:11434/v1", help="default: %(default)s")
    run.add_argument(
        "--context", type=int, metavar="TOKENS", help="use less context than the server allows"
    )
    run.add_argument("--judge-model", help="default: same as --model")
    run.add_argument("--judge-url", help="default: same as --url")
    run.add_argument(
        "--judge-context", type=int, metavar="TOKENS", help="if its server does not say it"
    )
    run.add_argument("--label", default="", help="a note to recognize this run later")
    run.add_argument("--results", type=Path, default=Path("eval-results"), help="results folder")
    run.add_argument("--min-score", type=float, default=0, help="fail below this score, 0 to 100")

    compare = commands.add_parser("compare", help="compare two result files")
    compare.add_argument("old", type=Path)
    compare.add_argument("new", type=Path)

    memory = commands.add_parser("memory", help="measure what the agent remembers")
    memory.add_argument("suite", type=Path, help="YAML file")
    memory.add_argument("--part", action="append", choices=PARTS, help="run only this; repeatable")
    memory.add_argument("--chat", action="append", default=[], help="use only this; repeatable")
    memory.add_argument("--model", default="lfm3:1.7b", help="default: %(default)s")
    memory.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, metavar="NAME")
    memory.add_argument("--url", default="http://127.0.0.1:11434/v1", help="default: %(default)s")
    memory.add_argument(
        "--context", type=int, metavar="TOKENS", help="if the server does not say it"
    )
    memory.add_argument("--embedding-url", metavar="URL", help="default: the same as --url")
    memory.add_argument("--large-model", action="store_true", help="as for the agent")
    memory.add_argument(
        "--pause", type=float, default=0, metavar="SECONDS", help="wait between chats, to stay cool"
    )

    options = parser.parse_args(argv)
    try:
        if options.command == "compare":
            print(format_comparison(_read_report(options.old), _read_report(options.new)))
            return 0
        if options.command == "memory":
            return _run_memory(options, model)
        return _run(options, model, judge)
    except SuiteError as error:
        print(error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Nothing was saved.", file=sys.stderr)
        return 130


def _run(options: argparse.Namespace, model: Model | None, judge: Model | None) -> int:
    suite = load_suite(options.suite)
    unknown = set(options.case) - {case.id for case in suite.cases}
    if unknown:
        raise SuiteError(f"There is no case named {', '.join(sorted(unknown))}.")
    cases = [
        case
        for case in suite.cases
        if (not options.case or case.id in options.case)
        and (not options.tag or set(options.tag) & set(case.tags))
    ]
    if not cases:
        raise SuiteError("No case matches these options.")
    if options.runs is not None and options.runs < 1:
        raise SuiteError("--runs must be at least 1.")

    model = model or _model(options.model, options.url, options.context)
    judge_name = options.judge_model or options.model
    if judge is None and options.judge_url:
        # The key is for the server of the agent's model, so another server does not get it.
        judge = _model(judge_name, options.judge_url, options.judge_context, key="")
    judge = judge or _model(judge_name, options.url, options.judge_context)
    report = run_suite(
        suite,
        AgentTarget(model),
        Judge(judge),
        cases=cases,
        runs=options.runs,
        label=options.label,
        on_trial=_show_progress,
    )
    for trial in report.trials:
        if trial.status is not Status.PASSED:
            print(format_trial(trial), end="\n\n")
    print(format_report(report))
    print(f"Saved: {report.save(options.results)}")
    return 1 if report.errors or report.score * 100 < options.min_score else 0


def _model(name: str, url: str, context: int | None, key: str | None = None) -> Model:
    info = ModelInfo(name=name, base_url=url, context_tokens=context)
    key = os.environ.get(KEY_VARIABLE, "") if key is None else key
    return ChatCompletionsModel(info, key=key)


def _run_memory(options: argparse.Namespace, model: Model | None) -> int:
    scores = run_memory_suite(
        load_memory_suite(options.suite),
        model or _model(options.model, options.url, options.context),
        ApiEmbedder(options.embedding_url or options.url, options.embedding_model),
        options.part or PARTS,
        options.chat,
        options.pause,
        options.large_model,
    )
    print("\n".join(str(score) for score in scores))
    return 0


def _show_progress(trial: Trial) -> None:
    print(f"{trial.case_id} {trial.number}: {trial.status}", file=sys.stderr, flush=True)


def _read_report(path: Path) -> Report:
    try:
        return Report.model_validate_json(path.read_bytes())
    except OSError as error:
        raise SuiteError(f"Cannot read {path}: {error.strerror}") from error
    except ValidationError as error:
        raise SuiteError(f"{path} is not a result file.") from error
