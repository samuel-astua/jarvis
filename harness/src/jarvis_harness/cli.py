"""Command line for the agent."""

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path

from jarvis_harness.agent import Agent, AgentResponse, RunLimits, StopReason
from jarvis_harness.default_agent import create_agent
from jarvis_harness.events import JsonLinesLog
from jarvis_harness.messages import format_messages
from jarvis_harness.model import ChatCompletionsModel, Model, ModelInfo
from jarvis_harness.tools import DEFAULT_TIMEOUT_SECONDS


def main(argv: Sequence[str] | None = None, model: Model | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent", description="Talk to the agent.")
    parser.add_argument("question", nargs="?", help="leave it out to start a chat")
    parser.add_argument("--model", default="lfm3:1.7b", help="default: %(default)s")
    parser.add_argument(
        "--url", default="http://127.0.0.1:11434/v1", help="model server, default: %(default)s"
    )
    parser.add_argument("--notes", type=Path, default=Path("notes"), help="folder with notes")
    parser.add_argument("--logs", type=Path, default=Path("logs"), help="folder for the logs")
    parser.add_argument(
        "--tool-timeout",
        type=_positive(float),
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help="time limit for each tool, default: %(default)g",
    )
    parser.add_argument(
        "--max-seconds", type=_positive(float), metavar="N", help="time limit for a run"
    )
    parser.add_argument(
        "--max-tokens", type=_positive(int), metavar="N", help="token limit for a run"
    )
    parser.add_argument("--steps", action="store_true", help="show every message of each run")
    parser.add_argument(
        "--version", action="version", version=f"agent {version('jarvis-agentic-harness')}"
    )
    options = parser.parse_args(argv)

    agent = create_agent(
        model or ChatCompletionsModel(ModelInfo(name=options.model, base_url=options.url)),
        JsonLinesLog(options.logs),
        notes=options.notes,
        tool_timeout_seconds=options.tool_timeout,
        limits=RunLimits(seconds=options.max_seconds, tokens=options.max_tokens),
    )
    if options.question is None:
        return _chat(agent, show_steps=options.steps)
    response = agent.run(options.question)
    _show(response, show_steps=options.steps)
    return 0 if response.stop_reason is StopReason.ANSWERED else 1


def _positive[T: (int, float)](kind: type[T]) -> Callable[[str], T]:
    def parse(text: str) -> T:
        value = kind(text)
        if not 0 < value < math.inf:
            raise argparse.ArgumentTypeError("must be more than 0")
        return value

    return parse


def _chat(agent: Agent, *, show_steps: bool) -> int:
    print("Type a message. Ctrl-C stops an answer, Ctrl-D leaves.")
    context = agent.new_context()
    while True:
        try:
            text = input("> ").strip()
        except EOFError, KeyboardInterrupt:
            print()
            return 0
        if text:
            _show(agent.run(text, context), show_steps=show_steps)


def _show(response: AgentResponse, *, show_steps: bool) -> None:
    if show_steps:
        print(format_messages(response.messages), end="\n\n")
    if response.stop_reason is StopReason.ANSWERED:
        if not show_steps:
            print(response.text)
        return
    if response.text:
        print(response.text)
    print(f"Stopped: {response.stop_reason}", file=sys.stderr)
