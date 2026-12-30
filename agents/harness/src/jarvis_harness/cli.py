"""Command line for the agent."""

import argparse
import math
import os
import sys
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext, suppress
from importlib.metadata import version
from pathlib import Path

from jarvis_harness.agent import (
    AfterCrash,
    Agent,
    AgentResponse,
    RunLimits,
    StopReason,
    UnknownOutcomeError,
)
from jarvis_harness.commands import describe_auto, run_command
from jarvis_harness.context import Context
from jarvis_harness.default_agent import create_agent
from jarvis_harness.events import EventStore, FileStore, StoreError
from jarvis_harness.gateway import DEFAULT_URL, DEFAULT_USER, Approvals, GatewayError, ToolGateway
from jarvis_harness.history import ChatSummary, summarize
from jarvis_harness.messages import ToolCall, format_messages
from jarvis_harness.model import ChatCompletionsModel, Model, ModelInfo
from jarvis_harness.postgres import PostgresStore
from jarvis_harness.prompt import TerminalPrompt
from jarvis_harness.tools import DEFAULT_TIMEOUT_SECONDS, ToolsUnavailableError

DATABASE_VARIABLE = "JARVIS_DATABASE_URL"
DEFAULT_KEYS = Path("../../services/tool-gateway/state/keys")


def main(argv: Sequence[str] | None = None, model: Model | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Talk to the agent.",
        epilog=f"Chats are saved in files. To save them in Postgres, set {DATABASE_VARIABLE} "
        "to its address, for example postgresql:///jarvis",
    )
    parser.add_argument("question", nargs="?", help="leave it out to start a chat")
    parser.add_argument("--model", default="lfm3:1.7b", help="default: %(default)s")
    parser.add_argument(
        "--url", default="http://127.0.0.1:11434/v1", help="model server, default: %(default)s"
    )
    parser.add_argument(
        "--context",
        type=_positive(int),
        metavar="TOKENS",
        help="use less context than the model server allows, or set it for a server that does not "
        "say how much it allows. Ollama says it",
    )
    parser.add_argument(
        "--gateway", default=DEFAULT_URL, metavar="URL", help="tool gateway, default: %(default)s"
    )
    parser.add_argument(
        "--keys",
        type=Path,
        default=DEFAULT_KEYS,
        metavar="FOLDER",
        help="folder with the keys for the tool gateway, default: %(default)s",
    )
    parser.add_argument(
        "--user",
        default=DEFAULT_USER,
        metavar="NAME",
        help="who you are for the tool gateway, default: %(default)s",
    )
    parser.add_argument("--logs", type=Path, default=Path("logs"), help="folder for the chats")
    parser.add_argument("--list", action="store_true", help="list the saved chats")
    parser.add_argument(
        "--resume",
        metavar="CHAT",
        help="finish or continue a saved chat: its ID, or `last` for the most recent one",
    )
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

    try:
        with _open_store(options.logs) as store:
            return _run(options, store, model)
    except (StoreError, UnknownOutcomeError, ToolsUnavailableError) as error:
        print(error, file=sys.stderr)
        return 2


def _open_store(folder: Path) -> AbstractContextManager[EventStore]:
    url = os.environ.get(DATABASE_VARIABLE)
    return PostgresStore(url) if url else nullcontext(FileStore(folder))


def _run(options: argparse.Namespace, store: EventStore, model: Model | None) -> int:
    if options.list:
        _show_chats(_saved_chats(store))
        return 0
    user = Approvals(options.gateway, options.keys, options.user)
    if options.question and (shown := run_command(options.question.strip(), user)):
        print(shown)
        return 0
    info = ModelInfo(name=options.model, base_url=options.url, context_tokens=options.context)
    agent = create_agent(
        model or ChatCompletionsModel(info),
        store,
        tools=ToolGateway(options.gateway, options.keys, options.user),
        owner=TerminalPrompt(user),
        tool_timeout_seconds=options.tool_timeout,
        limits=RunLimits(seconds=options.max_seconds, tokens=options.max_tokens),
    )
    _warn_about_auto_mode(user)
    context = None
    if options.resume:
        chat_id = options.resume
        if chat_id == "last":
            chats = _saved_chats(store)
            if not chats:
                raise StoreError("There are no saved chats.")
            chat_id = chats[0].id
        if finished := agent.resume(chat_id, _ask_after_crash):
            _show(finished, show_steps=options.steps)
        context = agent.load(chat_id)
    if options.question is None:
        return _chat(agent, context or agent.new_context(), user, show_steps=options.steps)
    response = agent.run(options.question, context)
    _show(response, show_steps=options.steps)
    return 0 if response.stop_reason is StopReason.ANSWERED else 1


def _warn_about_auto_mode(user: Approvals) -> None:
    with suppress(GatewayError):  # Then no tool can run either, and the agent says so.
        preferences = user.preferences()
        if preferences.auto:
            print(describe_auto(preferences), file=sys.stderr)


def _saved_chats(store: EventStore) -> list[ChatSummary]:
    """Return the chats, the most recent one first. Says how many could not be read."""
    chats: list[ChatSummary] = []
    skipped = 0
    for chat_id in store.context_ids():
        try:
            chats.append(summarize(store.read(chat_id)))
        except StoreError:
            skipped += 1
    if skipped:
        print(f"Skipped {skipped} chats that this version cannot read.", file=sys.stderr)
    return sorted(chats, key=lambda chat: chat.last_used, reverse=True)


def _show_chats(chats: Sequence[ChatSummary]) -> None:
    for chat in chats:
        status = "unfinished" if chat.unfinished else "finished"
        text = " ".join(chat.first_input.split())[:60]
        print(f"{chat.id}  {chat.last_used.astimezone():%Y-%m-%d %H:%M}  {status:<10}  {text}")


def _ask_after_crash(call: ToolCall, request_id: str) -> AfterCrash:
    print(f"The program stopped while this tool was running: {call.name}({call.arguments})")
    print(f"It may have done its work. Check before you choose. Request ID: {request_id}")
    while True:
        try:
            choice = input("[r]un it again or [s]kip it? ").strip().lower()
        except (EOFError, KeyboardInterrupt) as error:
            raise UnknownOutcomeError(call, request_id) from error
        if choice in ("r", "s"):
            return AfterCrash.RUN_AGAIN if choice == "r" else AfterCrash.SKIP


def _positive[T: (int, float)](kind: type[T]) -> Callable[[str], T]:
    def parse(text: str) -> T:
        value = kind(text)
        if not 0 < value < math.inf:
            raise argparse.ArgumentTypeError("must be more than 0")
        return value

    return parse


def _chat(agent: Agent, context: Context, user: Approvals, *, show_steps: bool) -> int:
    print("Type a message. Ctrl-C stops an answer, Ctrl-D leaves. Commands: /auto, /context.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError, KeyboardInterrupt:
            print()
            return 0
        if shown := run_command(text, user, lambda: agent.context_use(context)):
            print(shown)
        elif text:
            _show(agent.run(text, context), show_steps=show_steps)


def _show(response: AgentResponse, *, show_steps: bool) -> None:
    if show_steps:
        print(format_messages(response.messages), end="\n\n")
    if response.stop_reason is StopReason.ANSWERED:
        if not show_steps:
            print(response.text)
        if response.notice:
            print(response.notice, file=sys.stderr)
        return
    if response.text:
        print(response.text)
    print(response.notice or f"Stopped: {response.stop_reason}", file=sys.stderr)
