"""Command line for the agent."""

import argparse
import math
import os
import select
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
from jarvis_harness.embeddings import DEFAULT_EMBEDDING_MODEL, ApiEmbedder
from jarvis_harness.events import EventStore, FileStore, StoreError
from jarvis_harness.gateway import DEFAULT_URL, DEFAULT_USER, Approvals, GatewayError, ToolGateway
from jarvis_harness.history import ChatSummary, summarize
from jarvis_harness.memory import MemoryBook, MemoryFiles, MemoryStore
from jarvis_harness.memory_tools import make_save, make_search
from jarvis_harness.messages import ToolCall, format_messages
from jarvis_harness.model import ChatCompletionsModel, Model
from jarvis_harness.model_options import (
    HELP,
    LOCAL_URL,
    ModelOptionsError,
    add_model_options,
    choose_model,
)
from jarvis_harness.noticing import Noticer, WholeChatNoticer
from jarvis_harness.postgres import PostgresMemories, PostgresStore
from jarvis_harness.prompt import TerminalPrompt
from jarvis_harness.reviewing import Reviewer
from jarvis_harness.secret_check import SecretJudge
from jarvis_harness.tools import DEFAULT_TIMEOUT_SECONDS, ToolsUnavailableError

PAUSE_SECONDS = 120.0  # Then the agent looks for things to remember.
MOST_QUESTIONS = 3  # About old memories, at the start of a chat.
DATABASE_VARIABLE = "JARVIS_DATABASE_URL"
DEFAULT_KEYS = Path("../../services/tool-gateway/state/keys")


def main(argv: Sequence[str] | None = None, model: Model | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Talk to the agent.",
        epilog=f"{HELP} Chats are saved in files. To save them in Postgres, set "
        f"{DATABASE_VARIABLE} to its address, for example postgresql:///jarvis.",
    )
    parser.add_argument("question", nargs="?", help="leave it out to start a chat")
    add_model_options(parser)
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
    parser.add_argument(
        "--no-memory", action="store_true", help="do not use or save memories about you"
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        metavar="NAME",
        help="finds memories, default: %(default)s",
    )
    parser.add_argument(
        "--embedding-url",
        default=LOCAL_URL,
        metavar="URL",
        help="server of the embedding model, default: %(default)s",
    )
    parser.add_argument("--steps", action="store_true", help="show every message of each run")
    parser.add_argument(
        "--version", action="version", version=f"agent {version('jarvis-agentic-harness')}"
    )
    options = parser.parse_args(argv)

    try:
        with _open_store(options.logs) as store:
            memories = (
                PostgresMemories(store)
                if isinstance(store, PostgresStore)
                else MemoryFiles(options.logs / "memory")
            )
            return _run(options, store, memories, model)
    except (ModelOptionsError, StoreError, UnknownOutcomeError, ToolsUnavailableError) as error:
        print(error, file=sys.stderr)
        return 2


def _open_store(folder: Path) -> AbstractContextManager[EventStore]:
    url = os.environ.get(DATABASE_VARIABLE)
    return PostgresStore(url) if url else nullcontext(FileStore(folder))


def _run(
    options: argparse.Namespace, store: EventStore, memories: MemoryStore, model: Model | None
) -> int:
    if options.list:
        _show_chats(_saved_chats(store))
        return 0
    user = Approvals(options.gateway, options.keys, options.user)
    embedder = None if model else ApiEmbedder(options.embedding_url, options.embedding_model)
    is_large = not options.small_model
    book = (
        None
        if options.no_memory
        else MemoryBook(memories, options.user, embedder, has_summaries=is_large)
    )
    if options.question and (shown := run_command(options.question.strip(), user, memory=book)):
        print(shown)
        return 0
    if model is None:
        info, key = choose_model(options)
        model = ChatCompletionsModel(info, key=key)
    is_secret = SecretJudge(model)
    memory_tools = [make_search(book.search)] if book and is_large else []
    # Text from a pipe can be from anybody, so the model cannot save anything from it.
    if book and is_large and sys.stdin.isatty():
        memory_tools.append(make_save(book, user.is_untrusted, is_secret))
    noticer = WholeChatNoticer if is_large else Noticer
    reviewer = book and Reviewer(
        book,
        noticer(model, is_wanted=lambda: not _is_typing()),
        store,
        user.is_untrusted,
        is_secret,
        model_saves=is_large,
    )
    agent = create_agent(
        model,
        store,
        tools=ToolGateway(options.gateway, options.keys, options.user),
        owner=TerminalPrompt(user),
        tool_timeout_seconds=options.tool_timeout,
        limits=RunLimits(seconds=options.max_seconds, tokens=options.max_tokens),
        memory=book,
        memory_tools=memory_tools,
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
        chat = Chat(agent, context or agent.new_context(), user, book, reviewer, options.steps)
        return chat.run()
    context = context or agent.new_context()
    for line in reviewer.before_request(options.question, context) if reviewer else []:
        print(line, file=sys.stderr)
    response = agent.run(options.question, context)
    _show(response, show_steps=options.steps)
    if reviewer:
        for line in reviewer.after_request(options.question, context, response.messages):
            print(line, file=sys.stderr)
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


def _is_typing() -> bool:
    """Whether the user finished a line that nobody has read yet."""
    return sys.stdin.isatty() and bool(select.select([sys.stdin], [], [], 0)[0])


class Chat:
    """A chat in the terminal. In a pause and at the end, it looks for things to remember."""

    def __init__(
        self,
        agent: Agent,
        context: Context,
        user: Approvals,
        book: MemoryBook | None,
        reviewer: Reviewer | None,
        show_steps: bool,
    ) -> None:
        self._agent = agent
        self._context = context
        self._user = user
        self._book = book
        # Text from a pipe can be from anybody, so it is never remembered by itself.
        self._reviewer = reviewer if sys.stdin.isatty() else None
        self._show_steps = show_steps

    def run(self) -> int:
        print("Type a message. Ctrl-C stops an answer, Ctrl-D leaves. /help shows the commands.")
        self._check_old_memories()
        while True:
            try:
                text = self._read()
            except EOFError, KeyboardInterrupt:
                print()
                self._review()
                return 0
            if shown := run_command(
                text, self._user, lambda: self._agent.context_use(self._context), self._book
            ):
                print(shown)
            elif text:
                self._answer(text)

    def _answer(self, text: str) -> None:
        for line in self._reviewer.before_request(text, self._context) if self._reviewer else []:
            print(line)
        response = self._agent.run(text, self._context)
        _show(response, show_steps=self._show_steps)
        if self._reviewer:
            for line in self._reviewer.after_request(text, self._context, response.messages):
                print(line)
            self._reviewer.mark(self._context)

    def _read(self) -> str:
        if self._reviewer and self._reviewer.has_work:
            print("> ", end="", flush=True)
            if not select.select([sys.stdin], [], [], PAUSE_SECONDS)[0]:
                print()
                self._review()
                print("> ", end="", flush=True)
            return input().strip()
        return input("> ").strip()

    def _review(self) -> None:
        if not self._reviewer or not self._reviewer.has_work:
            return
        print("Looking for things to remember. Ctrl-C skips this.", file=sys.stderr)
        with suppress(KeyboardInterrupt):  # The next pause or chat does it.
            for line in self._reviewer.review():
                print(line)

    def _check_old_memories(self) -> None:
        """Ask about the memories that may no longer be true. Enter asks again the next time."""
        if not self._reviewer or not self._book:
            return
        for memory in self._book.to_check()[:MOST_QUESTIONS]:
            print(f"You said on {memory.day:%Y-%m-%d}: {memory.text}")
            try:
                while answer := input("Is this still true? yes, no, or until when: ").strip():
                    if shown := self._reviewer.check(memory, answer):
                        print(shown)
                        break
            except EOFError, KeyboardInterrupt:
                print()
                return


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
