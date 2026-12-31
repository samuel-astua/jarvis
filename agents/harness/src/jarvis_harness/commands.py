"""Commands that the user types in a chat, such as /auto. The model never sees them.

This is plain code with the key of the user, so the model cannot turn on auto mode.
"""

import re
import sys
from collections.abc import Callable

from jarvis_harness.agent import ContextUse
from jarvis_harness.gateway import Approvals, GatewayError, Preferences
from jarvis_harness.memory import MemoryBook, MemoryProblem
from jarvis_harness.model import ModelError
from jarvis_harness.reviewing import describe_memories, describe_saved, describe_source

AUTO_USAGE = "Use /auto, /auto on, /auto on 1h or /auto off."
MEMORY_USAGE = (
    "Use /memories, /memories all, /memories 12, /remember TEXT, /forget 12, /correct 12 TEXT, "
    "/always 12, /always 12 off or /undo."
)
COMMANDS = f"{AUTO_USAGE} {MEMORY_USAGE} Or use /context."
_COMMAND = re.compile(r"/[a-z]+(\s.*)?", re.DOTALL)
_TIME = re.compile(r"(?=\d)(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")


def run_command(
    text: str,
    user: Approvals,
    context_use: Callable[[], ContextUse] | None = None,
    memory: MemoryBook | None = None,
) -> str | None:
    """Return what to show, or None if this is a message for the model.

    `context_use` is missing outside a chat.
    """
    if not _COMMAND.fullmatch(text):
        return None
    try:
        match text.split():
            case ["/auto"]:
                return describe_auto(user.preferences())
            case ["/auto", "off"]:
                return describe_auto(user.set_auto(on=False))
            case ["/auto", "on", *_] if not sys.stdin.isatty():
                # Text from a pipe can be from anybody.
                return "Only a real terminal can turn on auto mode. Nothing changed."
            case ["/auto", "on"]:
                return describe_auto(user.set_auto(on=True))
            case ["/auto", "on", time] if seconds := _seconds(time):
                return describe_auto(user.set_auto(on=True, for_seconds=seconds))
            case ["/auto", *_]:
                return AUTO_USAGE
            case ["/help"]:
                return COMMANDS
            case ["/context"]:
                if context_use is None:
                    return "Use /context in a chat. It shows how full the context is."
                return describe_context(context_use())
            case ["/memories" | "/remember" | "/forget" | "/correct" | "/always" | "/undo", *_]:
                if memory is None:
                    return "Memory is off."
                if not text.startswith("/memories") and not sys.stdin.isatty():
                    return "Only a real terminal can change memories. Nothing changed."
                return _memory_command(text, memory)
            case [command, *_]:
                return f"There is no command {command}. {COMMANDS}"
            case _:
                return None
    except (GatewayError, MemoryProblem, ModelError) as error:
        return str(error)


def _memory_command(text: str, memory: MemoryBook) -> str:
    match text.split(maxsplit=2):
        case ["/memories"]:
            kept = memory.read().items.values()
            today = memory.today
            shown = [m for m in kept if m.is_active(today) or m.needs_check(today)]
            older = len(kept) - len(shown)
            hint = f"\n{older} older ones: /memories all" if older else ""
            return describe_memories(shown, today) + hint
        case ["/memories", "all"]:
            return describe_memories(list(memory.read().items.values()), memory.today)
        case ["/memories", number] if number.isdecimal():
            return describe_source(memory.get(int(number)), memory.today)
        case ["/remember", *_] if wanted := text.removeprefix("/remember").strip():
            return describe_saved(memory.remember(wanted))
        case ["/forget", number] if number.isdecimal():
            return f"Forgotten: {memory.forget(int(number)).text}"
        case ["/correct", number, new] if number.isdecimal():
            return describe_saved(memory.correct(int(number), new.strip()))
        case ["/always", number] if number.isdecimal():
            return f"In every chat: {memory.set_always(int(number), on=True).text}"
        case ["/always", number, "off"] if number.isdecimal():
            return f"Only when it fits: {memory.set_always(int(number), on=False).text}"
        case ["/undo"]:
            last = memory.undo()
            if not last.saved and not last.replaced:
                return "There is nothing to undo."
            return f"Undone: {len(last.saved)} saved, {len(last.replaced)} replaced."
        case _:
            return MEMORY_USAGE


def describe_auto(preferences: Preferences) -> str:
    if not preferences.auto:
        return "Auto mode is off."
    until = preferences.auto_until
    end = f" until {until.astimezone():%Y-%m-%d %H:%M}" if until else ""
    return f"AUTO MODE is on{end}: tools run without asking you. Turn it off with /auto off"


def describe_context(use: ContextUse) -> str:
    return (
        f"{use.model}, context {use.context_tokens:,}. "
        f"Using about {use.used_tokens:,} of {use.most_tokens:,} tokens.\n"
        f"Messages: {use.messages}. Summaries of older ones: {use.summaries}."
    )


def _seconds(time: str) -> int:
    parts = _TIME.fullmatch(time)
    if not parts:
        return 0
    hours, minutes, seconds = (int(part or 0) for part in parts.groups())
    return hours * 3600 + minutes * 60 + seconds
