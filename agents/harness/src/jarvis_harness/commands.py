"""Commands that the user types in a chat, such as /auto. The model never sees them.

This is plain code with the key of the user, so the model cannot turn on auto mode.
"""

import re
import sys

from jarvis_harness.gateway import Approvals, GatewayError, Preferences

AUTO_USAGE = "Use /auto, /auto on, /auto on 1h or /auto off."
_COMMAND = re.compile(r"/[a-z]+(\s.*)?", re.DOTALL)
_TIME = re.compile(r"(?=\d)(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")


def run_command(text: str, user: Approvals) -> str | None:
    """Return what to show, or None if this is a message for the model."""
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
            case [command, *_]:
                return f"There is no command {command}. {AUTO_USAGE}"
            case _:
                return None
    except GatewayError as error:
        return str(error)


def describe_auto(preferences: Preferences) -> str:
    if not preferences.auto:
        return "Auto mode is off."
    until = preferences.auto_until
    end = f" until {until.astimezone():%Y-%m-%d %H:%M}" if until else ""
    return f"AUTO MODE is on{end}: tools run without asking you. Turn it off with /auto off"


def _seconds(time: str) -> int:
    parts = _TIME.fullmatch(time)
    if not parts:
        return 0
    hours, minutes, seconds = (int(part or 0) for part in parts.groups())
    return hours * 3600 + minutes * 60 + seconds
