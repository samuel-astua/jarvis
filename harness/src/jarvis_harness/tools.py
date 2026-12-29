"""Tools that the agent can run."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import JsonValue

from jarvis_harness.messages import ToolCall, ToolMessage


@dataclass(frozen=True)
class Tool:
    """A function the model can ask for. `parameters` is a JSON schema."""

    name: str
    description: str
    parameters: Mapping[str, JsonValue]
    function: Callable[..., str]

    def describe(self) -> dict[str, JsonValue]:
        """Return what the model is told about this tool."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.parameters),
        }


class Toolbox:
    """The tools available to an agent. Tools may run at the same time, in threads."""

    def __init__(self, tools: Sequence[Tool] = ()) -> None:
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("Two tools have the same name.")

    @property
    def tools(self) -> tuple[Tool, ...]:
        return tuple(self._tools.values())

    def run(self, call: ToolCall) -> ToolMessage:
        """Run a tool call. A failure becomes a result that the model can read."""
        try:
            content, is_error = self._run(call), False
        except Exception as error:
            content, is_error = f"{type(error).__name__}: {error}", True
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content, is_error=is_error)

    def _run(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if tool is None:
            names = ", ".join(self._tools) or "none"
            raise LookupError(f"There is no tool named {call.name!r}. Available tools: {names}.")
        return tool.function(**call.parse_arguments())


def _text_parameter(name: str, description: str) -> dict[str, JsonValue]:
    return {
        "type": "object",
        "properties": {name: {"type": "string", "description": description}},
        "required": [name],
        "additionalProperties": False,
    }


def get_time_tool(now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> Tool:
    """Create the tool that tells the time. Tests can pass a fixed clock."""

    def get_time(timezone: str) -> str:
        try:
            zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError, OSError) as error:
            raise ValueError(
                f"Unknown timezone {timezone!r}. Use a name such as Europe/Paris."
            ) from error
        return now().astimezone(zone).isoformat(timespec="seconds")

    return Tool(
        name="get_time",
        description="Get the current date and time in a timezone.",
        parameters=_text_parameter("timezone", "IANA name, for example Europe/Paris"),
        function=get_time,
    )


def read_note_tool(folder: Path) -> Tool:
    """Create the tool that reads notes. It never reads outside `folder`."""
    root = folder.resolve()

    def is_note(path: Path) -> bool:
        return path.resolve().is_relative_to(root) and path.is_file()

    def read_note(name: str) -> str:
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise PermissionError("Notes can only be read from the notes folder.")
        if not is_note(path):
            found = sorted(p.name for p in root.iterdir() if is_note(p)) if root.is_dir() else []
            names = ", ".join(found) or "none"
            raise FileNotFoundError(f"There is no note named {name!r}. Existing notes: {names}.")
        return path.read_text(encoding="utf-8")

    return Tool(
        name="read_note",
        description="Read the full text of one note.",
        parameters=_text_parameter("name", "File name of the note, for example groceries.md"),
        function=read_note,
    )
