"""Tools that the agent can run."""

import inspect
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Queue
from typing import Annotated, Any, get_args, get_origin, get_type_hints, overload
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, create_model
from pydantic.json_schema import GenerateJsonSchema

from jarvis_harness.messages import ToolCall, ToolMessage

DEFAULT_TIMEOUT_SECONDS = 30.0


class RequestId(str):
    """The unique ID of a tool call.

    A tool that takes an argument of this type receives the ID. The model does not see it. The ID
    stays the same when a call is repeated after a crash, so a tool can recognize work it already
    did.
    """

    __slots__ = ()


@dataclass(frozen=True)
class Tool:
    """Something the model can ask for. Usually made from a function with `tool`.

    `arguments` checks what the model sends, and is also the schema that the model sees.
    Without `timeout_seconds`, the time limit of the agent applies.
    `safe_to_repeat` means that running it twice does no harm, such as when it only reads. After a
    crash, only these tools run again without asking.
    """

    name: str
    description: str
    arguments: type[BaseModel]
    function: Callable[..., str]
    timeout_seconds: float | None = None
    safe_to_repeat: bool = False
    request_id_argument: str | None = None

    def __post_init__(self) -> None:
        if self.timeout_seconds is not None:
            _check_timeout(self.timeout_seconds)

    def describe(self) -> dict[str, JsonValue]:
        """Return what the model is told about this tool."""
        schema = self.arguments.model_json_schema(schema_generator=_SchemaWithoutTitles)
        schema.pop("title", None)
        return {"name": self.name, "description": self.description, "parameters": schema}

    def run(self, call: ToolCall, request_id: str) -> str:
        """Check the arguments of a call and run the function."""
        try:
            checked = self.arguments.model_validate(call.parse_arguments())
        except ValidationError as error:
            raise InvalidCallError(self._explain(error)) from error
        except ValueError as error:
            raise InvalidCallError(f"Invalid arguments for {self.name}: {error}") from error
        values = {name: getattr(checked, name) for name in type(checked).model_fields}
        if self.request_id_argument:
            values[self.request_id_argument] = RequestId(request_id)
        return self.function(**values)

    def _explain(self, error: ValidationError) -> str:
        problems: list[str] = []
        for item in error.errors():
            name = ".".join(str(part) for part in item["loc"])
            match item["type"]:
                case "missing":
                    problems.append(f"`{name}` is missing")
                case "extra_forbidden":
                    problems.append(f"`{name}` is not known")
                case _:
                    problems.append(f"`{name}`: {item['msg']}")
        known = ", ".join(f"`{name}`" for name in self.arguments.model_fields) or "none"
        return (
            f"Invalid arguments for {self.name}: {'; '.join(problems)}. Known arguments: {known}."
        )


class InvalidCallError(Exception):
    """The model asked for something that cannot be run. The message tells it how to fix that."""


class _SchemaWithoutTitles(GenerateJsonSchema):
    """Leaves out titles, which only repeat the names."""

    def field_title_should_be_set(self, schema: Any) -> bool:  # noqa: ANN401
        return False


@overload
def tool(
    function: Callable[..., str],
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float | None = None,
    safe_to_repeat: bool = False,
) -> Tool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float | None = None,
    safe_to_repeat: bool = False,
) -> Callable[[Callable[..., str]], Tool]: ...


def tool(
    function: Callable[..., str] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float | None = None,
    safe_to_repeat: bool = False,
) -> Tool | Callable[[Callable[..., str]], Tool]:
    """Turn a function into a tool. Use it as `@tool` or `@tool(timeout_seconds=5)`.

    The name, the docstring and the types of the function become what the model sees.
    `Annotated[str, "..."]` describes an argument.
    """

    def make(function: Callable[..., str]) -> Tool:
        tool_name = name or function.__name__
        text = description or inspect.getdoc(function)
        if not text:
            raise TypeError(f"The tool {tool_name} needs a docstring, so that the model knows it.")
        arguments, request_id_argument = _arguments_model(tool_name, function)
        return Tool(
            tool_name,
            text,
            arguments,
            function,
            timeout_seconds,
            safe_to_repeat,
            request_id_argument,
        )

    return make if function is None else make(function)


def _arguments_model(
    tool_name: str, function: Callable[..., str]
) -> tuple[type[BaseModel], str | None]:
    """Return the arguments the model sends, and the name of the one that takes the request ID."""
    hints = get_type_hints(function, include_extras=True)
    fields: dict[str, Any] = {}
    request_id_argument: str | None = None
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            raise TypeError(f"The tool {tool_name} has an argument that cannot be named: {name}.")
        if name not in hints:
            raise TypeError(f"The argument {name} of the tool {tool_name} needs a type.")
        hint = hints[name]
        if hint is RequestId:
            request_id_argument = name
            continue
        texts = [extra for extra in get_args(hint)[1:] if isinstance(extra, str)]
        if get_origin(hint) is Annotated and texts:
            hint = Annotated[hint, Field(description=" ".join(texts))]
        required = parameter.default is parameter.empty
        fields[name] = (hint, ... if required else parameter.default)
    config = ConfigDict(extra="forbid", protected_namespaces=())
    return create_model(tool_name, __config__=config, **fields), request_id_argument


def _check_timeout(seconds: float) -> None:
    if not 0 < seconds <= threading.TIMEOUT_MAX:
        raise ValueError("A tool time limit must be more than 0 seconds.")


class Toolbox:
    """The tools available to an agent."""

    def __init__(
        self, tools: Sequence[Tool] = (), timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    ) -> None:
        _check_timeout(timeout_seconds)
        self._tools = {tool.name: tool for tool in tools}
        self._timeout_seconds = timeout_seconds
        if len(self._tools) != len(tools):
            raise ValueError("Two tools have the same name.")

    @property
    def tools(self) -> tuple[Tool, ...]:
        return tuple(self._tools.values())

    def run(
        self, calls: Sequence[ToolCall], request_id: Callable[[ToolCall], str]
    ) -> Iterator[ToolMessage]:
        """Run the calls at the same time and return each result as soon as it is ready.

        Every call gets a result: a failure or a timeout becomes an error the model can read.
        Python cannot stop a thread, so a tool that timed out may still finish later. Its result is
        then ignored. The threads are daemons, so a stuck tool does not keep the program open.
        """
        results: Queue[ToolMessage] = Queue()
        started = time.monotonic()
        waiting = {call.id: call for call in calls}

        def work(call: ToolCall) -> None:
            results.put(self._result(call, request_id(call)))

        for call in calls:
            threading.Thread(target=work, args=(call,), daemon=True).start()
        while waiting:
            next_deadline = started + min(self._timeout(call) for call in waiting.values())
            try:
                result = results.get(timeout=max(0, next_deadline - time.monotonic()))
            except Empty:
                late = [
                    call
                    for call in waiting.values()
                    if time.monotonic() >= started + self._timeout(call)
                ]
                for call in late:
                    del waiting[call.id]
                    yield _error(
                        call,
                        f"Timed out: {call.name} gave no result within {self._timeout(call):g} "
                        "seconds. It may still finish in the background.",
                    )
                continue
            if waiting.pop(result.tool_call_id, None):
                yield result

    def is_safe_to_repeat(self, call: ToolCall) -> bool:
        tool = self._tools.get(call.name)
        return tool is None or tool.safe_to_repeat  # An unknown tool never runs.

    def _timeout(self, call: ToolCall) -> float:
        tool = self._tools.get(call.name)
        return (
            self._timeout_seconds if tool is None else tool.timeout_seconds or self._timeout_seconds
        )

    def _result(self, call: ToolCall, request_id: str) -> ToolMessage:
        tool = self._tools.get(call.name)
        if tool is None:
            names = ", ".join(self._tools) or "none"
            return _error(call, f"There is no tool named {call.name!r}. Available tools: {names}.")
        try:
            return ToolMessage(
                tool_call_id=call.id, name=call.name, content=tool.run(call, request_id)
            )
        except InvalidCallError as error:
            return _error(call, str(error))
        except Exception as error:
            return _error(call, f"{type(error).__name__}: {error}")


def _error(call: ToolCall, text: str) -> ToolMessage:
    return ToolMessage(tool_call_id=call.id, name=call.name, content=text, is_error=True)


def get_time_tool(now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> Tool:
    """Create the tool that tells the time. Tests can pass a fixed clock."""

    @tool(safe_to_repeat=True)
    def get_time(
        timezone: Annotated[str, "IANA name, for example Europe/Paris"],
    ) -> str:
        """Get the current date and time in a timezone."""
        try:
            zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError, OSError) as error:
            raise ValueError(
                f"Unknown timezone {timezone!r}. Use a name such as Europe/Paris."
            ) from error
        return now().astimezone(zone).isoformat(timespec="seconds")

    return get_time


def read_note_tool(folder: Path) -> Tool:
    """Create the tool that reads notes. It never reads outside `folder`."""
    root = folder.resolve()

    def is_note(path: Path) -> bool:
        return path.resolve().is_relative_to(root) and path.is_file()

    @tool(safe_to_repeat=True)
    def read_note(
        name: Annotated[str, "File name of the note, for example groceries.md"],
    ) -> str:
        """Read the full text of one note."""
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise PermissionError("Notes can only be read from the notes folder.")
        if not is_note(path):
            found = sorted(p.name for p in root.iterdir() if is_note(p)) if root.is_dir() else []
            names = ", ".join(found) or "none"
            raise FileNotFoundError(f"There is no note named {name!r}. Existing notes: {names}.")
        return path.read_text(encoding="utf-8")

    return read_note
