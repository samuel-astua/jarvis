"""Tools that the agent can run.

The real tools come from the tool gateway; see gateway.py. Functions can be tools too, which is
useful in tests.
"""

import inspect
import math
import threading
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Annotated, Any, Protocol, get_args, get_origin, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, create_model
from pydantic.json_schema import GenerateJsonSchema

from jarvis_harness.messages import Message, Record, ToolCall, ToolKind, ToolMessage

DEFAULT_TIMEOUT_SECONDS = 30.0


class RequestId(str):
    """The unique ID of a tool call.

    A tool that takes an argument of this type receives the ID. The model does not see it. The ID
    stays the same when a call is repeated after a crash, so a tool can recognize work it already
    did.
    """

    __slots__ = ()


class ToolError(Exception):
    """A call did not work. The model reads the message."""


class ToolsUnavailableError(Exception):
    """No tool can be used right now."""


class ApprovalNeeded(Record):
    """A call waits until the owner answers. `approval` is the ID to answer it with."""

    tool_call_id: str
    approval: str


@dataclass
class ToolRequest:
    """What a tool knows about the call it works on.

    `id` stays the same when a call is repeated after a crash. When `cancelled` is set, nobody waits
    for the result anymore, so the tool must not start anything new. `messages` is the whole chat.

    A function can have an argument of this type. The model does not see it.
    """

    id: str
    chat_id: str = ""
    needs_approval: Callable[[str], None] = lambda _: None
    cancelled: threading.Event = field(default_factory=threading.Event)
    messages: Sequence[Message] = ()


class Tool(Protocol):
    """Something the model can ask for."""

    @property
    def name(self) -> str: ...

    @property
    def timeout_seconds(self) -> float | None:
        """Without a value, the time limit of the agent applies."""
        ...

    @property
    def safe_to_repeat(self) -> bool:
        """Whether a call that was running during a crash can run again without asking."""
        ...

    @property
    def kind(self) -> ToolKind: ...

    def describe(self) -> dict[str, JsonValue]:
        """Return what the model is told about this tool."""
        ...

    def run(self, call: ToolCall, request: ToolRequest) -> str: ...

    def withdraw(self, request: ToolRequest) -> None:
        """Give up a call that waits for approval."""
        ...


class ToolSource(Protocol):
    """A place with tools that can change at any time, such as the tool gateway."""

    def tools(self) -> Sequence[Tool]:
        """Return the tools of this moment, or raise ToolsUnavailableError."""
        ...


class Owner(Protocol):
    """Asks the owner about a call, without stopping the other calls."""

    def ask(self, approval: str) -> None:
        """Show the question."""
        ...

    def check(self) -> None:
        """Pass on the answer if there is one. Called several times a second."""
        ...

    def stop(self) -> None:
        """The question is over, maybe because it was answered somewhere else."""
        ...


@dataclass(frozen=True)
class FunctionTool:
    """A tool made from a function with `tool`.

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
    request_argument: str | None = None
    kind: ToolKind = "outside"

    def __post_init__(self) -> None:
        if self.timeout_seconds is not None:
            _check_timeout(self.timeout_seconds)

    def describe(self) -> dict[str, JsonValue]:
        """Return what the model is told about this tool."""
        schema = self.arguments.model_json_schema(schema_generator=_SchemaWithoutTitles)
        schema.pop("title", None)
        return {"name": self.name, "description": self.description, "parameters": schema}

    def run(self, call: ToolCall, request: ToolRequest) -> str:
        """Check the arguments of a call and run the function."""
        try:
            checked = self.arguments.model_validate(call.parse_arguments())
        except ValidationError as error:
            raise ToolError(self._explain(error)) from error
        except ValueError as error:
            raise ToolError(f"Invalid arguments for {self.name}: {error}") from error
        values = {name: getattr(checked, name) for name in type(checked).model_fields}
        if self.request_id_argument:
            values[self.request_id_argument] = RequestId(request.id)
        if self.request_argument:
            values[self.request_argument] = request
        return self.function(**values)

    def withdraw(self, request: ToolRequest) -> None:
        pass  # A function never waits for approval.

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
    kind: ToolKind = "outside",
) -> FunctionTool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float | None = None,
    safe_to_repeat: bool = False,
    kind: ToolKind = "outside",
) -> Callable[[Callable[..., str]], FunctionTool]: ...


def tool(
    function: Callable[..., str] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float | None = None,
    safe_to_repeat: bool = False,
    kind: ToolKind = "outside",
) -> FunctionTool | Callable[[Callable[..., str]], FunctionTool]:
    """Turn a function into a tool. Use it as `@tool` or `@tool(timeout_seconds=5)`.

    The name, the docstring and the types of the function become what the model sees.
    `Annotated[str, "..."]` describes an argument.
    """

    def make(function: Callable[..., str]) -> FunctionTool:
        tool_name = name or function.__name__
        text = description or inspect.getdoc(function)
        if not text:
            raise TypeError(f"The tool {tool_name} needs a docstring, so that the model knows it.")
        arguments, hidden = _arguments_model(tool_name, function)
        return FunctionTool(
            tool_name,
            text,
            arguments,
            function,
            timeout_seconds,
            safe_to_repeat,
            hidden.get(RequestId),
            hidden.get(ToolRequest),
            kind,
        )

    return make if function is None else make(function)


def _arguments_model(
    tool_name: str, function: Callable[..., str]
) -> tuple[type[BaseModel], dict[type, str]]:
    """Return the arguments the model sends, and the names of the ones that it does not see."""
    hints = get_type_hints(function, include_extras=True)
    fields: dict[str, Any] = {}
    hidden: dict[type, str] = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            raise TypeError(f"The tool {tool_name} has an argument that cannot be named: {name}.")
        if name not in hints:
            raise TypeError(f"The argument {name} of the tool {tool_name} needs a type.")
        hint = hints[name]
        if hint is RequestId or hint is ToolRequest:
            hidden[hint] = name
            continue
        texts = [extra for extra in get_args(hint)[1:] if isinstance(extra, str)]
        if get_origin(hint) is Annotated and texts:
            hint = Annotated[hint, Field(description=" ".join(texts))]
        required = parameter.default is parameter.empty
        fields[name] = (hint, ... if required else parameter.default)
    config = ConfigDict(extra="forbid", protected_namespaces=())
    return create_model(tool_name, __config__=config, **fields), hidden


def _check_timeout(seconds: float) -> None:
    if not 0 < seconds <= threading.TIMEOUT_MAX:
        raise ValueError("A tool time limit must be more than 0 seconds.")


CHECK_SECONDS = 0.1


class Toolbox:
    """The tools available to an agent."""

    def __init__(
        self,
        tools: Sequence[Tool] | ToolSource = (),
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        owner: Owner | None = None,
        own: Sequence[Tool] = (),
    ) -> None:
        """`own` tools belong to the agent itself. They are always there."""
        _check_timeout(timeout_seconds)
        self._own = {tool.name: tool for tool in own}
        self._timeout_seconds = timeout_seconds
        self._owner = owner
        self._source = None if isinstance(tools, Sequence) else tools
        self._tools: dict[str, Tool] = dict(self._own)
        if isinstance(tools, Sequence):
            self._tools = {tool.name: tool for tool in (*tools, *own)}
            if len(self._tools) != len(tools) + len(own):
                raise ValueError("Two tools have the same name.")

    @property
    def tools(self) -> tuple[Tool, ...]:
        return tuple(self._tools.values())

    def refresh(self) -> None:
        """Get the tools of this moment. If that fails, only our own ones are left until then."""
        if self._source:
            self._tools = dict(self._own)
            self._tools = {tool.name: tool for tool in self._source.tools()} | self._own

    def run(
        self,
        calls: Sequence[ToolCall],
        request_id: Callable[[ToolCall], str],
        chat_id: str = "",
        messages: Sequence[Message] = (),
    ) -> Generator[ToolMessage | ApprovalNeeded]:
        """Run the calls at the same time and return each result as soon as it is ready.

        Every call gets a result: a failure or a timeout becomes an error the model can read. A call
        that needs approval says so first, and then has no time limit here.
        Python cannot stop a thread, so a tool that timed out may still finish later. Its result is
        then ignored. The threads are daemons, so a stuck tool does not keep the program open.
        """
        news: Queue[ToolMessage | ApprovalNeeded] = Queue()
        started = time.monotonic()
        waiting = {call.id: call for call in calls}
        deadlines = {call.id: started + self._timeout(call) for call in calls}
        approvals: dict[str, str] = {}  # The owner is asked about the first one.
        asked: str | None = None
        requests: dict[str, ToolRequest] = {}

        def start(call: ToolCall) -> None:
            def needs_approval(approval: str) -> None:
                news.put(ApprovalNeeded(tool_call_id=call.id, approval=approval))

            request = ToolRequest(request_id(call), chat_id, needs_approval, messages=messages)
            requests[call.id] = request
            threading.Thread(
                target=lambda: news.put(self._result(call, request)), daemon=True
            ).start()

        try:
            for call in calls:
                start(call)
            while waiting:
                limit = min(deadlines.values(), default=math.inf) - time.monotonic()
                if approvals:
                    limit = min(limit, CHECK_SECONDS)
                try:
                    item = news.get(timeout=max(0, limit) if limit < math.inf else None)
                except Empty:
                    item = None
                if isinstance(item, ApprovalNeeded):
                    if item.tool_call_id in waiting:
                        del deadlines[item.tool_call_id]
                        approvals[item.tool_call_id] = item.approval
                        yield item
                elif item and waiting.pop(item.tool_call_id, None):
                    deadlines.pop(item.tool_call_id, None)
                    approvals.pop(item.tool_call_id, None)
                    if self._owner and asked == item.tool_call_id:
                        asked = None
                        self._owner.stop()
                    yield item
                for id_ in [id_ for id_, end in deadlines.items() if time.monotonic() >= end]:
                    call = waiting.pop(id_)
                    del deadlines[id_]
                    requests[id_].cancelled.set()
                    yield _error(
                        call,
                        f"Timed out: {call.name} gave no result within {self._timeout(call):g} "
                        "seconds. It may still finish in the background.",
                        tool.kind if (tool := self._tools.get(call.name)) else "none",
                    )
                if self._owner and approvals:
                    if asked is None:
                        asked = next(iter(approvals))
                        self._owner.ask(approvals[asked])
                    self._owner.check()
        finally:
            for id_ in waiting:
                if id_ in requests:
                    requests[id_].cancelled.set()
            if self._owner and asked:
                self._owner.stop()

    def withdraw(self, call: ToolCall, request_id: str) -> None:
        """Give up a call that waits for approval. It must not run later."""
        if tool := self._tools.get(call.name):
            tool.withdraw(ToolRequest(request_id))

    def is_safe_to_repeat(self, call: ToolCall) -> bool:
        tool = self._tools.get(call.name)
        return tool is None or tool.safe_to_repeat  # An unknown tool never runs.

    def _timeout(self, call: ToolCall) -> float:
        tool = self._tools.get(call.name)
        return (
            self._timeout_seconds if tool is None else tool.timeout_seconds or self._timeout_seconds
        )

    def _result(self, call: ToolCall, request: ToolRequest) -> ToolMessage:
        tool = self._tools.get(call.name)
        if tool is None:
            names = ", ".join(self._tools) or "none"
            text = f"There is no tool named {call.name!r}. Available tools: {names}."
            return _error(call, text, "none")
        try:
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=tool.run(call, request),
                kind=tool.kind,
            )
        except ToolError as error:
            return _error(call, str(error), tool.kind)
        except Exception as error:
            return _error(call, f"{type(error).__name__}: {error}", tool.kind)


def _error(call: ToolCall, text: str, kind: ToolKind) -> ToolMessage:
    return ToolMessage(tool_call_id=call.id, name=call.name, content=text, is_error=True, kind=kind)
