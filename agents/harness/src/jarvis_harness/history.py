"""Rebuilds a chat from its events.

A live run and a rebuilt one use the same code: both change only by applying events. This is why a
run can continue after a crash as if nothing had happened.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID, uuid5

from pydantic import JsonValue

from jarvis_harness.context import Context, Reduction
from jarvis_harness.events import READABLE_VERSIONS, Event, EventType, StoreError
from jarvis_harness.messages import Record, ToolCall, ToolMessage, Usage, UserMessage
from jarvis_harness.model import ModelResponse

CANCELLED = "Cancelled by the user. The tool may have run."


@dataclass
class RunState:
    """The progress of a run that has not finished."""

    run_id: str
    first_message: int
    last_time: datetime
    seq: int = 0
    model_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    seconds: float = 0
    finish_reason: str = ""
    reply_tokens: int = 0
    reply_limit: int = 0
    request_size: int = 0
    tools: JsonValue = None
    tools_size: int = 0
    summarized: int = 0
    dropped: bool = False
    started_calls: set[str] = field(default_factory=set[str])
    waiting_for_owner: set[str] = field(default_factory=set[str])
    tools_problem: str = ""
    results: dict[str, ToolMessage] = field(default_factory=dict[str, ToolMessage])


class History:
    """A chat and, if there is one, its unfinished run."""

    def __init__(self, context: Context) -> None:
        self.context = context
        self.run: RunState | None = None

    @property
    def waiting_calls(self) -> tuple[ToolCall, ...]:
        """The tool calls of the last reply that have no result yet."""
        results = self.run.results if self.run else {}
        return tuple(call for call in self.context.open_calls if call.id not in results)

    @property
    def interrupted_calls(self) -> tuple[ToolCall, ...]:
        """The waiting calls that had started, so nobody knows whether they did their work."""
        started = self.run.started_calls if self.run else set[str]()
        return tuple(call for call in self.waiting_calls if call.id in started)

    def request_id(self, call: ToolCall) -> str:
        """Return an ID that no other call has, and that stays the same after a crash.

        The ID that the model gives is only unique within one reply.
        """
        if self.run is None:
            raise RuntimeError("Only a call of an unfinished run has a request ID.")
        return str(uuid5(UUID(self.run.run_id), f"{self.run.model_calls}/{call.id}"))

    def apply(self, event: Event) -> None:
        if event.type is EventType.RUN_STARTED:
            if self.run:
                raise StoreError(
                    f"The chat {self.context.id} has an unfinished run. Resume it first."
                )
            self.run = RunState(event.run_id, len(self.context.messages), event.time)
            self.context.add(UserMessage(content=str(event.data["input"])))
        run = self.run
        if run is None or run.run_id != event.run_id or event.seq != run.seq + 1:
            raise StoreError(f"The events of chat {self.context.id} are not in order.")
        run.seq = event.seq
        # The time when the program was not running or waited for the owner does not count.
        if event.type is not EventType.RUN_RESUMED and not run.waiting_for_owner:
            run.seconds += max(0, (event.time - run.last_time).total_seconds())
        run.last_time = event.time

        match event.type:
            case EventType.RUN_STARTED | EventType.RUN_RESUMED:
                run.waiting_for_owner = set()  # The tools ask again if they still need it.
                run.tools = None
                self.context.meter.use_model(_model_name(event))
            case EventType.CONTEXT_REDUCED:
                reduction = Reduction.model_validate(event.data)
                run.usage += reduction.usage
                if summary := reduction.summary:
                    if not self.context.summary_at(summary.first):
                        run.summarized += summary.last - summary.first + 1
                    run.dropped |= summary.is_empty
                self.context.reduce(reduction)
            case EventType.MODEL_REQUESTED:
                run.model_calls += 1
                run.request_size = _number(event, "size")
                run.tools_size = _number(event, "tools_size")
                run.reply_limit = _number(event, "max_tokens")
                run.tools = event.data.get("tools", run.tools)
                run.tools_problem = str(event.data.get("tools_problem", ""))
            case EventType.MODEL_RESPONDED:
                response = ModelResponse.model_validate(event.data)
                run.usage += response.usage
                run.finish_reason = response.finish_reason
                run.reply_tokens = response.usage.output_tokens
                self.context.meter.learn(
                    run.request_size, run.tools_size, response.usage.input_tokens
                )
                run.started_calls, run.results = set(), {}
                self.context.add(response.message)
            case EventType.TOOL_STARTED:
                run.started_calls.add(str(event.data["id"]))
            case EventType.APPROVAL_NEEDED:
                run.waiting_for_owner.add(str(event.data["tool_call_id"]))
            case EventType.TOOL_FINISHED:
                result = ToolMessage.model_validate(event.data)
                run.waiting_for_owner.discard(result.tool_call_id)
                run.results[result.tool_call_id] = result
                if not self.waiting_calls:
                    self._add_results(run)
            case EventType.RUN_FINISHED:
                self._add_results(run)
                self.run = None
            case _:
                pass

    def _add_results(self, run: RunState) -> None:
        """Add the results in the order of the calls. Every call needs one to keep a valid chat."""
        for call in self.context.open_calls:
            self.context.add(
                run.results.get(call.id)
                or ToolMessage(
                    tool_call_id=call.id, name=call.name, content=CANCELLED, is_error=True
                )
            )


def _number(event: Event, name: str) -> int:
    value = event.data.get(name)
    return value if isinstance(value, int) else 0  # Older versions did not save it.


def _model_name(event: Event) -> str:
    model = event.data.get("model")
    return str(model.get("name")) if isinstance(model, dict) else ""


def restore(events: Sequence[Event]) -> History:
    """Rebuild a chat from all of its events."""
    first = events[0]
    _check_version(events)
    history = History(Context(str(first.data.get("system_prompt")), first.context_id))
    for event in events:
        history.apply(event)
    return history


class ChatSummary(Record):
    """One line in the list of chats."""

    id: str
    last_used: datetime
    first_input: str
    unfinished: bool


def _check_version(events: Sequence[Event]) -> None:
    if any(event.version not in READABLE_VERSIONS for event in events):
        raise StoreError(
            f"The chat {events[0].context_id} was saved by another version of the agent."
        )


def summarize(events: Sequence[Event]) -> ChatSummary:
    _check_version(events)
    return ChatSummary(
        id=events[0].context_id,
        last_used=events[-1].time,
        first_input=str(events[0].data.get("input", "")),
        unfinished=events[-1].type is not EventType.RUN_FINISHED,
    )
