"""The agent: a loop that calls the model and runs tools until it has an answer."""

import signal
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from enum import StrEnum
from types import FrameType
from typing import Protocol
from uuid import uuid7

from pydantic import Field, JsonValue

from jarvis_harness.compaction import DEFAULT_SHARES, Budget, Compactor, Shares
from jarvis_harness.context import Context, Reduction, Summary
from jarvis_harness.events import EVENT_VERSION, Event, EventStore, EventType, StoreError
from jarvis_harness.history import History, RunState, restore
from jarvis_harness.memory import MEMORY_SEARCH, MORE, Recalled
from jarvis_harness.messages import (
    Message,
    Record,
    SystemMessage,
    ToolCall,
    ToolMessage,
    Usage,
)
from jarvis_harness.model import Model, ModelError, ModelLimits, request_size
from jarvis_harness.tools import (
    DEFAULT_TIMEOUT_SECONDS,
    Owner,
    Tool,
    Toolbox,
    ToolSource,
    ToolsUnavailableError,
)


class StopReason(StrEnum):
    ANSWERED = "answered"
    CUT_OFF = "cut_off"
    CANCELLED = "cancelled"
    TIME_LIMIT = "time_limit"
    TOKEN_LIMIT = "token_limit"  # noqa: S105
    MODEL_FAILED = "model_failed"
    TOO_LONG = "too_long"


class RunLimits(Record):
    """Optional limits for a whole run. Without them, a run continues until it has an answer.

    They are checked after each round of tools, so a run can go a little over. Tokens count
    everything sent to and received from the model.
    """

    seconds: float | None = Field(default=None, gt=0)
    tokens: int | None = Field(default=None, gt=0)


NO_LIMITS = RunLimits()


class AgentResponse(Record):
    """The result of one run, with every message it added to the context.

    `notice` tells the user why an answer is incomplete, that the tools did not work or that older
    messages were summarized.
    """

    run_id: str
    text: str
    stop_reason: StopReason
    notice: str = ""
    messages: tuple[Message, ...]
    model_calls: int
    usage: Usage

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(
            call
            for message in self.messages
            if message.role == "assistant"
            for call in message.tool_calls
        )


class ContextUse(Record):
    """How full the context of the model is. The number of tokens is an estimate."""

    model: str
    context_tokens: int
    most_tokens: int
    used_tokens: int
    messages: int
    summaries: int


class AfterCrash(StrEnum):
    """What to do with a tool that was running when the program stopped."""

    RUN_AGAIN = "run_again"
    SKIP = "skip"


class UnknownOutcomeError(Exception):
    """A tool that is not safe to repeat was running when the program stopped."""

    def __init__(self, call: ToolCall, request_id: str) -> None:
        super().__init__(
            f"The program stopped while {call.name}({call.arguments}) was running, "
            f"with request ID {request_id}. "
            "It may have done its work, and it is not marked as safe to repeat."
        )
        self.call = call
        self.request_id = request_id


def _refuse_to_guess(call: ToolCall, request_id: str) -> AfterCrash:
    raise UnknownOutcomeError(call, request_id)


class Recall(Protocol):
    """Anything that knows the user from other chats, such as a MemoryBook."""

    def recall(self, query: str, most_bytes: int) -> Recalled: ...


class Agent:
    """Answers requests with a model and a set of tools.

    The agent keeps no history. Pass the same context again to continue a conversation.
    """

    def __init__(
        self,
        model: Model,
        store: EventStore,
        *,
        system_prompt: str,
        tools: Sequence[Tool] | ToolSource = (),
        tool_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        limits: RunLimits = NO_LIMITS,
        owner: Owner | None = None,
        shares: Shares = DEFAULT_SHARES,
        memory: Recall | None = None,
        memory_tools: Sequence[Tool] = (),
    ) -> None:
        """`memory_tools` are part of the agent, and are there even if no other tool is."""
        if any(tool.kind != "memory" for tool in memory_tools):
            raise ValueError("Only a tool of the memory can skip the tool gateway.")
        self._model = model
        self._store = store
        self._system_prompt = system_prompt
        self._toolbox = Toolbox(tools, tool_timeout_seconds, owner, memory_tools)
        self._limits = limits
        self._shares = shares
        self._memory = memory

    def new_context(self) -> Context:
        return Context(self._system_prompt)

    def run(self, text: str, context: Context | None = None) -> AgentResponse:
        """Work on a request until the model answers or a limit is reached.

        Ctrl-C stops the run cleanly.
        """
        context = context or self.new_context()
        with self._store.lock(context.id):
            return self._start(History(context)).start(text)

    def load(self, context_id: str) -> Context:
        """Rebuild a saved chat, to continue it with `run`. Its last run must be finished."""
        history = restore(self._store.read(context_id))
        if history.run:
            raise StoreError(f"The chat {context_id} has an unfinished run. Resume it first.")
        return history.context

    def resume(
        self,
        context_id: str,
        after_crash: Callable[[ToolCall, str], AfterCrash] = _refuse_to_guess,
    ) -> AgentResponse | None:
        """Finish the run of a chat that was stopped, for example by a crash.

        Finished tools never run again. A tool that was running when the program stopped runs again
        if it is safe to repeat. If not, `after_crash` decides from the call and its request ID; by
        default it raises UnknownOutcomeError and changes nothing. Returns None if there is nothing
        to finish. Raises ToolsUnavailableError if a call must continue but no tools can be used.
        """
        with self._store.lock(context_id):
            history = restore(self._store.read(context_id))
            if not history.run:
                return None
            if history.waiting_calls:
                self._toolbox.refresh()
            skipped = [
                call
                for call in history.interrupted_calls
                if not self._toolbox.is_safe_to_repeat(call)
                and after_crash(call, history.request_id(call)) is AfterCrash.SKIP
            ]
            return self._start(history).resume(skipped)

    def context_use(self, context: Context) -> ContextUse:
        """Tell how full the context is. Raises ModelError if the server does not answer."""
        budget = Budget(self._model.limits(), self._shares)
        with suppress(ToolsUnavailableError):
            self._toolbox.refresh()
        size = request_size(context.sent, self._toolbox.tools)
        context.meter.use_model(self._model.info.name)
        summarized = [s for s in context.summaries if not s.is_empty]
        return ContextUse(
            model=self._model.info.name,
            context_tokens=budget.context,
            most_tokens=budget.most,
            used_tokens=context.meter.tokens(size),
            messages=sum(not context.summary_at(i) for i in range(1, len(context.messages))),
            summaries=len(summarized),
        )

    def _start(self, history: History) -> _Run:
        return _Run(
            self._model,
            self._toolbox,
            self._store,
            self._limits,
            self._shares,
            self._memory,
            history,
        )


class _Run:
    """Works on a single run. All of its state is in the history, which changes only by events."""

    def __init__(
        self,
        model: Model,
        toolbox: Toolbox,
        store: EventStore,
        limits: RunLimits,
        shares: Shares,
        memory: Recall | None,
        history: History,
    ) -> None:
        self._model = model
        self._toolbox = toolbox
        self._store = store
        self._limits = limits
        self._shares = shares
        self._memory = memory
        self._recalled: Recalled | None = None
        self._model_limits: ModelLimits | None = None
        self._history = history
        self._context = history.context
        self._id = history.run.run_id if history.run else str(uuid7())

    @property
    def _state(self) -> RunState:
        if self._history.run is None:
            raise RuntimeError("The run has not started or has already finished.")
        return self._history.run

    def start(self, text: str) -> AgentResponse:
        data = {"input": text, "system_prompt": self._context.system_prompt, **self._settings()}
        return self._work([(EventType.RUN_STARTED, data)])

    def resume(self, skipped: Sequence[ToolCall]) -> AgentResponse:
        opening = [(EventType.RUN_RESUMED, self._settings())]
        for call in skipped:
            result = ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content="Unknown outcome: the program stopped while this tool was running. "
                "It may have done its work. It was not run again.",
                is_error=True,
            )
            opening.append((EventType.TOOL_FINISHED, result.model_dump(mode="json")))
        return self._work(opening)

    def _work(self, opening: Sequence[tuple[EventType, dict[str, JsonValue]]]) -> AgentResponse:
        """Record the opening events, then continue until the run is finished."""
        try:
            for type_, data in opening:
                self._record(type_, data)
            while True:
                if calls := self._history.waiting_calls:
                    self._run_tools(calls)
                last = self._context.messages[-1]
                if last.role == "assistant":
                    if self._state.finish_reason == "length":
                        return self._finish(
                            last.content, StopReason.CUT_OFF, self._cut_off_notice()
                        )
                    notice = self._state.tools_problem
                    if not last.content.strip():
                        notice = f"{notice} The model gave an empty answer. Ask again.".strip()
                    return self._finish(last.content, StopReason.ANSWERED, notice)
                if limit := self._reached_limit():
                    reason, text = limit
                    return self._finish(text, reason)
                try:
                    if not self._call_model():
                        return self._refuse()
                except ModelError as error:
                    self._record(EventType.MODEL_FAILED, {"error": str(error)})
                    return self._finish(str(error), StopReason.MODEL_FAILED)
        except KeyboardInterrupt:
            self._withdraw()
            return self._finish("", StopReason.CANCELLED)

    def _call_model(self) -> bool:
        """Get the next reply. Return False if the context is too long, even after making space."""
        problem = ""
        try:
            self._toolbox.refresh()
        except ToolsUnavailableError as error:
            problem = f"No tools can be used right now. {error}"
        limits = self._model_limits = self._model_limits or self._model.limits()
        budget = Budget(limits, self._shares)
        memories = self._recalled = self._recalled or self._recall(budget)
        # A search is only useful if something was left out.
        tools = [t for t in self._toolbox.tools if not _is_search(t) or memories.has_more]
        if not self._make_space(limits, budget, tools):
            return False

        messages = self._context.sent
        if problem:
            names = ", ".join(tool.name for tool in tools)
            others = f" Only {names} can still be used." if names else ""
            messages = _with_instructions(
                messages,
                f"{problem}{others} If the request needs another tool, tell the user this.",
            )
        # The messages are not saved again: they follow from the events before this one.
        size, tools_size = request_size(messages, tools), request_size((), tools)
        data: dict[str, JsonValue] = {
            "messages": len(messages),
            "size": size,
            "tools_size": tools_size,
            "context_tokens": budget.context,
            "max_tokens": budget.reply,
        }
        described: JsonValue = [tool.describe() for tool in tools]
        if described != self._state.tools:
            data["tools"] = described
        if problem:
            data["tools_problem"] = problem
        if memories.ids:
            # Only the numbers: a memory that the user deletes must not stay in the events.
            data["memories"] = list(memories.ids)
        self._record(EventType.MODEL_REQUESTED, data)
        response = self._model.complete(messages, tools, max_tokens=budget.reply)
        if self._context.meter.lost_tokens(size, tools_size, response.usage.input_tokens):
            raise ModelError(
                "The model server left out a part of the chat, so its answer cannot be trusted. "
                "Set a smaller size with --context, or start a new chat."
            )
        self._record(EventType.MODEL_RESPONDED, response.model_dump(mode="json"))
        return True

    def _recall(self, budget: Budget) -> Recalled:
        """Find what is known about the user, once for each run."""
        request = self._state.first_message
        recalled = Recalled()
        if self._memory:
            said = [m.content for m in self._context.messages[: request + 1] if m.role == "user"]
            query = "\n".join(said[-2:])  # "And there?" only makes sense with the one before.
            recalled = self._memory.recall(query, self._context.meter.bytes(budget.memories))
        text = recalled.text
        if recalled.has_more and any(_is_search(t) for t in self._toolbox.tools):
            text = f"{text}\n{MORE}" if text else MORE
        self._context.set_memories(request, text)
        return recalled

    def _make_space(self, limits: ModelLimits, budget: Budget, tools: Sequence[Tool]) -> bool:
        """Make the context smaller if it is nearly full. Return whether it fits."""
        compactor = Compactor(
            self._model, limits, budget, self._context, tools, self._state.first_message
        )
        if compactor.is_needed:
            while not compactor.is_enough and (step := compactor.next_step()):
                self._record(EventType.CONTEXT_REDUCED, step.model_dump(mode="json"))
        return compactor.fits

    def _refuse(self) -> AgentResponse:
        """End a run that cannot fit, and drop its messages so that the chat still works."""
        last = len(self._context.messages) - 1
        dropped = Reduction(summary=Summary(first=self._state.first_message, last=last))
        self._record(EventType.CONTEXT_REDUCED, dropped.model_dump(mode="json"))
        name = self._model.info.name
        return self._finish(
            f"This is too long for {name}, even without the older messages. "
            "Send a shorter text or use a model with a larger context.",
            StopReason.TOO_LONG,
        )

    def _run_tools(self, calls: Sequence[ToolCall]) -> None:
        """Run the calls at the same time. Each start is saved first, and each result at once."""
        for call in calls:
            request_id = self._history.request_id(call)
            self._record(
                EventType.TOOL_STARTED, call.model_dump(mode="json") | {"request_id": request_id}
            )
        results = self._toolbox.run(
            calls, self._history.request_id, self._context.id, self._context.messages
        )
        with closing(results) as news:
            for item in news:
                type_ = (
                    EventType.TOOL_FINISHED
                    if isinstance(item, ToolMessage)
                    else EventType.APPROVAL_NEEDED
                )
                self._record(type_, item.model_dump(mode="json"))

    def _withdraw(self) -> None:
        """Take back the calls that wait for the owner, so that they cannot be approved later."""
        with suppress(KeyboardInterrupt):
            for call in self._history.waiting_calls:
                if call.id in self._state.waiting_for_owner:
                    self._toolbox.withdraw(call, self._history.request_id(call))

    def _reached_limit(self) -> tuple[StopReason, str] | None:
        """Check the limits, except before the first model call."""
        state, seconds, tokens = self._state, self._limits.seconds, self._limits.tokens
        if not state.model_calls:
            return None
        if seconds is not None and state.seconds >= seconds:
            return StopReason.TIME_LIMIT, f"I stopped: this run reached its limit of {seconds:g} s."
        used = state.usage.input_tokens + state.usage.output_tokens
        if tokens is not None and used >= tokens:
            return StopReason.TOKEN_LIMIT, (
                f"I stopped: this run used {used} tokens and its limit is {tokens}."
            )
        return None

    def _cut_off_notice(self) -> str:
        """Models report the same reason for both limits, so the token count tells them apart."""
        limit = self._state.reply_limit
        if limit and self._state.reply_tokens >= limit:
            return (
                f"The answer was cut off because the model reached its limit of {limit:,} tokens "
                "for one reply, which includes its reasoning."
            )
        return "The answer was cut off, probably because the chat no longer fits in the model."

    def _finish(self, text: str, reason: StopReason, notice: str = "") -> AgentResponse:
        state = self._state
        if reason is not StopReason.TOO_LONG:
            recalled = self._recalled.notice if self._recalled else ""
            notice = " ".join(part for part in (notice, _space_notice(state), recalled) if part)
        data: dict[str, JsonValue] = {
            "text": text,
            "stop_reason": reason.value,
            "notice": notice,
            "model_calls": state.model_calls,
            "usage": state.usage.model_dump(mode="json"),
        }
        with suppress(KeyboardInterrupt):  # Too late to cancel: the run is over.
            self._record(EventType.RUN_FINISHED, data)
        return AgentResponse(
            run_id=self._id,
            text=text,
            stop_reason=reason,
            notice=notice,
            messages=self._context.messages[state.first_message :],
            model_calls=state.model_calls,
            usage=state.usage,
        )

    def _settings(self) -> dict[str, JsonValue]:
        return {
            "model": self._model.info.model_dump(mode="json"),
            "limits": self._limits.model_dump(mode="json"),
        }

    def _record(self, type_: EventType, data: dict[str, JsonValue]) -> None:
        """Save an event, then apply it. Nothing changes without being saved first.

        Ctrl-C has to wait until both are done. Otherwise the saved chat could be ahead of this one.
        """
        event = Event(
            version=EVENT_VERSION,
            time=datetime.now(UTC),
            context_id=self._context.id,
            run_id=self._id,
            seq=self._history.run.seq + 1 if self._history.run else 1,
            type=type_,
            data=data,
        )
        with _ctrl_c_waits():
            self._store.write(event)
            self._history.apply(event)


def _is_search(tool: Tool) -> bool:
    return tool.kind == "memory" and tool.name == MEMORY_SEARCH


def _space_notice(state: RunState) -> str:
    parts: list[str] = []
    if state.summarized:
        parts.append(f"I summarized {state.summarized} older messages to make space.")
    if state.dropped:
        parts.append("The oldest part of this chat no longer fits. Consider a new chat.")
    return " ".join(parts)


def _with_instructions(messages: Sequence[Message], text: str) -> tuple[Message, ...]:
    """Add to the instructions for one model call. The saved chat does not change."""
    first, *others = messages
    return (SystemMessage(content=f"{first.content}\n\n{text}"), *others)


@contextmanager
def _ctrl_c_waits() -> Generator[None]:
    """Hold back Ctrl-C until the end of the block."""
    if threading.current_thread() is not threading.main_thread():
        yield  # Only the main thread receives Ctrl-C.
        return
    pressed = False

    def remember(_signal: int, _frame: FrameType | None) -> None:
        nonlocal pressed
        pressed = True

    previous = signal.signal(signal.SIGINT, remember)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if pressed:
        signal.raise_signal(signal.SIGINT)
