"""The agent: a loop that calls the model and runs tools until it has an answer."""

import time
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid7

from pydantic import Field, JsonValue

from jarvis_harness.context import Context
from jarvis_harness.events import Event, EventLog, EventType
from jarvis_harness.messages import Message, Record, ToolCall, ToolMessage, Usage, UserMessage
from jarvis_harness.model import Model, ModelError, ModelResponse
from jarvis_harness.tools import DEFAULT_TIMEOUT_SECONDS, Tool, Toolbox


class StopReason(StrEnum):
    ANSWERED = "answered"
    CUT_OFF = "cut_off"
    CANCELLED = "cancelled"
    TIME_LIMIT = "time_limit"
    TOKEN_LIMIT = "token_limit"  # noqa: S105
    MODEL_FAILED = "model_failed"


class RunLimits(Record):
    """Optional limits for a whole run. Without them, a run continues until it has an answer.

    They are checked after each round of tools, so a run can go a little over. Tokens count
    everything sent to and received from the model.
    """

    seconds: float | None = Field(default=None, gt=0)
    tokens: int | None = Field(default=None, gt=0)


NO_LIMITS = RunLimits()


class AgentResponse(Record):
    """The result of one run, with every message it added to the context."""

    run_id: str
    text: str
    stop_reason: StopReason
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


class Agent:
    """Answers requests with a model and a set of tools.

    The agent keeps no history. Pass the same context again to continue a conversation.
    """

    def __init__(
        self,
        model: Model,
        log: EventLog,
        *,
        system_prompt: str,
        tools: Sequence[Tool] = (),
        tool_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        limits: RunLimits = NO_LIMITS,
    ) -> None:
        self._model = model
        self._log = log
        self._system_prompt = system_prompt
        self._toolbox = Toolbox(tools, tool_timeout_seconds)
        self._limits = limits

    def new_context(self) -> Context:
        return Context(self._system_prompt)

    def run(self, text: str, context: Context | None = None) -> AgentResponse:
        """Work on a request until the model answers or a limit is reached.

        Ctrl-C stops the run cleanly.
        """
        context = context or self.new_context()
        return _Run(self._model, self._toolbox, self._log, self._limits, context).execute(text)


class _Run:
    """The state of a single run."""

    def __init__(
        self, model: Model, toolbox: Toolbox, log: EventLog, limits: RunLimits, context: Context
    ) -> None:
        self._model = model
        self._toolbox = toolbox
        self._log = log
        self._limits = limits
        self._context = context
        self._started = time.monotonic()
        self._first_message = len(context.messages)
        self._id = str(uuid7())
        self._seq = 0
        self._model_calls = 0
        self._usage = Usage()

    def execute(self, text: str) -> AgentResponse:
        self._record(
            EventType.RUN_STARTED,
            {
                "input": text,
                "model": self._model.info.model_dump(mode="json"),
                "limits": self._limits.model_dump(mode="json"),
            },
        )
        self._context.add(UserMessage(content=text))
        try:
            while True:
                response = self._call_model()
                if not response.message.tool_calls:
                    cut_off = response.finish_reason == "length"
                    reason = StopReason.CUT_OFF if cut_off else StopReason.ANSWERED
                    return self._finish(response.message.content, reason)
                self._run_tools(response.message.tool_calls)
                if limit := self._reached_limit():
                    reason, text = limit
                    return self._finish(text, reason)
        except ModelError as error:
            self._record(EventType.MODEL_FAILED, {"error": str(error)})
            return self._finish(str(error), StopReason.MODEL_FAILED)
        except KeyboardInterrupt:
            self._close_open_calls()
            return self._finish("", StopReason.CANCELLED)

    def _call_model(self) -> ModelResponse:
        messages, tools = self._context.messages, self._toolbox.tools
        self._record(
            EventType.MODEL_REQUESTED,
            {
                "messages": [message.model_dump(mode="json") for message in messages],
                "tools": [tool.describe() for tool in tools],
            },
        )
        self._model_calls += 1
        response = self._model.complete(messages, tools)
        self._record(EventType.MODEL_RESPONDED, response.model_dump(mode="json"))
        self._usage += response.usage
        self._context.add(response.message)
        return response

    def _run_tools(self, calls: Sequence[ToolCall]) -> None:
        """Run the calls at the same time and add the results in the order of the calls."""
        for call in calls:
            self._record(EventType.TOOL_STARTED, call.model_dump(mode="json"))
        results: dict[str, ToolMessage] = {}
        for result in self._toolbox.run(calls):
            self._record(EventType.TOOL_FINISHED, result.model_dump(mode="json"))
            results[result.tool_call_id] = result
        for call in calls:
            self._context.add(results[call.id])

    def _reached_limit(self) -> tuple[StopReason, str] | None:
        seconds, tokens = self._limits.seconds, self._limits.tokens
        if seconds is not None and time.monotonic() - self._started >= seconds:
            return StopReason.TIME_LIMIT, f"I stopped: this run reached its limit of {seconds:g} s."
        used = self._usage.input_tokens + self._usage.output_tokens
        if tokens is not None and used >= tokens:
            return StopReason.TOKEN_LIMIT, (
                f"I stopped: this run used {used} tokens and its limit is {tokens}."
            )
        return None

    def _close_open_calls(self) -> None:
        """Give every open call a result, so that the context can still be used."""
        for call in self._context.open_calls:
            result = ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content="Cancelled by the user. The tool may have run.",
                is_error=True,
            )
            self._record(EventType.TOOL_CANCELLED, result.model_dump(mode="json"))
            self._context.add(result)

    def _finish(self, text: str, reason: StopReason) -> AgentResponse:
        response = AgentResponse(
            run_id=self._id,
            text=text,
            stop_reason=reason,
            messages=self._context.messages[self._first_message :],
            model_calls=self._model_calls,
            usage=self._usage,
        )
        # The messages are already in the earlier events.
        output = response.model_dump(mode="json", exclude={"run_id", "messages"})
        self._record(EventType.RUN_FINISHED, output)
        return response

    def _record(self, type_: EventType, data: dict[str, JsonValue]) -> None:
        self._seq += 1
        self._log.write(
            Event(
                time=datetime.now(UTC),
                context_id=self._context.id,
                run_id=self._id,
                seq=self._seq,
                type=type_,
                data=data,
            )
        )
