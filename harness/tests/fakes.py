"""Stand-ins for the model and the log, so that tests need no GPU and no files."""

from collections.abc import Sequence

from jarvis_harness.events import Event
from jarvis_harness.messages import AssistantMessage, Message, ToolCall, Usage
from jarvis_harness.model import ModelInfo, ModelResponse
from jarvis_harness.tools import Tool


class FakeModel:
    """Gives prepared replies in order and remembers what it was sent."""

    def __init__(self, *replies: ModelResponse | BaseException) -> None:
        self.info = ModelInfo(name="fake", base_url="http://fake")
        self.requests: list[tuple[Message, ...]] = []
        self._replies = list(replies)

    def complete(self, messages: Sequence[Message], tools: Sequence[Tool]) -> ModelResponse:
        self.requests.append(tuple(messages))
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class MemoryLog:
    """Keeps events in a list."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def write(self, event: Event) -> None:
        self.events.append(event)


def answer(text: str, finish_reason: str = "stop") -> ModelResponse:
    return ModelResponse(
        message=AssistantMessage(content=text),
        finish_reason=finish_reason,
        usage=Usage(input_tokens=10, output_tokens=5),
    )


def ask_tools(*calls: ToolCall) -> ModelResponse:
    return ModelResponse(
        message=AssistantMessage(reasoning="I need a tool.", tool_calls=calls),
        finish_reason="tool_calls",
        usage=Usage(input_tokens=10, output_tokens=5),
    )


def call(name: str, arguments: str = "{}", id_: str = "a") -> ToolCall:
    return ToolCall(id=id_, name=name, arguments=arguments)
