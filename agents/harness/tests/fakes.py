"""A stand-in for the model, so that tests need no GPU."""

from collections.abc import Sequence

from jarvis_harness.messages import AssistantMessage, Message, ToolCall, Usage
from jarvis_harness.model import ModelInfo, ModelLimits, ModelResponse
from jarvis_harness.tools import Tool


class FakeModel:
    """Gives prepared replies in order and remembers what it was sent."""

    def __init__(self, *replies: ModelResponse | BaseException) -> None:
        self.info = ModelInfo(name="fake", base_url="http://fake")
        self.server_limits = ModelLimits(context_tokens=16_384)
        self.requests: list[tuple[Message, ...]] = []
        self.max_tokens: list[int] = []
        self.tools: list[tuple[str, ...]] = []  # Their names, for each request.
        self._replies = list(replies)

    def limits(self) -> ModelLimits:
        return self.server_limits

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        max_tokens: int,
        think: bool | None = None,
    ) -> ModelResponse:
        self.requests.append(tuple(messages))
        self.max_tokens.append(max_tokens)
        self.tools.append(tuple(tool.name for tool in tools))
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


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
