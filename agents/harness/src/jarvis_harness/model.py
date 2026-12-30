"""Connections to language models."""

from collections.abc import Sequence
from typing import Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from jarvis_harness.messages import AssistantMessage, Message, Record, ToolCall, ToolMessage, Usage
from jarvis_harness.tools import Tool


class ModelError(Exception):
    """The model could not be reached or gave an unusable reply."""


class ModelInfo(Record):
    """Describes a model: what it is called, where it runs and its limits."""

    name: str
    base_url: str
    max_output_tokens: int = Field(default=4096, gt=0)
    timeout_seconds: float = Field(default=300, gt=0)


class ModelResponse(Record):
    """One reply from the model."""

    message: AssistantMessage
    finish_reason: str
    usage: Usage = Usage()


class Model(Protocol):
    """Anything that can continue a conversation."""

    @property
    def info(self) -> ModelInfo: ...

    def complete(self, messages: Sequence[Message], tools: Sequence[Tool]) -> ModelResponse: ...


class ChatCompletionsModel:
    """A model behind an OpenAI-style API, such as Ollama."""

    def __init__(self, info: ModelInfo, transport: httpx.BaseTransport | None = None) -> None:
        self.info = info
        # trust_env=False keeps proxy settings from sending local traffic elsewhere.
        self._client = httpx.Client(
            base_url=info.base_url,
            timeout=info.timeout_seconds,
            transport=transport,
            trust_env=False,
        )

    def complete(self, messages: Sequence[Message], tools: Sequence[Tool]) -> ModelResponse:
        body: dict[str, object] = {
            "model": self.info.name,
            "messages": [_message_to_api(message) for message in messages],
            "max_tokens": self.info.max_output_tokens,
        }
        if tools:
            body["tools"] = [_tool_to_api(tool) for tool in tools]
        try:
            reply = self._client.post("chat/completions", json=body)
            reply.raise_for_status()
            return _response_from_api(_ApiReply.model_validate_json(reply.content))
        except httpx.HTTPStatusError as error:
            detail = error.response.text[:500]
            raise ModelError(
                f"The model server returned {error.response.status_code}: {detail}"
            ) from error
        except httpx.TimeoutException as error:
            raise ModelError("The model server took too long to answer.") from error
        except httpx.HTTPError as error:
            raise ModelError(
                f"Cannot reach the model server at {self._client.base_url}: {error}"
            ) from error
        except ValidationError as error:
            raise ModelError(f"The model server sent an unexpected reply: {error}") from error


def _message_to_api(message: Message) -> dict[str, object]:
    if isinstance(message, ToolMessage):
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    result: dict[str, object] = {"role": message.role, "content": message.content}
    if isinstance(message, AssistantMessage) and message.tool_calls:
        result["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ]
    return result


def _tool_to_api(tool: Tool) -> dict[str, object]:
    return {"type": "function", "function": tool.describe()}


# The parts of the API reply that we use. Other fields are ignored.
class _ApiFunction(BaseModel):
    name: str
    arguments: str


class _ApiToolCall(BaseModel):
    id: str = ""
    function: _ApiFunction


class _ApiMessage(BaseModel):
    content: str | None = None
    reasoning: str | None = None
    tool_calls: list[_ApiToolCall] | None = None


class _ApiChoice(BaseModel):
    message: _ApiMessage
    finish_reason: str | None = None


class _ApiUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class _ApiReply(BaseModel):
    choices: list[_ApiChoice] = Field(min_length=1)
    usage: _ApiUsage | None = None


def _response_from_api(reply: _ApiReply) -> ModelResponse:
    choice = reply.choices[0]
    calls = choice.message.tool_calls or []
    ids = [call.id for call in calls]
    if "" in ids or len(ids) != len(set(ids)):
        ids = [f"call_{number}" for number in range(1, len(calls) + 1)]
    usage = reply.usage or _ApiUsage()
    return ModelResponse(
        message=AssistantMessage(
            content=choice.message.content or "",
            reasoning=choice.message.reasoning or "",
            tool_calls=tuple(
                ToolCall(id=id_, name=call.function.name, arguments=call.function.arguments)
                for id_, call in zip(ids, calls, strict=True)
            ),
        ),
        finish_reason=choice.finish_reason or "unknown",
        usage=Usage(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens),
    )
