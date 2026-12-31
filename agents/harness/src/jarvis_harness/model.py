"""Connections to language models."""

import json
import time
from collections.abc import Sequence
from typing import Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from jarvis_harness.messages import AssistantMessage, Message, Record, ToolCall, ToolMessage, Usage
from jarvis_harness.tools import Tool

# The server is busy or restarts, which is often over in a moment. A request to a model changes
# nothing, so it is safe to repeat. A timeout is not here, because the user already waited long.
_TEMPORARY = (429, 502, 503)
_WAITS = (1, 4)  # Seconds before the second and the third try.


class ModelError(Exception):
    """The model could not be reached or gave an unusable reply."""


class ModelInfo(Record):
    """Describes a model: what it is called, where it runs and what the user set for it.

    `context_tokens` makes the context smaller than the server allows. A server that does not say
    how much it allows needs it.
    """

    name: str
    base_url: str
    context_tokens: int | None = Field(default=None, gt=0)
    timeout_seconds: float = Field(default=300, gt=0)


class ModelLimits(Record):
    """What the model can do now. This can change when the server restarts."""

    context_tokens: int = Field(gt=0)
    can_think: bool = False


class ModelResponse(Record):
    """One reply from the model."""

    message: AssistantMessage
    finish_reason: str
    usage: Usage = Usage()


class Model(Protocol):
    """Anything that can continue a conversation."""

    @property
    def info(self) -> ModelInfo: ...

    def limits(self) -> ModelLimits:
        """Ask the server. Raise ModelError if the size of the context is not known."""
        ...

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        max_tokens: int,
        think: bool | None = None,
    ) -> ModelResponse:
        """Continue the conversation. Without `think`, the model does what it does by default."""
        ...


class ChatCompletionsModel:
    """A model behind an OpenAI-style API, such as Ollama."""

    def __init__(
        self, info: ModelInfo, transport: httpx.BaseTransport | None = None, *, key: str = ""
    ) -> None:
        self.info = info  # Without the key, because this is saved with every chat.
        # trust_env=False keeps proxy settings from sending local traffic elsewhere.
        self._client = httpx.Client(
            base_url=info.base_url,
            timeout=info.timeout_seconds,
            transport=transport,
            trust_env=False,
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )

    def limits(self) -> ModelLimits:
        found = self._ollama_limits()
        sizes = [size for size in (self.info.context_tokens, found.context_tokens) if size]
        if not sizes:
            raise ModelError(
                f"The server does not say how large the context of {self.info.name} is. "
                "Set it with --context."
            )
        return ModelLimits(context_tokens=min(sizes), can_think="thinking" in found.capabilities)

    def _ollama_limits(self) -> _OllamaLimits:
        """Ask Ollama. Another server does not know these addresses, so nothing is found."""
        root = self._client.base_url.copy_with(path="/")
        name = self.info.name
        try:
            # Ollama only knows the size once the model is loaded. This loads it.
            loaded = self._client.post(root.join("api/generate"), json={"model": name})
            if loaded.status_code == 404 and "model" in loaded.text:
                raise ModelError(f"The model server does not have the model {name}.")
            running = self._client.get(root.join("api/ps"))
            about = self._client.post(root.join("api/show"), json={"model": name})
        except httpx.HTTPError as error:
            raise ModelError(
                f"Cannot reach the model server at {self._client.base_url}: {error}"
            ) from error
        if not (loaded.is_success and running.is_success and about.is_success):
            return _OllamaLimits()
        try:
            models = _OllamaRunning.model_validate_json(running.content).models
            capabilities = _OllamaModel.model_validate_json(about.content).capabilities
        except ValidationError:
            return _OllamaLimits()
        names = (name, f"{name}:latest")
        size = next((model.context_length for model in models if model.name in names), 0)
        return _OllamaLimits(context_tokens=size, capabilities=capabilities)

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        max_tokens: int,
        think: bool | None = None,
    ) -> ModelResponse:
        body: dict[str, object] = {
            "model": self.info.name,
            "messages": [_message_to_api(message) for message in messages],
            "max_tokens": max_tokens,
        }
        if think is False:
            body["reasoning_effort"] = "none"
        if tools:
            body["tools"] = [_tool_to_api(tool) for tool in tools]
        try:
            reply = self._ask(body)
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

    def _ask(self, body: dict[str, object]) -> httpx.Response:
        """Send a request, and try again if the server only fails for a moment."""
        for seconds in _WAITS:
            reply = self._client.post("chat/completions", json=body)
            if reply.status_code not in _TEMPORARY:
                return reply
            time.sleep(seconds)
        return self._client.post("chat/completions", json=body)


def request_size(messages: Sequence[Message], tools: Sequence[Tool] = ()) -> int:
    """Return the bytes of what is sent to a model. The tokens depend on the model."""
    parts = [*map(_message_to_api, messages), *map(_tool_to_api, tools)]
    return sum(len(json.dumps(part, ensure_ascii=False).encode()) for part in parts)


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


class _OllamaLimits(BaseModel):
    context_tokens: int = 0
    capabilities: list[str] = Field(default_factory=list[str])


class _OllamaLoaded(BaseModel):
    name: str
    context_length: int = 0


class _OllamaRunning(BaseModel):
    models: list[_OllamaLoaded]


class _OllamaModel(BaseModel):
    capabilities: list[str] = Field(default_factory=list[str])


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
    reasoning_content: str | None = None  # The name that other servers use.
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
            reasoning=choice.message.reasoning or choice.message.reasoning_content or "",
            tool_calls=tuple(
                ToolCall(id=id_, name=call.function.name, arguments=call.function.arguments)
                for id_, call in zip(ids, calls, strict=True)
            ),
        ),
        finish_reason=choice.finish_reason or "unknown",
        usage=Usage(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens),
    )
