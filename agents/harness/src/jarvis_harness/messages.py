"""The messages that make up a conversation with a model."""

import json
from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

type ToolKind = Literal["outside", "memory", "none"]
"""`memory` tools belong to the agent and only work with what the user said. All others can bring in
text that anybody wrote. Only our own code can say that a tool is not from outside. `none` is for an
error of our own code because there is no such tool, so nothing came in."""


class Record(BaseModel):
    """Base for data that never changes once it is created."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolCall(Record):
    """A request from the model to run a tool.

    `arguments` is the exact JSON text the model wrote, which may be broken.
    """

    id: str
    name: str
    arguments: str

    def parse_arguments(self) -> dict[str, object]:
        """Return the arguments, or raise ValueError if they are not a JSON object."""
        try:
            parsed: object = json.loads(self.arguments)
        except json.JSONDecodeError as error:
            raise ValueError(f"The arguments are not valid JSON: {error}") from error
        if not isinstance(parsed, dict):
            raise ValueError("The arguments must be a JSON object.")
        return cast(dict[str, object], parsed)


class SystemMessage(Record):
    """Instructions that apply to the whole conversation."""

    role: Literal["system"] = "system"
    content: str


class UserMessage(Record):
    """What the user said."""

    role: Literal["user"] = "user"
    content: str


class AssistantMessage(Record):
    """What the model replied: text, tool calls or both."""

    role: Literal["assistant"] = "assistant"
    content: str = ""
    reasoning: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class ToolMessage(Record):
    """The result of one tool call."""

    role: Literal["tool"] = "tool"
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    kind: ToolKind = "outside"


type Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


class Usage(Record):
    """How many tokens were used."""

    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


def format_messages(messages: tuple[Message, ...]) -> str:
    """Return the messages as text that is easy to read."""
    blocks: list[str] = []
    for message in messages:
        match message:
            case SystemMessage() | UserMessage():
                blocks.append(f"[{message.role}]\n{message.content}")
            case AssistantMessage():
                lines = ["[assistant]"]
                if message.reasoning:
                    lines.append(f"(reasoning) {message.reasoning.strip()}")
                if message.content:
                    lines.append(message.content)
                lines += [f"-> {call.name}({call.arguments})" for call in message.tool_calls]
                blocks.append("\n".join(lines))
            case ToolMessage():
                label = "memory" if message.kind == "memory" else "tool"
                label += " error" if message.is_error else ""
                blocks.append(f"[{label}: {message.name}]\n{message.content}")
    return "\n\n".join(blocks)
