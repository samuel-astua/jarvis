"""The context: everything the model sees of a conversation."""

from uuid import uuid7

from jarvis_harness.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    format_messages,
)


class Context:
    """The system prompt and the chat history, in order.

    Messages can only be added. Their order is checked, because models reject or misread
    a history in which a tool call has no result.
    """

    def __init__(self, system_prompt: str, id_: str | None = None) -> None:
        self.id = id_ or str(uuid7())
        self._messages: list[Message] = [SystemMessage(content=system_prompt)]
        self._open_calls: dict[str, ToolCall] = {}

    @property
    def system_prompt(self) -> str:
        return self._messages[0].content

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    @property
    def open_calls(self) -> tuple[ToolCall, ...]:
        """The tool calls that have no result yet."""
        return tuple(self._open_calls.values())

    def __str__(self) -> str:
        return format_messages(self.messages)

    def add(self, message: Message) -> None:
        if isinstance(message, SystemMessage):
            raise ValueError("The system message is set once, when the context is created.")
        if isinstance(message, ToolMessage):
            if message.tool_call_id not in self._open_calls:
                raise ValueError(f"No open tool call has the ID {message.tool_call_id!r}.")
            del self._open_calls[message.tool_call_id]
        elif self._open_calls:
            raise ValueError("Every tool call needs a result before the next message.")
        if isinstance(message, AssistantMessage):
            calls = {call.id: call for call in message.tool_calls}
            if len(calls) != len(message.tool_calls):
                raise ValueError("Tool call IDs must be different within a message.")
            self._open_calls = calls
        self._messages.append(message)
