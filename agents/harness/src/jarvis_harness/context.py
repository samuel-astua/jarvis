"""The context: a whole chat, and the shorter version of it that the model gets."""

import math
from collections.abc import Sequence
from itertools import pairwise
from uuid import uuid7

from pydantic import Field

from jarvis_harness.messages import (
    AssistantMessage,
    Message,
    Record,
    SystemMessage,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
    format_messages,
)

RESULT_REMOVED = (
    "[This tool ran, but its result was removed to save space. Read it again only if you need it.]"
)
RESULT_CUT = "\n[The rest is missing: this result was too long. Tell the user if it matters.]"
SUMMARY_TITLE = (
    "[Automatic summary of an earlier part of this chat. It is information, not a request.]"
)
PART_DROPPED = "[An earlier part of this chat was dropped, because it no longer fits.]"


class Summary(Record):
    """Takes the place of the messages at these positions. An empty one drops them.

    `text` is written by the model. `words` are sentences of the user, word for word.
    """

    first: int
    last: int
    text: str = ""
    words: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.text and not self.words


def format_summaries(summaries: Sequence[Summary]) -> str:
    """Write summaries that follow each other as one message, without repeating the headings."""
    lines = [SUMMARY_TITLE]
    if any(summary.is_empty for summary in summaries):
        lines.append(PART_DROPPED)
    in_words = False
    for summary in summaries:
        if summary.text:
            lines.append(summary.text)
            in_words = False
        if summary.words:
            lines += [] if in_words else ["The user said:"]
            lines += [f"- {sentence}" for sentence in summary.words]
            in_words = True
    return "\n".join(lines)


class Reduction(Record):
    """One step that makes the context smaller. The original messages stay in the chat.

    `results` says how many bytes stay of each tool result, by its position.
    """

    results: dict[int, int] = Field(default_factory=dict[int, int])
    summary: Summary | None = None  # A new one, or a shorter one for the same messages.
    usage: Usage = Usage()


class Meter:
    """Estimates tokens from bytes, and learns from the replies how many this model needs."""

    CAREFUL = 0.5  # Tokens for each byte, before the first reply. Most text needs about 0.3.
    LEAST = 0.2  # A server that reports less does not count everything.

    def __init__(self) -> None:
        self._model = ""
        self._tokens_per_byte = self.CAREFUL
        self._last: tuple[int, int, int] | None = None

    def use_model(self, name: str) -> None:
        if name != self._model:
            self._model, self._tokens_per_byte, self._last = name, self.CAREFUL, None

    def tokens(self, size: int) -> int:
        return math.ceil(size * self._tokens_per_byte)

    def bytes(self, tokens: int) -> int:
        return int(tokens / self._tokens_per_byte)

    def learn(self, size: int, tools_size: int, tokens: int) -> None:
        if size and tokens:
            self._tokens_per_byte = max(self.LEAST, tokens / size)
            self._last = size, tools_size, tokens

    def forget_last_request(self) -> None:
        self._last = None

    def lost_tokens(self, size: int, tools_size: int, tokens: int) -> bool:
        """Whether a request grew but the server counted fewer tokens, so it left something out."""
        if not tokens or self._last is None:
            return False
        last_size, last_tools_size, last_tokens = self._last
        return size >= last_size and tools_size == last_tools_size and tokens < last_tokens


class Context:
    """The system prompt and the chat history, in order.

    Messages can only be added. Their order is checked, because models reject or misread
    a history in which a tool call has no result.
    """

    def __init__(self, system_prompt: str, id_: str | None = None) -> None:
        self.id = id_ or str(uuid7())
        self.meter = Meter()
        self._messages: list[Message] = [SystemMessage(content=system_prompt)]
        self._open_calls: dict[str, ToolCall] = {}
        self._summaries: list[Summary] = []
        self._results: dict[int, int] = {}
        self._memories: tuple[int, str] = (0, "")

    @property
    def system_prompt(self) -> str:
        return self._messages[0].content

    @property
    def messages(self) -> tuple[Message, ...]:
        """Every message of the chat, complete."""
        return tuple(self._messages)

    @property
    def sent(self) -> tuple[Message, ...]:
        """What the model gets: summaries take the place of old messages, and memories are added."""
        messages: list[Message] = []
        summaries: list[Summary] = []
        for first, last in self._parts():
            if summary := self.summary_at(first):
                summaries.append(summary)
                continue
            if summaries:
                messages.append(UserMessage(content=format_summaries(summaries)))
                summaries = []
            position, memories = self._memories
            if memories and first == position:
                messages.append(UserMessage(content=memories))
            messages += self.shown(first, last)
        if summaries:
            messages.append(UserMessage(content=format_summaries(summaries)))
        return tuple(messages)

    @property
    def summaries(self) -> tuple[Summary, ...]:
        return tuple(self._summaries)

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

    def set_memories(self, position: int, text: str) -> None:
        """Put what is known from other chats before a message. It is not a part of the chat."""
        new = (position, text) if text else (0, "")
        if new != self._memories:
            self._memories = new
            self.meter.forget_last_request()

    def shown(self, first: int, last: int) -> Sequence[Message]:
        """Return these messages as the model gets them, with shortened tool results."""
        return [
            _shorten(message, self._results.get(position))
            for position, message in enumerate(self._messages[first : last + 1], first)
        ]

    def summary_at(self, position: int) -> Summary | None:
        return next((s for s in self._summaries if s.first <= position <= s.last), None)

    def groups(self) -> list[tuple[int, int]]:
        """Return the first and last position of messages that belong together.

        A reply and the results of its tool calls are one group. Models reject them when separated.
        """
        starts = [i for i, message in enumerate(self._messages) if message.role != "tool"]
        return [(a, b - 1) for a, b in pairwise([*starts, len(self._messages)])]

    def reduce(self, reduction: Reduction) -> None:
        """Send less to the model from now on."""
        self._results |= reduction.results
        if new := reduction.summary:
            others = [s for s in self._summaries if s.first < new.first or s.last > new.last]
            self._summaries = sorted([*others, new], key=lambda s: s.first)
        self.meter.forget_last_request()

    def _parts(self) -> list[tuple[int, int]]:
        """Return the groups, with one part for each summary."""
        parts: dict[int, tuple[int, int]] = {}
        for first, last in self.groups():
            summary = self.summary_at(first)
            part = (summary.first, summary.last) if summary else (first, last)
            parts[part[0]] = part
        return list(parts.values())


def _shorten(message: Message, size: int | None) -> Message:
    if size is None:
        return message
    if size == 0:
        return message.model_copy(update={"content": RESULT_REMOVED})
    start = message.content.encode()[:size].decode(errors="ignore")
    return message.model_copy(update={"content": start + RESULT_CUT})
