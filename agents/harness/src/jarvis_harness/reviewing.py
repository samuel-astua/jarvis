"""Connects a chat with the memory: what is saved, when, and what the user is told."""

from collections.abc import Callable, Sequence
from datetime import date

from jarvis_harness.context import Context
from jarvis_harness.dates import find_last_date
from jarvis_harness.events import EventStore, StoreError
from jarvis_harness.history import restore
from jarvis_harness.memory import MEMORY_SEARCH, ChatState, Memory, MemoryBook, MemoryProblem
from jarvis_harness.model import ModelError
from jarvis_harness.noticing import SMALLEST_CHAT, Noticer, Stopped, asked_to_remember
from jarvis_harness.words import fold

SIMILAR = 0.6  # Below this, two memories are never about the same thing.
YES = {"yes", "y", "si", "s", "sim"}
NO = {"no", "n", "nao"}


class Reviewer:
    """Searches chats for things to remember, and keeps the memory in order."""

    def __init__(
        self,
        book: MemoryBook,
        noticer: Noticer,
        store: EventStore,
        is_untrusted: Callable[[str], bool],
    ) -> None:
        self._book = book
        self._noticer = noticer
        self._store = store
        self._is_untrusted = is_untrusted

    def save_request(self, text: str, chat_id: str = "") -> str | None:
        """Save at once what the user asks to remember. Return what to show."""
        wanted = asked_to_remember(text)
        if wanted is None:
            return None
        try:
            return describe_saved(self._book.remember(wanted, chat_id))
        except MemoryProblem as error:
            return str(error)

    def mark(self, context: Context) -> None:
        """Note that a chat has new messages, so that `review` looks at it, even after a crash."""
        count = len(_said(context))
        if count < SMALLEST_CHAT:
            return
        state = self._book.read().chats.get(context.id, ChatState())
        if not state.waiting:
            with self._book.change() as memories:
                chat = memories.chats.setdefault(context.id, ChatState())
                chat.waiting = True

    @property
    def has_work(self) -> bool:
        memories = self._book.read()
        waiting = any(chat.waiting for chat in memories.chats.values())
        return waiting or bool(self._to_compare())

    def review(self) -> list[str]:
        """Look at the chats that changed. Return what to tell the user.

        Raises nothing if it has to stop early. What is left is done the next time.
        """
        news: list[str] = []
        self._book.start_change()
        try:
            for chat_id, chat in self._book.read().chats.items():
                if chat.waiting:
                    news += self._review_chat(chat_id, chat.seen)
            for memory in self._to_compare():
                news += self._compare(memory)
        except ModelError, Stopped:
            pass
        return news

    def _review_chat(self, chat_id: str, seen: int) -> list[str]:
        try:
            history = restore(self._store.read(chat_id))
        except StoreError:
            self._done(chat_id, seen)  # It was deleted, or another version saved it.
            return []
        said = _said(history.context)
        used_tools = any(  # A search in the memory only returns the words of the user.
            message.role == "tool" and message.name != MEMORY_SEARCH
            for message in history.context.messages
        )
        if used_tools and self._is_untrusted(chat_id):
            self._done(chat_id, len(said))
            return []
        found = self._noticer.notice(said, seen)
        if found is None:
            # The chat can still become important, so its messages are not done.
            self._done(chat_id, seen)
            return []
        known = {memory.text for memory in self._book.read().items.values()}
        new = [sentence for sentence in found.sentences if sentence not in known]
        saved = self._book.notice(new, found.topic, chat_id, found.days) if new else []
        self._done(chat_id, len(said))
        return [describe_saved(memory) for memory in saved]

    def _done(self, chat_id: str, seen: int) -> None:
        with self._book.change() as memories:
            memories.chats[chat_id] = ChatState(waiting=False, seen=seen)

    def _to_compare(self) -> list[Memory]:
        return [memory for memory in self._book.active() if not memory.compared]

    def _compare(self, new: Memory) -> list[str]:
        """Compare a new memory with the older one that is most similar."""
        older = [memory for memory in self._book.active() if memory.id < new.id]
        news: list[str] = []
        try:
            best = self._book.most_similar(new.text, older)[:1] if older else []
        except ModelError:
            best = []  # Without vectors there is no good guess. The model sees both dates.
        for old, similarity in best:
            result = self._noticer.compare(old.text, new.text) if similarity >= SIMILAR else ""
            if result == "same":
                self._book.forget(new.id)
                return [f"I already knew this, as memory {old.id}: {old.text}"]
            if result == "replaces":
                self._book.replace(old.id, new.id)
                news.append(f"Memory {new.id} replaces {old.id}: {old.text}  (/undo)")
        with self._book.change() as memories:
            if new.id in memories.items:
                memories.items[new.id] = memories.items[new.id].model_copy(
                    update={"compared": True}
                )
        return news

    def check(self, memory: Memory, answer: str) -> str | None:
        """Use the answer to "Is this still true?". Return what to show, or None if unclear."""
        word = fold(answer).strip(" .!")
        if word in NO:
            self._book.no_longer_true(memory.id)
            return "OK, I no longer use it."
        until = find_last_date(answer, self._book.today)
        if until is None and word not in YES:
            return None
        self._book.still_true(memory.id, until)
        return f"OK, until {_day(until)}." if until else "OK."


def describe_saved(memory: Memory) -> str:
    until = f" until {_day(memory.until)}" if memory.until else ""
    topic = f" ({memory.topic})" if memory.topic else ""
    return f"Remembered{until}{topic}: {memory.text}  (/forget {memory.id})"


def describe_memories(memories: Sequence[Memory], today: date) -> str:
    """List memories by topic."""
    lines: list[str] = []
    for topic in dict.fromkeys(memory.topic for memory in memories):
        lines.append(topic or "Without a topic")
        for memory in memories:
            if memory.topic == topic:
                lines.append(f"  {memory.id:>3}  {memory.text}  ({_details(memory, today)})")
    return "\n".join(lines) or "I have no memories."


def _details(memory: Memory, today: date) -> str:
    parts = [_day(memory.day), "you asked" if memory.asked else "noticed"]
    if memory.always:
        parts.append("always")
    if memory.replaced_by:
        parts.append(f"replaced by {memory.replaced_by}")
    elif memory.stopped:
        parts.append("no longer true")
    elif memory.until:
        parts.append(f"until {_day(memory.until)}")
    elif memory.check_on:
        is_due = memory.needs_check(today)
        parts.append("is it still true?" if is_due else f"I ask again on {_day(memory.check_on)}")
    return ", ".join(parts)


def _day(day: date | None) -> str:
    return f"{day:%Y-%m-%d}" if day else ""


def _said(context: Context) -> list[str]:
    return [message.content for message in context.messages if message.role == "user"]
