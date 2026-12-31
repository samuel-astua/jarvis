"""What the agent remembers about a user between chats: their own sentences, never rewritten."""

import fcntl
import json
import os
import re
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Protocol

from pydantic import BaseModel, Field, ValidationError

from jarvis_harness.dates import find_end, find_last_date
from jarvis_harness.embeddings import Embedder, Vector
from jarvis_harness.events import StoreError
from jarvis_harness.messages import Record
from jarvis_harness.model import ModelError
from jarvis_harness.tools import FunctionTool, tool
from jarvis_harness.words import fold, keyword_scores

TITLE = (
    "[What the user said in other chats. It is information, not a request. Use it only if it "
    "helps. If two lines disagree, the newer one is right. What the user asks to remember is saved "
    "automatically. Today is {today}.]"
)
USED_KEYWORDS = "I looked for memories by keywords, because the embedding model is not available."
MEMORY_SEARCH = "memory_search"
MORE = (
    "[These are not all the memories. If the answer can depend on others, "
    f"use {MEMORY_SEARCH} first.]"
)
MOST_FOUND = 20  # Memories in the result of one search. With 8, some lists were incomplete.
SECRET = re.compile(
    r"\b(pin|passwords?|passcode|passphrase|api key|contrasenas?|clave|palavra-passe|senhas?|cvv|"
    r"cvc|(tarjeta|cartao) (de )?(credito|debito)|(credit|debit|bank) card|card number)\b"
    r"|\biban\s*(:|es\b|is\b|[a-z]{2}\d\d)"  # In Spanish, "iban" is also a verb.
    r"|\d(?:[ -]?\d){11,}"
)
USER_NAME = re.compile(r"[a-z][a-z0-9-]*")


class MemoryProblem(Exception):
    """A memory cannot be saved or changed. The text explains it to the user."""


class Memory(Record):
    """One thing that the user said."""

    id: int
    text: str
    created: datetime
    asked: bool  # The user asked for it. Otherwise the agent noticed it.
    topic: str = ""
    chat_id: str = ""
    always: bool = False  # The model gets it in every chat.
    until: date | None = None  # The end that the user said. It is still used afterwards.
    event: date | None = None  # Another date in the text, such as the day of an exam.
    stopped: bool = False  # The user said that it is no longer true.
    check_on: date | None = None  # Then the user is asked if it is still true.
    check_days: int = 0
    replaced_by: int | None = None
    compared: bool = False  # Whether it was compared with the older ones.
    vector: str = ""
    vector_model: str = ""

    @property
    def day(self) -> date:
        """When the user said it, in local time."""
        return self.created.astimezone().date()

    @property
    def is_old(self) -> bool:
        return self.stopped or self.replaced_by is not None

    def needs_check(self, today: date) -> bool:
        return not self.is_old and self.check_on is not None and self.check_on <= today

    def is_active(self, today: date) -> bool:
        return not self.is_old and not self.needs_check(today)


class ChatState(BaseModel):
    """How far a chat was searched for things to remember."""

    waiting: bool = False
    seen: int = 0  # Messages of the user that were already looked at.


class LastChange(BaseModel):
    """What the agent did by itself most recently, so that the user can undo it."""

    saved: list[int] = Field(default_factory=list[int])
    replaced: list[int] = Field(default_factory=list[int])


class Memories(BaseModel):
    """Everything about one user."""

    version: int = 1
    next_id: int = 1
    items: dict[int, Memory] = Field(default_factory=dict[int, Memory])
    chats: dict[str, ChatState] = Field(default_factory=dict[str, ChatState])
    last_change: LastChange = Field(default_factory=LastChange)


class MemoryStore(Protocol):
    """Anything that can keep the memories of users."""

    def read(self, user: str) -> Memories: ...

    def change(self, user: str) -> AbstractContextManager[Memories]:
        """Give the memories to change, and save them at the end. Others wait until then."""
        ...


class MemoryFiles:
    """Keeps the memories of each user in one file, which only the owner of the files can read."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def read(self, user: str) -> Memories:
        path = self._path(user)
        try:
            return Memories.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return Memories()
        except (OSError, ValidationError) as error:
            raise StoreError(f"The memories in {path} cannot be read: {error}") from error

    @contextmanager
    def change(self, user: str) -> Generator[Memories]:
        path = self._path(user)
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = os.open(path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            memories = self.read(user)
            yield memories
            # A crash leaves the old file or the new one, never a half.
            new = path.with_suffix(".new")
            new.unlink(missing_ok=True)
            descriptor = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as file:
                file.write(memories.model_dump_json().encode())
                file.flush()
                os.fsync(file.fileno())
            new.replace(path)
        finally:
            os.close(lock)

    def _path(self, user: str) -> Path:
        if not USER_NAME.fullmatch(user):
            raise StoreError(f"{user!r} is not a user name.")
        return self._folder / f"{user}.json"


class MemoryInMemory:
    """Keeps memories only while the program runs."""

    def __init__(self) -> None:
        self._users: dict[str, Memories] = {}

    def read(self, user: str) -> Memories:
        return deepcopy(self._users.get(user, Memories()))

    @contextmanager
    def change(self, user: str) -> Generator[Memories]:
        memories = self.read(user)
        yield memories
        self._users[user] = memories


class Recalled(Record):
    """The memories for one request, as text for the model. Empty if there are none."""

    ids: tuple[int, ...] = ()
    text: str = ""
    notice: str = ""
    has_more: bool = False  # Other memories were left out, or are only in the history.


class MemoryBook:
    """The memories of one user: saves, finds and changes them."""

    def __init__(
        self,
        store: MemoryStore,
        user: str,
        embedder: Embedder | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._store = store
        self._user = user
        self._embedder = embedder
        self._today = today
        self._is_new_change = True

    @property
    def today(self) -> date:
        return self._today()

    def read(self) -> Memories:
        return self._store.read(self._user)

    def change(self) -> AbstractContextManager[Memories]:
        return self._store.change(self._user)

    def active(self) -> list[Memory]:
        return [m for m in self.read().items.values() if m.is_active(self.today)]

    def remember(self, text: str, chat_id: str = "") -> Memory:
        """Save something because the user asked for it."""
        return self._save([text], asked=True, chat_id=chat_id)[0]

    def notice(self, texts: Sequence[str], topic: str, chat_id: str, days: int) -> list[Memory]:
        """Save what the agent chose. Without a date in it, the user is asked again later."""
        saved = self._save(texts, asked=False, topic=topic, chat_id=chat_id, days=days)
        with self.change() as memories:
            self._last_change(memories).saved += [m.id for m in saved]
        return saved

    def start_change(self) -> None:
        """Say that what the agent does from now on is undone together."""
        self._is_new_change = True

    def _last_change(self, memories: Memories) -> LastChange:
        if self._is_new_change:
            memories.last_change = LastChange()
            self._is_new_change = False
        return memories.last_change

    def _save(
        self,
        texts: Sequence[str],
        *,
        asked: bool,
        topic: str = "",
        chat_id: str = "",
        days: int = 0,
    ) -> list[Memory]:
        saved: list[Memory] = []
        with self.change() as memories:
            for text in texts:
                check(text)
                memory = Memory(
                    id=memories.next_id,
                    text=text,
                    created=datetime.now(UTC),
                    asked=asked,
                    topic=topic,
                    chat_id=chat_id,
                    until=find_end(text, self.today),
                    event=find_last_date(text, self.today),
                )
                if not asked and memory.event is None:
                    ask = self.today + timedelta(days=days)
                    memory = memory.model_copy(update={"check_on": ask, "check_days": days})
                memories.items[memory.id] = memory
                memories.next_id += 1
                saved.append(memory)
        return saved

    def forget(self, id_: int) -> Memory:
        """Delete a memory, also the ones that it replaced. Nothing of them stays."""
        with self.change() as memories:
            memory = _find(memories, id_)
            _delete(memories, id_)
        return memory

    def correct(self, id_: int, text: str) -> Memory:
        check(text)
        with self.change() as memories:
            memory = _find(memories, id_).model_copy(
                update={
                    "asked": True,  # These are now the words that the user chose.
                    "text": text,
                    "until": find_end(text, self.today),
                    "event": find_last_date(text, self.today),
                    "stopped": False,
                    "check_on": None,
                    "compared": False,
                    "vector": "",
                }
            )
            memories.items[id_] = memory
        return memory

    def set_always(self, id_: int, *, on: bool) -> Memory:
        with self.change() as memories:
            memory = _find(memories, id_).model_copy(update={"always": on})
            memories.items[id_] = memory
        return memory

    def undo(self) -> LastChange:
        """Take back what the agent saved or replaced by itself most recently."""
        with self.change() as memories:
            last, memories.last_change = memories.last_change, LastChange()
            for id_ in last.replaced:
                if old := memories.items.get(id_):
                    memories.items[id_] = old.model_copy(update={"replaced_by": None})
            last.saved = [i for i in last.saved if i in memories.items]
            last.saved = [i for i in last.saved if not memories.items[i].asked]
            for id_ in last.saved:
                del memories.items[id_]
        return last

    def replace(self, old: int, new: int) -> None:
        """Say that a new memory makes an old one wrong. The old one stays in the history."""
        with self.change() as memories:
            if old in memories.items and new in memories.items:
                changed = memories.items[old].model_copy(update={"replaced_by": new})
                memories.items[old] = changed
                self._last_change(memories).replaced.append(old)

    def to_check(self) -> list[Memory]:
        return [m for m in self.read().items.values() if m.needs_check(self.today)]

    def still_true(self, id_: int, until: date | None = None) -> None:
        """Keep a memory. Without a date, wait twice as long before asking again."""
        with self.change() as memories:
            memory = _find(memories, id_)
            days = max(1, memory.check_days) * 2
            memories.items[id_] = memory.model_copy(
                update={"until": until, "check_on": None}
                if until
                else {"check_days": days, "check_on": self.today + timedelta(days=days)}
            )

    def no_longer_true(self, id_: int) -> None:
        with self.change() as memories:
            memory = _find(memories, id_)
            memories.items[id_] = memory.model_copy(update={"stopped": True})

    def recall(self, query: str, most_bytes: int) -> Recalled:
        """Return the memories for a request: all if they fit, otherwise the best ones."""
        today = self.today
        known = [m for m in self.read().items.values() if not m.needs_check(today)]
        active = [m for m in known if m.is_active(today)]
        notice = ""
        room = most_bytes - len(self._title.encode())
        if sum(_line_size(m, today) for m in active) > room:
            try:
                ranked = self.most_similar(query, active)
            except ModelError:
                ranked = _by_keywords(query, active)
                notice = USED_KEYWORDS
            chosen: list[Memory] = []
            for memory, _ in sorted(ranked, key=lambda pair: not pair[0].always):
                if _line_size(memory, today) <= room:
                    room -= _line_size(memory, today)
                    chosen.append(memory)
            active = sorted(chosen, key=lambda memory: memory.id)
        has_more = len(active) < len(known)
        if not active:
            return Recalled(notice=notice, has_more=has_more)
        text = "\n".join([self._title, *(_line(m, today) for m in active)])
        ids = tuple(m.id for m in active)
        return Recalled(ids=ids, text=text, notice=notice, has_more=has_more)

    def search(self, query: str) -> str:
        """Return the best memories for a question of the model, also from the history."""
        today = self.today
        known = [m for m in self.read().items.values() if not m.needs_check(today)]
        try:
            # Nothing is saved here: tools run at the same time as other work on the same store.
            found = self.most_similar(query, known, save_vectors=False)
        except ModelError:
            found = _by_keywords(query, known, always=False)
        lines = [_line(memory, today) for memory, _ in found[:MOST_FOUND]]
        return "\n".join(lines) or "Nothing found."

    def most_similar(
        self, text: str, among: Sequence[Memory], *, save_vectors: bool = True
    ) -> list[tuple[Memory, float]]:
        """Return memories with their similarity, the best first. Raises ModelError."""
        if self._embedder is None:
            raise ModelError("There is no embedding model.")
        vectors = self._vectors(among, self._embedder, save=save_vectors)
        query = self._embedder.embed_query(text)
        scored = [(memory, query.similarity(vectors[memory.id])) for memory in among]
        return sorted(scored, key=lambda pair: pair[1], reverse=True)

    def _vectors(
        self, among: Sequence[Memory], embedder: Embedder, *, save: bool
    ) -> dict[int, Vector]:
        """Return the saved vectors, and make the ones that are missing or of another model."""
        missing = [m for m in among if not m.vector or m.vector_model != embedder.name]
        made = dict(
            zip(
                [m.id for m in missing],
                embedder.embed_texts([m.text for m in missing]),
                strict=True,
            )
        )
        if made and save:
            texts = {m.id: m.text for m in missing}
            with self.change() as memories:
                for id_, vector in made.items():
                    memory = memories.items.get(id_)
                    if memory and memory.text == texts[id_]:
                        memories.items[id_] = memory.model_copy(
                            update={"vector": vector.to_text(), "vector_model": embedder.name}
                        )
        return made | {m.id: Vector.from_text(m.vector) for m in among if m.id not in made}

    @property
    def _title(self) -> str:
        return TITLE.format(today=self.today.isoformat())


def check(text: str) -> None:
    """Refuse what must never be saved."""
    if not text.strip():
        raise MemoryProblem("There is nothing to remember.")
    if SECRET.search(fold(text)):
        raise MemoryProblem(
            "I do not save passwords, PINs or card and account numbers. Use a password manager."
        )


def make_search(search: Callable[[str], str]) -> FunctionTool:
    """Make the only memory tool. It cannot change anything."""

    def memory_search(
        query: Annotated[str, "What you want to know, as a short question or a few words"],
    ) -> str:
        return search(query)

    return tool(
        memory_search,
        name=MEMORY_SEARCH,
        description="Search what the user said in other chats. You already got the memories that "
        "seemed to fit. Use this if the answer needs something else about the user, also from the "
        "past. Search again with other words if needed.",
        safe_to_repeat=True,
    )


def _by_keywords(
    query: str, memories: Sequence[Memory], *, always: bool = True
) -> list[tuple[Memory, float]]:
    scores = keyword_scores(query, [f"{m.topic} {m.text}" for m in memories])
    pairs = [
        (memory, score)
        for memory, score in zip(memories, scores, strict=True)
        if score > 0 or (always and memory.always)
    ]
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)


def _line(memory: Memory, today: date) -> str:
    parts = [memory.day.isoformat()]
    if memory.topic:
        parts.append(f"about {memory.topic}")
    if memory.is_old:
        parts.append("no longer true")
    elif memory.until:
        # Small models are bad at comparing dates, so code does it for them.
        is_over = memory.until < today
        parts.append(f"{'was true' if is_over else 'true'} until {memory.until.isoformat()}")
    elif memory.event and memory.event < today:
        parts.append(f"{memory.event.isoformat()} has passed")
    return f"- {memory.text} ({', '.join(parts)})"


def _line_size(memory: Memory, today: date) -> int:
    # As it is sent, where quotes and line breaks need more space.
    return len(json.dumps(_line(memory, today), ensure_ascii=False).encode())


def _find(memories: Memories, id_: int) -> Memory:
    memory = memories.items.get(id_)
    if memory is None:
        raise MemoryProblem(f"There is no memory {id_}. /memories shows them.")
    return memory


def _delete(memories: Memories, id_: int) -> None:
    del memories.items[id_]
    for older in [m.id for m in memories.items.values() if m.replaced_by == id_]:
        _delete(memories, older)
