"""Events: a record of everything that goes in and out of the agent.

Events are only ever added. The state of a chat is rebuilt from them; see history.py.
"""

import fcntl
import os
from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from uuid import UUID

from pydantic import JsonValue, ValidationError

from jarvis_harness.messages import Record

EVENT_VERSION = 4
# Version 2 has no context_reduced, and repeats every message in each model_requested.
# Version 3 does not say which tools belong to the memory.
READABLE_VERSIONS = (2, 3, EVENT_VERSION)


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    RUN_RESUMED = "run_resumed"
    CONTEXT_REDUCED = "context_reduced"
    MODEL_REQUESTED = "model_requested"
    MODEL_RESPONDED = "model_responded"
    MODEL_FAILED = "model_failed"
    TOOL_STARTED = "tool_started"
    APPROVAL_NEEDED = "approval_needed"
    TOOL_FINISHED = "tool_finished"
    RUN_FINISHED = "run_finished"


class Event(Record):
    """One step of a run. `seq` starts at 1 and has no gaps within a run."""

    # Events saved before versions existed have none, so a missing version means 1.
    version: int = 1
    time: datetime
    context_id: str
    run_id: str
    seq: int
    type: EventType
    data: dict[str, JsonValue]


class StoreError(Exception):
    """A chat cannot be read or used."""


class EventStore(Protocol):
    """Anything that can keep the events of chats."""

    def write(self, event: Event) -> None:
        """Save an event. When this returns, the event must survive a crash."""
        ...

    def read(self, context_id: str) -> Sequence[Event]:
        """Return the events of a chat in the order they were written."""
        ...

    def context_ids(self) -> Sequence[str]: ...

    def lock(self, context_id: str) -> AbstractContextManager[None]:
        """Keep other programs from working on the same chat. Raise StoreError if one is."""
        ...


class MemoryStore:
    """Keeps events only while the program runs."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def write(self, event: Event) -> None:
        self.events.append(event)

    def read(self, context_id: str) -> Sequence[Event]:
        events = [event for event in self.events if event.context_id == context_id]
        if not events:
            raise StoreError(f"There is no chat {context_id}.")
        return events

    def context_ids(self) -> Sequence[str]:
        return list(dict.fromkeys(event.context_id for event in self.events))

    def lock(self, context_id: str) -> AbstractContextManager[None]:
        return nullcontext()


class FileStore:
    """Keeps each chat in its own file, with one JSON object per line.

    The files hold full conversations, so only their owner can read them.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def write(self, event: Event) -> None:
        line = event.model_dump_json().encode() + b"\n"
        with self._open(event.context_id, os.O_WRONLY | os.O_APPEND) as descriptor:
            while line:
                line = line[os.write(descriptor, line) :]
            os.fsync(descriptor)

    def read(self, context_id: str) -> Sequence[Event]:
        try:
            content = self._path(context_id).read_bytes()
        except FileNotFoundError as error:
            raise StoreError(f"There is no chat {context_id}.") from error
        # A crash while writing can leave half a line at the end. It never counted as saved.
        lines = content.split(b"\n")[:-1]
        if not lines:
            raise StoreError(f"The chat {context_id} is empty.")
        try:
            return [Event.model_validate_json(line) for line in lines]
        except ValidationError as error:
            raise StoreError(f"The file of chat {context_id} is damaged: {error}") from error

    def context_ids(self) -> Sequence[str]:
        return sorted(path.stem for path in self._folder.glob("*.jsonl") if path.stat().st_size)

    @contextmanager
    def lock(self, context_id: str) -> Generator[None]:
        with self._open(context_id, os.O_RDWR) as descriptor:
            try:
                # The system releases this lock when the program ends, even after a crash.
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise StoreError(f"Another program is using chat {context_id}.") from error
            content = self._path(context_id).read_bytes()
            os.ftruncate(descriptor, content.rfind(b"\n") + 1)
            yield

    @contextmanager
    def _open(self, context_id: str, flags: int) -> Generator[int]:
        path = self._path(context_id)
        self._folder.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, flags | os.O_CREAT, 0o600)
        try:
            yield descriptor
        finally:
            os.close(descriptor)

    def _path(self, context_id: str) -> Path:
        try:
            name = str(UUID(context_id))
        except ValueError as error:
            raise StoreError(f"{context_id!r} is not a chat ID.") from error
        return self._folder / f"{name}.jsonl"
