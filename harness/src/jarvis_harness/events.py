"""A structured record of everything that goes in and out of a run."""

import os
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue

from jarvis_harness.messages import Record


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    MODEL_REQUESTED = "model_requested"
    MODEL_RESPONDED = "model_responded"
    MODEL_FAILED = "model_failed"
    TOOL_STARTED = "tool_started"
    TOOL_FINISHED = "tool_finished"
    TOOL_CANCELLED = "tool_cancelled"
    RUN_FINISHED = "run_finished"


class Event(Record):
    """One step of a run. `seq` starts at 1 and has no gaps within a run."""

    time: datetime
    context_id: str
    run_id: str
    seq: int
    type: EventType
    data: dict[str, JsonValue]


class EventLog(Protocol):
    """Anything that can store events."""

    def write(self, event: Event) -> None: ...


class JsonLinesLog:
    """Stores each run in its own file, with one JSON object per line.

    The files hold full conversations, so only their owner can read them.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def write(self, event: Event) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._folder / f"{event.run_id}.jsonl"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as file:
            file.write(event.model_dump_json() + "\n")
