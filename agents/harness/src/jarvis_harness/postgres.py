"""Keeps the events of chats in Postgres, so that several programs and machines can share them."""

import threading
from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any, LiteralString, Self
from uuid import UUID

import psycopg
from psycopg.types.json import Json
from pydantic import ValidationError

from jarvis_harness.events import Event, StoreError
from jarvis_harness.memory import Memories

# `data` is json and not jsonb, because jsonb refuses text with zero bytes, which a file can have.
# Events can be added, or deleted with their chat, but never changed.
SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version integer NOT NULL,
    time timestamptz NOT NULL,
    context_id uuid NOT NULL,
    run_id uuid NOT NULL,
    seq integer NOT NULL,
    type text NOT NULL,
    data json NOT NULL,
    UNIQUE (run_id, seq)
);
CREATE INDEX IF NOT EXISTS events_by_context ON events (context_id, id);
CREATE OR REPLACE FUNCTION refuse_event_change() RETURNS trigger LANGUAGE plpgsql AS
    $$ BEGIN RAISE EXCEPTION 'events cannot be changed'; END $$;
CREATE OR REPLACE TRIGGER events_never_change BEFORE UPDATE ON events
    FOR EACH ROW EXECUTE FUNCTION refuse_event_change();
CREATE TABLE IF NOT EXISTS memories (
    user_name text PRIMARY KEY,
    data json NOT NULL
);
"""
SCHEMA_LOCK = 5_102_026  # Any fixed number. Keeps two programs from creating the table at once.


class PostgresStore:
    """Keeps events in a table. Creates the table if it is missing.

    The lock of a chat belongs to the database connection, and events are saved through the same
    connection. If the connection breaks, the lock is gone, but so is the ability to save. The run
    then stops, and no two programs can work on the same chat.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        self._locked: set[str] = set()
        # A tool can save a memory while the agent saves an event. Without this, the event would
        # become a part of the change of the memory, and be lost if that fails.
        self._busy = threading.RLock()
        self._connection = self._connect()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._connection.close()

    def write(self, event: Event) -> None:
        self._execute(
            "INSERT INTO events (version, time, context_id, run_id, seq, type, data)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s)",
            event.version,
            event.time,
            event.context_id,
            event.run_id,
            event.seq,
            event.type.value,
            Json(event.data),
        )

    def read(self, context_id: str) -> Sequence[Event]:
        rows = self._execute(
            "SELECT version, time, context_id::text, run_id::text, seq, type, data"
            " FROM events WHERE context_id = %s ORDER BY id",
            _chat_uuid(context_id),
        )
        if not rows:
            raise StoreError(f"There is no chat {context_id}.")
        names = ("version", "time", "context_id", "run_id", "seq", "type", "data")
        return [Event.model_validate(dict(zip(names, row, strict=True))) for row in rows]

    def context_ids(self) -> Sequence[str]:
        return [row[0] for row in self._execute("SELECT DISTINCT context_id::text FROM events")]

    @contextmanager
    def lock(self, context_id: str) -> Generator[None]:
        key = str(_chat_uuid(context_id))
        if self._connection.closed and not self._locked:
            self._connection = self._connect()
        busy = key in self._locked  # Postgres would let the same connection lock twice.
        lock = "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))"
        if busy or not self._execute(lock, key)[0][0]:
            raise StoreError(f"Another program is using chat {context_id}.")
        self._locked.add(key)
        try:
            yield
        finally:
            self._locked.remove(key)
            if not self._connection.closed:
                self._execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", key)

    def read_memories(self, user: str) -> Memories:
        rows = self._execute("SELECT data FROM memories WHERE user_name = %s", user)
        try:
            return Memories.model_validate(rows[0][0]) if rows else Memories()
        except ValidationError as error:
            raise StoreError(f"The memories of {user} cannot be read: {error}") from error

    @contextmanager
    def change_memories(self, user: str) -> Generator[Memories]:
        try:
            with self._busy, self._connection.transaction():
                lock = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))"
                self._execute(lock, user)
                memories = self.read_memories(user)
                yield memories
                self._execute(
                    "INSERT INTO memories (user_name, data) VALUES (%s, %s)"
                    " ON CONFLICT (user_name) DO UPDATE SET data = EXCLUDED.data",
                    user,
                    Json(memories.model_dump(mode="json")),
                )
        except psycopg.Error as error:
            raise StoreError(f"The database failed: {error}") from error

    def _connect(self) -> psycopg.Connection:
        try:
            connection = psycopg.connect(
                self._url, autocommit=True, connect_timeout=10, tcp_user_timeout=30_000
            )
            connection.execute("SET statement_timeout = '30s'")
            connection.execute("SET timezone = 'UTC'")
            with connection.transaction():
                connection.execute("SELECT pg_advisory_xact_lock(%s)", (SCHEMA_LOCK,))
                connection.execute(SCHEMA)
        except psycopg.Error as error:
            raise StoreError(f"Cannot use the database: {error}") from error
        return connection

    def _execute(self, query: LiteralString, *values: object) -> list[tuple[Any, ...]]:
        try:
            with self._busy:
                cursor = self._connection.execute(query, values)
                return cursor.fetchall() if cursor.description else []
        except psycopg.Error as error:
            raise StoreError(f"The database failed: {error}") from error


class PostgresMemories:
    """Keeps the memories of each user in one row, through the connection of a PostgresStore."""

    def __init__(self, store: PostgresStore) -> None:
        self._store = store

    def read(self, user: str) -> Memories:
        return self._store.read_memories(user)

    def change(self, user: str) -> AbstractContextManager[Memories]:
        return self._store.change_memories(user)


def _chat_uuid(context_id: str) -> UUID:
    try:
        return UUID(context_id)
    except ValueError as error:
        raise StoreError(f"{context_id!r} is not a chat ID.") from error
