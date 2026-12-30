"""Every store must behave the same way, so most tests here run with files and with Postgres."""

from collections.abc import Callable, Generator
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid7

import psycopg
import pytest

from jarvis_harness.events import (
    EVENT_VERSION,
    Event,
    EventStore,
    EventType,
    FileStore,
    StoreError,
)
from jarvis_harness.postgres import PostgresStore

CHAT = str(uuid7())
RUN = str(uuid7())

type OpenStore = Callable[[], EventStore]


def event(seq: int, chat: str = CHAT, run: str = RUN) -> Event:
    return Event(
        version=EVENT_VERSION,
        time=datetime.now(UTC),
        context_id=chat,
        run_id=run,
        seq=seq,
        type=EventType.RUN_STARTED,
        data={
            "input": "two\nlines, ¿sí? 🙂 \x00",
            "b": [1, 2.5, None, True],
            "a": {"z": 1, "y": 2},
        },
    )


@pytest.fixture(params=["files", "postgres"])
def open_store(request: pytest.FixtureRequest, tmp_path: Path) -> Generator[OpenStore]:
    """Return a function that opens the same store again, as another program would."""
    if request.param == "files":
        yield lambda: FileStore(tmp_path)
        return
    url: str = request.getfixturevalue("postgres_url")
    with ExitStack() as stack:
        yield lambda: stack.enter_context(PostgresStore(url))


def test_events_can_be_read_back_in_order(open_store: OpenStore) -> None:
    events = [event(1), event(2), event(1, run=str(uuid7()))]
    other = event(1, chat=str(uuid7()), run=str(uuid7()))
    store = open_store()
    for item in [events[0], other, *events[1:]]:
        store.write(item)

    read = open_store().read(CHAT)

    assert read == events
    assert [e.model_dump_json() for e in read] == [e.model_dump_json() for e in events]
    assert set(open_store().context_ids()) == {CHAT, other.context_id}


def test_only_one_program_can_use_a_chat(open_store: OpenStore) -> None:
    first, second = open_store(), open_store()
    with first.lock(CHAT):
        for store in (first, second):
            with pytest.raises(StoreError, match="Another program"), store.lock(CHAT):
                pass
        with second.lock(str(uuid7())):
            pass
        first.write(event(1))
    with second.lock(CHAT):
        assert len(second.read(CHAT)) == 1


def test_a_lock_ends_when_the_work_fails(open_store: OpenStore) -> None:
    with pytest.raises(RuntimeError), open_store().lock(CHAT):
        raise RuntimeError
    with open_store().lock(CHAT):
        pass


@pytest.mark.parametrize("chat", ["../secret", "", "/etc/passwd", "last"])
def test_a_chat_id_that_is_not_valid_is_refused(open_store: OpenStore, chat: str) -> None:
    with pytest.raises(StoreError, match="not a chat ID"):
        open_store().read(chat)


def test_an_unknown_chat_is_reported(open_store: OpenStore) -> None:
    store = open_store()

    assert store.context_ids() == []
    with pytest.raises(StoreError, match="There is no chat"):
        store.read(CHAT)


# Only files


def test_only_the_owner_can_read_the_files(tmp_path: Path) -> None:
    FileStore(tmp_path / "logs").write(event(1))

    assert (tmp_path / "logs" / f"{CHAT}.jsonl").stat().st_mode & 0o777 == 0o600


def test_half_a_line_from_a_crash_is_ignored_and_then_removed(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    first, second = event(1), event(2)
    store.write(first)
    with (tmp_path / f"{CHAT}.jsonl").open("a") as file:
        file.write('{"version": 2, "ti')

    assert store.read(CHAT) == [first]
    with store.lock(CHAT):
        store.write(second)
    assert store.read(CHAT) == [first, second]


def test_a_damaged_file_is_reported(tmp_path: Path) -> None:
    (tmp_path / f"{CHAT}.jsonl").write_text("not json\n")

    with pytest.raises(StoreError, match="damaged"):
        FileStore(tmp_path).read(CHAT)


# Only Postgres


def test_a_saved_event_cannot_be_changed_or_saved_twice(postgres_url: str) -> None:
    with PostgresStore(postgres_url) as store:
        store.write(event(1))
        with pytest.raises(StoreError, match="duplicate key"):
            store.write(event(1))
    with (
        psycopg.connect(postgres_url) as connection,
        pytest.raises(psycopg.errors.RaiseException, match="cannot be changed"),
    ):
        connection.execute("UPDATE events SET data = '{}'")


def test_a_lost_connection_stops_the_work_and_frees_the_chat(postgres_url: str) -> None:
    with PostgresStore(postgres_url) as store, PostgresStore(postgres_url) as other:
        with pytest.raises(StoreError, match="The database failed"), store.lock(CHAT):
            store.write(event(1))
            with psycopg.connect(postgres_url, autocommit=True) as admin:
                admin.execute(
                    "SELECT pg_terminate_backend(pid, 5000) FROM pg_locks"
                    " WHERE locktype = 'advisory'"
                )
            store.write(event(2))

        with other.lock(CHAT):
            assert len(other.read(CHAT)) == 1
        with store.lock(CHAT):  # It connects again for the next piece of work.
            store.write(event(2))


def test_a_database_that_cannot_be_reached_is_reported(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="Cannot use the database"):
        PostgresStore(f"host={tmp_path} dbname=x password=secret-word")


def test_the_password_is_not_shown(tmp_path: Path) -> None:
    with pytest.raises(StoreError) as caught:
        PostgresStore(f"host={tmp_path} dbname=x password=secret-word")

    assert "secret-word" not in str(caught.value)
