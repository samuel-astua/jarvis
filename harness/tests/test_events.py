from datetime import UTC, datetime
from pathlib import Path

from jarvis_harness.events import Event, EventType, JsonLinesLog


def test_events_can_be_read_back_from_a_private_file(tmp_path: Path) -> None:
    events = [
        Event(
            time=datetime.now(UTC),
            context_id="c",
            run_id="r",
            seq=seq,
            type=EventType.RUN_STARTED,
            data={"input": "two\nlines, ¿sí?"},
        )
        for seq in (1, 2)
    ]
    log = JsonLinesLog(tmp_path / "logs")
    for event in events:
        log.write(event)

    path = tmp_path / "logs" / "r.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [Event.model_validate_json(line) for line in lines] == events
    assert path.stat().st_mode & 0o777 == 0o600
