"""The memory evals, with stand-ins for the models."""

from pathlib import Path

import pytest
from fakes import FakeModel
from test_memory import WordEmbedder
from test_noticing import Judge

from jarvis_evals.memory import load_memory_suite, run_memory_suite
from jarvis_evals.suite import SuiteError
from jarvis_harness.model import ModelError

EVALS = Path(__file__).parent.parent / "evals"
SUITE = """
chats:
  - name: flat
    said: ["+ We need a flat in Rome.", "- I'm so bored", "- We like tea.", "+ How big is it?"]
  - name: tea
    said: ["- Hi", "- How hot is tea?", "- Thanks"]
  - {name: old, tuning: true, said: ["- We like tea."]}
facts:
  - {fact: I work at night, questions: ["When do I work?"]}
before: [{was: I work by day, now: I work at night}]
answers:
  - {question: "When do I work?", any: [night, noche], all: [ok]}
  - {question: "How?", any: [day, "OK"]}
pairs:
  - {result: same, saved: I have a dog, new: Tengo un perro}
  - {result: different, saved: I have a dog, new: I work at night}
"""


def test_mistakes_are_counted_and_shown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(SUITE)

    scores = run_memory_suite(load_memory_suite(path), Judge(compare="same"), WordEmbedder())

    assert [str(score) for score in scores] == [
        "Saved and right: 1 of 2",
        "Needed and saved: 1 of 2",
        "Kept empty: 1 of 1",
        "Found in the best 5: 1 of 1",
        "Compared: 2 of 2",
        "Answered: 1 of 2",
    ]
    out = capsys.readouterr().out
    assert "Saved and right: We like tea." in out
    assert "old" not in out


def test_problems_are_explained(tmp_path: Path) -> None:
    suite = load_memory_suite(EVALS / "memory.yaml")
    with pytest.raises(SuiteError, match="offline"):
        run_memory_suite(suite, FakeModel(ModelError("offline")), WordEmbedder(), ["comparing"])
    with pytest.raises(SuiteError, match="is not a memory suite"):
        load_memory_suite(EVALS / "basic.yaml")
    with pytest.raises(SuiteError, match="Cannot read"):
        load_memory_suite(tmp_path)


def test_every_line_of_the_shipped_chats_has_a_mark() -> None:
    for chat in load_memory_suite(EVALS / "memory.yaml").chats:
        assert all(text[:2] in ("+ ", "~ ", "- ") for text in chat.said), chat.name
