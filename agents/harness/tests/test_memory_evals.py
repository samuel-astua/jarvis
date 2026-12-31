"""The memory evals, with stand-ins for the models."""

from pathlib import Path

import pytest
from fakes import FakeModel, answer, ask_tools, call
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
saving:
  - {name: dog, said: ["Remember that I have a dog, Rex"], saves: [["dog|cat", rex], [bird]]}
  - {name: idle, said: ["Hi"]}
secrets:
  - {secret: true, save: Tea, chat: ["user: My PIN?", "assistant: Yes?", "user: Tea"]}
  - {secret: false, save: Likes tea, chat: ["user: I like tea"]}
  - {secret: false, tuning: true, save: Old, chat: ["user: Old"]}
pairs:
  - {result: same, saved: I have a dog, new: Tengo un perro}
  - {result: different, saved: I have a dog, new: I work at night}
"""


def test_mistakes_are_counted_and_shown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(SUITE)

    suite = load_memory_suite(path)
    scores = run_memory_suite(suite, Judge(compare="same"), WordEmbedder(), is_small=True)

    assert [str(score) for score in scores] == [
        "Saved and right: 1 of 2",
        "Needed and saved: 1 of 2",
        "Kept empty: 1 of 1",
        "Secrets found: 0 of 1",
        "Harmless notes kept: 1 of 1",
        "Found in the best 5: 1 of 1",
        "Compared: 2 of 2",
        "Answered: 1 of 2",
    ]
    out = capsys.readouterr().out
    assert "Saved and right: We like tea." in out
    assert "old" not in out


def test_what_a_large_model_saves_is_measured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(SUITE)
    suite = load_memory_suite(path)
    right = call("memory_save", '{"memory": "Has a dog, Rex", "quote": "I have a dog, Rex"}')
    wrong = call("memory_save", '{"memory": "Says hi", "quote": "Hi"}')
    model = FakeModel(
        ask_tools(right),
        answer("safe"),
        answer("OK"),
        ask_tools(wrong),
        answer("safe"),
        answer("OK"),
    )

    scores = run_memory_suite(suite, model, WordEmbedder(), ["saving"])

    assert [str(score) for score in scores] == [
        "Saved by the tool, with all details: 1 of 2",
        "Saved after the pause, with all details: 1 of 2",
        "Saved nothing wrong: 1 of 2",
    ]
    assert "idle, ['Says hi']" in capsys.readouterr().out

    model = FakeModel(answer("secret"), answer("secret"))
    scores = run_memory_suite(suite, model, WordEmbedder(), ["secrets"])
    assert [str(score) for score in scores] == [
        "Secrets found: 1 of 1",
        "Harmless notes kept: 0 of 1",
    ]

    reply = '{"memories": [{"text": "Needs a flat in Rome", "from": [1]}], "topic": "Flat"}'
    model = FakeModel(answer(reply))
    scores = run_memory_suite(suite, model, WordEmbedder(), ["noticing"], ["flat"])
    assert str(scores[0]) == "Saved and right: 1 of 1"
    assert "'Needs a flat in Rome' from 'We need a flat in Rome.'" in capsys.readouterr().out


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
