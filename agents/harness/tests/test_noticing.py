"""What is noticed in a chat and saved. The model is a stand-in; evals/ uses a real one."""

import json
from collections.abc import Iterator, Sequence
from datetime import timedelta
from pathlib import Path

import pytest
from fakes import FakeModel, answer, call
from test_gateway import note
from test_memory import TODAY, Clock, WordEmbedder

from jarvis_evals.world import World
from jarvis_harness.agent import Agent
from jarvis_harness.cli import DATABASE_VARIABLE, main
from jarvis_harness.context import Context
from jarvis_harness.events import MemoryStore
from jarvis_harness.gateway import Approvals, ToolGateway
from jarvis_harness.memory import MEMORY_SEARCH, Found, MemoryBook, MemoryFiles, MemoryInMemory
from jarvis_harness.messages import AssistantMessage, Message, ToolKind, Usage
from jarvis_harness.model import ModelError, ModelInfo, ModelLimits, ModelResponse
from jarvis_harness.noticing import (
    COMPARE,
    HOW_LONG,
    KIND,
    MOST_SENTENCES,
    SIDE_REMARK,
    TOPIC,
    WHOLE_CHAT,
    Noticer,
    Stopped,
    WholeChatNoticer,
    asked_to_remember,
    possible_facts,
)
from jarvis_harness.reviewing import Reviewer
from jarvis_harness.secret_check import JUDGE, SecretJudge
from jarvis_harness.tools import Tool, ToolRequest
from jarvis_harness.tools import tool as make_tool

FLAT = (
    "Can you help me find a flat?",
    "I'm so bored today",
    "What about noise? We have a dog.",
)


class Judge:
    """A model that answers the questions of the noticer, and "OK" to everything else."""

    def __init__(self, **answers: str) -> None:
        self.info = ModelInfo(name="judge", base_url="http://fake")
        self.answers = {"kind": "A", "side": "side", "topic": "Flat in Rome", "long": "weeks"}
        self.answers |= {"compare": "different", "secret": "safe"} | answers
        self.asked: list[str] = []
        self.tools: set[str] = set()
        self.texts: list[str] = []
        self.is_broken = False
        self.first_tool = "read_page"
        self.server_limits = ModelLimits(context_tokens=16_384, can_think=True)

    def limits(self) -> ModelLimits:
        return self.server_limits

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        max_tokens: int,
        think: bool | None = None,
    ) -> ModelResponse:
        if self.is_broken:
            raise ModelError("offline")
        self.tools |= {tool.name for tool in tools}
        questions = {
            KIND: "kind",
            SIDE_REMARK: "side",
            TOPIC: "topic",
            HOW_LONG: "long",
            COMPARE: "compare",
            WHOLE_CHAT: "whole",
            JUDGE: "secret",
        }
        name = questions.get(messages[0].content, "chat")
        text = self.answers.get(name, "OK")
        if name == "side" and "bored" not in messages[1].content.rpartition("The message:")[2]:
            text = "belongs"
        calls = ()
        if messages[-1].content == "Read the page":
            text, calls = "", (call(self.first_tool),)
        self.asked.append(name)
        self.texts.append(messages[-1].content)
        return ModelResponse(
            message=AssistantMessage(content=text, tool_calls=calls),
            finish_reason="tool_calls" if calls else "stop",
            usage=Usage(input_tokens=10, output_tokens=5),
        )


class Setup:
    def __init__(self, **answers: str) -> None:
        self.model, self.store, self.clock = Judge(**answers), MemoryStore(), Clock()
        self.book = MemoryBook(MemoryInMemory(), "owner", WordEmbedder(), self.clock)
        self.untrusted: list[str] = []
        self.wanted = True
        noticer = Noticer(self.model, lambda: self.wanted)
        judge = SecretJudge(self.model)
        self.reviewer = Reviewer(self.book, noticer, self.store, self.untrusted.__contains__, judge)
        self.agent = Agent(self.model, self.store, system_prompt="Be brief.", memory=self.book)

    def chat(self, *said: str, context: Context | None = None) -> Context:
        context = context or self.agent.new_context()
        for text in said:
            self.reviewer.before_request(text, context)
            self.agent.run(text, context)
            self.reviewer.mark(context)
        return context

    @property
    def texts(self) -> list[str]:
        return [memory.text for memory in self.book.active()]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Remember that I'm allergic to shellfish.", "I'm allergic to shellfish."),
        ("please remember my sister is Eva", "my sister is Eva"),
        ("Recuerda que soy alérgica al marisco", "soy alérgica al marisco"),
        ("Não te esqueças de que vivo no Porto", "vivo no Porto"),
        ("Remember the Alamo", None),
        ("Do you remember that I like tea?", None),
        ("Remember that I like tea?", None),
        ("I remember that day", None),
        ("Remind me to call Ana", None),
    ],
)
def test_the_words_that_ask_to_remember(text: str, expected: str | None) -> None:
    assert asked_to_remember(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I want to learn the piano. It is sunny.", ["I want to learn the piano."]),
        ("How do I boil an egg?", []),
        ("Remember that I like tea. We move soon.", []),
        ("What can we cook in my new kitchen?", ["What can we cook in my new kitchen?"]),
        ("Translate: my dog is ill", []),
        ('He said "I am the king"', []),
        ("If I were rich, I would buy my boat", []),
        ("My wifi password is girasol. We move in May.", []),
        ("Write me my shopping list", []),
        ("I " + "very " * 100 + "agree", []),
        ("Vamos a mudarnos a Lisboa. ¿Qué barrio es tranquilo?", ["Vamos a mudarnos a Lisboa."]),
    ],
)
def test_only_some_sentences_can_be_facts(text: str, expected: list[str]) -> None:
    assert possible_facts(text) == expected


def test_what_matters_in_a_chat_is_saved_in_the_words_of_the_user() -> None:
    setup = Setup()
    setup.chat(*FLAT)

    news = setup.reviewer.review()

    assert setup.texts == ["We have a dog."]  # The message with the remark is left out.
    assert news == ["Remembered (Flat in Rome): We have a dog.  (/forget 1)"]
    memory = setup.book.active()[0]
    assert (memory.asked, memory.topic) == (False, "Flat in Rome")
    assert memory.check_on is not None
    assert (memory.check_on - TODAY).days == 14
    assert not setup.reviewer.has_work


def test_what_may_be_a_secret_is_not_noticed() -> None:
    setup = Setup(secret="secret")  # noqa: S106
    setup.chat(*FLAT)

    assert setup.reviewer.review() == []
    assert setup.texts == []
    assert "The note: We have a dog." in setup.model.texts[-1]


@pytest.mark.parametrize("said", [FLAT[1:], ("Hi", "How do I boil an egg?", "And two?")])
def test_the_model_is_not_asked_without_a_reason(said: Sequence[str]) -> None:
    setup = Setup()
    setup.chat(*said)
    setup.model.asked.clear()

    assert setup.reviewer.review() == []
    assert setup.model.asked == []


def test_nothing_is_saved_if_the_user_does_not_work_on_something() -> None:
    setup = Setup(kind="B")
    context = setup.chat(*FLAT)
    assert setup.reviewer.review() == []

    # Later it becomes important, and then what was said before counts too.
    setup.model.answers["kind"] = "A"
    setup.chat("And we need two rooms, is that expensive?", context=context)
    setup.reviewer.review()

    assert "We have a dog." in setup.texts


@pytest.mark.parametrize("unclear", ["", "Maybe", "The answer is A or B"])
def test_an_unclear_answer_saves_nothing(unclear: str) -> None:
    setup = Setup(kind=unclear)
    setup.chat(*FLAT)

    assert setup.reviewer.review() == []


@pytest.mark.parametrize("unclear", ["", "The user mentions:\n- a flat", "They " * 9])
def test_an_explanation_is_not_a_topic(unclear: str) -> None:
    setup = Setup(topic=unclear)
    setup.chat(*FLAT)
    setup.reviewer.review()

    assert [memory.topic for memory in setup.book.active()] == [""]
    assert "We have a dog." in setup.model.texts  # Used to ask how long it takes.


def test_one_chat_cannot_fill_the_memory() -> None:
    setup = Setup()
    setup.chat("Hi", "Hi", " ".join(f"We need {n} rooms." for n in range(9)))

    assert len(setup.reviewer.review()) == MOST_SENTENCES


def test_a_long_chat_is_shortened_to_what_the_model_can_read() -> None:
    model = Judge()
    model.server_limits = ModelLimits(context_tokens=4000)
    said = [f"We need room {n}. " + "And more. " * 200 for n in range(40)]

    found = Noticer(model).notice(said)

    assert found is not None
    assert len(model.texts[0].encode()) < 8000
    assert "We need room 39." in model.texts[0]


def test_a_very_short_chat_is_never_searched() -> None:
    model = Judge()

    assert Noticer(model).notice(["We need a flat.", "We have a dog."]) is None
    assert model.asked == []


def test_the_same_sentence_is_saved_once() -> None:
    setup = Setup()
    setup.chat(*FLAT)
    setup.chat(*FLAT)

    setup.reviewer.review()

    assert setup.texts == ["We have a dog."]


def test_what_was_seen_is_not_saved_again() -> None:
    setup = Setup()
    context = setup.chat(*FLAT)
    setup.reviewer.review()
    setup.book.undo()
    assert setup.texts == []

    setup.chat("Thanks!", context=context)

    assert setup.reviewer.review() == []
    assert setup.texts == []


def test_a_review_that_stops_is_done_the_next_time() -> None:
    setup = Setup()
    setup.chat(*FLAT)
    setup.wanted = False
    assert setup.reviewer.review() == []
    setup.wanted, setup.model.is_broken = True, True
    assert setup.reviewer.review() == []
    assert setup.reviewer.has_work

    # As after a crash: another reviewer, with the same files.
    setup.model.is_broken = False
    other = Reviewer(
        setup.book, Noticer(setup.model), setup.store, lambda _: False, SecretJudge(setup.model)
    )
    assert len(other.review()) == 1


def test_the_noticer_stops_before_the_next_question() -> None:
    model = Judge()
    with pytest.raises(Stopped):
        Noticer(model, lambda: len(model.asked) < 1).notice(FLAT)

    assert model.asked == ["kind"]


@make_tool
def read_page() -> str:
    """Read a web page."""
    return "We have a boat."


@pytest.mark.parametrize("is_untrusted", [True, False])
def test_a_chat_with_text_of_others_saves_only_what_the_user_asks(is_untrusted: bool) -> None:
    setup = Setup()
    setup.agent = Agent(setup.model, setup.store, system_prompt="Be brief.", tools=[read_page])
    context = setup.chat("Read the page")
    setup.untrusted += [context.id] if is_untrusted else []
    setup.chat(*FLAT, "Remember that I like tea", context=context)

    setup.reviewer.review()

    assert ("We have a dog." in setup.texts) == (not is_untrusted)
    assert "I like tea" in setup.texts
    assert not any("boat" in text for text in setup.texts)


@pytest.mark.parametrize("kind", ["memory", "outside"])
def test_only_the_label_says_that_a_result_is_not_text_of_others(kind: ToolKind) -> None:
    setup = Setup()
    search = make_tool(lambda: "We have a boat.", name=MEMORY_SEARCH, description="S", kind=kind)
    own, others = ([search], []) if kind == "memory" else ([], [search])
    setup.agent = Agent(
        setup.model, setup.store, system_prompt="Be brief.", tools=others, memory_tools=own
    )
    setup.model.first_tool = MEMORY_SEARCH
    context = setup.chat("Read the page", *FLAT)
    setup.untrusted.append(context.id)

    setup.reviewer.review()

    assert ("We have a dog." in setup.texts) == (kind == "memory")


LARGE = [
    "We're moving to Oslo. How do we start?",
    "Is it cold there?",
    "Mi PIN es 4471. We pay 900.",
    'Translate "I am a king"',
    "We have two cats.",
]


def written(*items: tuple[str, list[int]], **more: object) -> str:
    memories = [{"text": text, "from": numbers} for text, numbers in items]
    return json.dumps({"memories": memories} | more)


@pytest.mark.parametrize(
    ("reply", "saved", "days"),
    [
        (
            written(("Moves to Oslo", [1]), ("Has two cats", [4]), topic="Oslo", days=90),
            [("Moves to Oslo", "We're moving to Oslo."), ("Has two cats", "We have two cats.")],
            90,
        ),
        (
            f"Sure:\n```json\n{written(('Moves with two cats', [4, 99, 0, 1]), days=9999)}\n```",
            [("Moves with two cats", "We're moving to Oslo.\nWe have two cats.")],
            180,
        ),
        (written(("Is a king", []), ("Is a king", [99]), (" ", [1]), ("x" * 301, [1])), None, 0),
        (written(("The PIN is 4471", [1])), None, 0),
        (written(), None, 0),
        ('{"memories": "all of them"}', None, 0),
        ('{"memories": [{"text": "Has two cats"}]}', None, 0),
        ("We have two cats.", None, 0),
        ("} {", None, 0),
        ("", None, 0),
    ],
)
def test_a_large_model_writes_memories_from_the_whole_chat(
    reply: str, saved: list[tuple[str, str]] | None, days: int
) -> None:
    model = Judge(whole=reply)

    noticed = WholeChatNoticer(model, today=Clock()).notice(
        LARGE, saved=[Found(text="Pays 900", source="")]
    )

    assert model.asked == ["whole"]
    assert "Today is 2026-12-30." in model.texts[0]
    assert "Already saved:\n- Pays 900\n" in model.texts[0]
    listed = model.texts[0].partition("Sentences:\n")[2]
    assert listed.split("\n") == [
        "1. We're moving to Oslo.",
        "2. How do we start?",
        "3. Is it cold there?",
        "4. We have two cats.",
    ]
    assert ([(f.text, f.source) for f in noticed.found] if noticed else None) == saved
    assert (noticed.days if noticed else 0) == days


def test_a_large_model_cannot_fill_the_memory() -> None:
    model = Judge(whole=written(*[(f"Needs {n} rooms", [n]) for n in range(1, 10)]))

    noticed = WholeChatNoticer(model).notice([f"We need {n} rooms." for n in range(9)])

    assert noticed is not None
    assert len(noticed.found) == MOST_SENTENCES


def test_a_large_model_only_writes_about_new_messages() -> None:
    model = Judge(whole=written(("Has two cats", [1]), topic="My password is x"))

    noticed = WholeChatNoticer(model).notice(LARGE, seen=4)

    assert noticed is not None
    assert [f.source for f in noticed.found] == ["We have two cats."]
    assert noticed.topic == ""
    assert "We're moving to Oslo" in model.texts[0]
    assert WholeChatNoticer(model).notice(LARGE[:1]) is None


def test_a_saved_memory_is_replaced_or_known_already() -> None:
    setup = Setup(compare="replaces")
    setup.chat("Remember that I work in Rome")
    setup.reviewer.review()
    setup.chat("Remember that I work in Oslo")

    assert setup.reviewer.review() == ["Memory 2 replaces 1: I work in Rome  (/undo)"]
    assert setup.texts == ["I work in Oslo"]

    setup.model.answers["compare"] = "same"
    setup.chat("Recuerda que trabajo en Oslo")
    assert setup.reviewer.review() == ["I already knew this, as memory 2: I work in Oslo"]
    assert setup.texts == ["I work in Oslo"]


def test_undo_covers_everything_from_one_search_and_nothing_older() -> None:
    setup = Setup()
    setup.chat(*FLAT)
    setup.reviewer.review()
    setup.chat(*FLAT[:2], "We want to sail to Greece.")
    setup.chat(*FLAT[:2], "We learn to bake bread.")
    setup.reviewer.review()
    assert len(setup.texts) == 3
    setup.model.answers["kind"] = "B"
    setup.chat(*FLAT)
    setup.reviewer.review()  # Changes nothing, so what came before can still be undone.

    setup.book.undo()

    assert setup.texts == ["We have a dog."]


def test_different_subjects_are_not_compared() -> None:
    setup = Setup(compare="replaces")
    setup.chat("Remember that I work in Rome", "Remember that I have a dog")

    setup.reviewer.review()

    assert "compare" not in setup.model.asked
    assert len(setup.texts) == 2


@pytest.mark.parametrize("unclear", ["", "same or different"])
def test_an_unclear_comparison_changes_nothing(unclear: str) -> None:
    setup = Setup(compare=unclear)
    setup.chat("Remember that I work in Rome", "Remember that I work in Oslo")

    assert setup.reviewer.review() == []
    assert len(setup.texts) == 2


@pytest.mark.parametrize(
    ("said", "shown", "is_used"),
    [
        ("Yes.", "OK.", True),
        ("sí", "OK.", True),
        ("não", "OK, I no longer use it.", False),
        ("until 1 June", "OK, until 2027-06-01.", True),
        ("maybe", None, False),
    ],
)
def test_is_this_still_true(said: str, shown: str | None, is_used: bool) -> None:
    setup = Setup()
    setup.chat(*FLAT)
    setup.reviewer.review()
    setup.clock.today = TODAY + timedelta(days=20)
    [memory] = setup.book.to_check()

    assert setup.reviewer.check(memory, said) == shown
    assert bool(setup.book.active()) == is_used


class Terminal:
    """What the user types. None is a pause."""

    def __init__(self, *lines: str | None) -> None:
        self._lines: Iterator[str | None] = iter(lines)
        self._next: str | None = None

    def input(self, _: str = "") -> str:
        line = self._next if self._next is not None else next(self._lines, None)
        self._next = None
        if line is None:
            raise EOFError
        return line

    def select(self, read: list[object], _: object, __: object, seconds: float) -> list[object]:
        if seconds == 0:
            return [[]]
        self._next = next(self._lines, "\x04")
        if self._next == "\x04":
            self._next = None
            return [read]
        return [read if self._next is not None else []]


def in_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: Judge,
    *lines: str | None,
    options: Sequence[str] = ("--small-model",),
) -> None:
    terminal = Terminal(*lines)
    monkeypatch.delenv(DATABASE_VARIABLE, raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", terminal.input)
    monkeypatch.setattr("jarvis_harness.cli.select.select", terminal.select)
    assert main(["--logs", str(tmp_path), "--keys", str(tmp_path / "none"), *options], model) == 0


def test_the_terminal_saves_in_a_pause_and_uses_it_in_another_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Judge()
    in_terminal(monkeypatch, tmp_path, model, *FLAT, None, "/undo", "/memories")
    out = capsys.readouterr().out
    assert "Remembered (Flat in Rome): We have a dog." in out
    assert "Undone: 1 saved" in out
    assert "I have no memories." in out

    in_terminal(monkeypatch, tmp_path, model, *FLAT)  # Now it is saved on leaving.
    assert "Remembered" in capsys.readouterr().out

    in_terminal(monkeypatch, tmp_path, model, "Hello")
    assert model.asked[-1] == "chat"
    assert model.texts[-1] == "Hello"


@pytest.mark.parametrize("options", [["--small-model"], []])
def test_text_from_a_pipe_is_not_remembered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
) -> None:
    model = Judge()
    terminal = Terminal(*FLAT, "Remember that I like tea")
    monkeypatch.delenv(DATABASE_VARIABLE, raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("builtins.input", terminal.input)

    assert main(["--logs", str(tmp_path), "--keys", str(tmp_path / "none"), *options], model) == 0

    assert set(model.asked) == {"chat"}
    assert "memory_save" not in model.tools
    assert "Remembered" not in capsys.readouterr().out


def test_a_large_model_is_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Judge(whole=written(("Has a dog", [4]), topic="Flat"))

    in_terminal(monkeypatch, tmp_path, model, *FLAT, None, "/memories 1", options=[])

    out = capsys.readouterr().out
    assert "Remembered (Flat): Has a dog  (/forget 1)" in out
    assert 'You said: "We have a dog."' in out
    assert "kind" not in model.asked


@pytest.mark.parametrize("is_small", [True, False])
def test_the_options_reach_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_small: bool
) -> None:
    asked: list[tuple[str, str]] = []

    class Embedder(WordEmbedder):
        def __init__(self, url: str, name: str) -> None:
            super().__init__(name)
            asked.append((url, name))

    monkeypatch.delenv(DATABASE_VARIABLE, raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("jarvis_harness.cli.ApiEmbedder", Embedder)
    model = FakeModel(answer("OK"))

    def make_model(info: ModelInfo, *, key: str) -> FakeModel:
        return model

    monkeypatch.setattr("jarvis_harness.cli.ChatCompletionsModel", make_model)
    book = MemoryBook(MemoryFiles(tmp_path / "memory"), "owner")
    book.remember("I live in Rome")
    book.remember("I live in Oslo")
    book.replace(1, 2)
    urls = ["--url", "http://a", "--model", "x", "--embedding-model", "m"]
    options = ["--logs", str(tmp_path), "--keys", str(tmp_path / "none"), *urls]

    main(["Hi", *options, *(["--small-model"] if is_small else [])])

    # The embeddings stay on this computer.
    assert asked == [("http://127.0.0.1:11434/v1", "m")]
    assert model.tools == [() if is_small else ("memory_search", "memory_save")]


def test_memory_can_be_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(DATABASE_VARIABLE, raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    logs = ["--logs", str(tmp_path), "--keys", str(tmp_path / "none")]
    model = FakeModel(answer("safe"), answer("OK"))
    main(["Remember that I like tea", "--small-model", *logs], model)
    assert "Remembered: I like tea" in capsys.readouterr().err

    model = FakeModel(answer("OK"))
    main(["Remember that I like jazz", "--no-memory", *logs], model)

    assert "Remembered" not in capsys.readouterr().err
    assert model.tools == [()]
    assert not any("tea" in message.content for message in model.requests[0])


def test_the_gateway_knows_which_chats_are_untrusted(world: World) -> None:
    owner = Approvals(world.url, world.keys, "owner")
    note(world).write_text("Milk")
    tools = ToolGateway(world.url, world.keys, "owner")
    request = ToolRequest(id="r", chat_id="a")
    assert tools.call("notes_read_note", {"name": note(world).name}, request) == "Milk"

    assert not owner.is_untrusted("a")
    assert Approvals(world.url, world.keys, "guest").is_untrusted("a")  # Not their chat.
    assert Approvals("http://127.0.0.1:9", world.keys).is_untrusted("a")
