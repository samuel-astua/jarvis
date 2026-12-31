"""Saving, finding and changing memories."""

import os
import threading
from collections.abc import Iterator, Sequence
from datetime import date, timedelta
from pathlib import Path

import pytest
from fakes import FakeModel, answer, ask_tools, call

from jarvis_harness.agent import Agent
from jarvis_harness.commands import run_command
from jarvis_harness.dates import find_end, find_last_date
from jarvis_harness.embeddings import Vector
from jarvis_harness.events import EventType, StoreError
from jarvis_harness.events import MemoryStore as MemoryEvents
from jarvis_harness.gateway import Approvals
from jarvis_harness.memory import (
    MORE,
    MOST_FOUND,
    USED_KEYWORDS,
    Found,
    Memories,
    MemoryBook,
    MemoryFiles,
    MemoryInMemory,
    MemoryProblem,
    MemoryStore,
    Recalled,
)
from jarvis_harness.memory_tools import make_search
from jarvis_harness.model import ModelError, ModelLimits, ModelResponse
from jarvis_harness.postgres import PostgresMemories, PostgresStore
from jarvis_harness.tools import Tool, Toolbox, ToolsUnavailableError, tool

TODAY = date(2026, 12, 30)  # A Wednesday.


class Clock:
    def __init__(self) -> None:
        self.today = TODAY

    def __call__(self) -> date:
        return self.today


class WordEmbedder:
    """Texts are similar when they share one of these subjects, whatever their language is."""

    SUBJECTS = (("allerg", "alergi", "eat", "comer"), ("dog", "perro"), ("work", "trabaj"))

    def __init__(self, name: str = "words") -> None:
        self.name = name
        self.embedded: list[str] = []
        self.is_broken = False

    def embed_query(self, text: str) -> Vector:
        if self.is_broken:
            raise ModelError("offline")
        found = [float(any(w in text.lower() for w in words)) for words in self.SUBJECTS]
        return Vector([*found, 0.1])

    def embed_texts(self, texts: Sequence[str]) -> list[Vector]:
        self.embedded += texts
        return [self.embed_query(text) for text in texts]


def make_book(embedder: WordEmbedder | None = None, clock: Clock | None = None) -> MemoryBook:
    return MemoryBook(MemoryInMemory(), "owner", embedder, clock or Clock())


def found(*texts: str) -> list[Found]:
    return [Found(text=text) for text in texts]


@pytest.fixture(params=["files", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[MemoryStore]:
    if request.param == "files":
        yield MemoryFiles(tmp_path / "memory")
        return
    with PostgresStore(request.getfixturevalue("postgres_url")) as events:
        yield PostgresMemories(events)


@pytest.fixture
def owner(tmp_path: Path) -> Approvals:
    return Approvals("http://unused", tmp_path)


def test_memories_are_kept_for_each_user(store: MemoryStore) -> None:
    ana, ben = MemoryBook(store, "ana"), MemoryBook(store, "ben")
    saved = ana.remember("I'm left-handed \N{WAVING HAND SIGN}\nand tall")

    assert MemoryBook(store, "ana").active() == [saved]
    assert ben.active() == []
    with pytest.raises(MemoryProblem, match="no memory 1"):
        ben.forget(1)
    assert ana.active() == [saved]


def test_a_change_that_fails_saves_nothing(store: MemoryStore) -> None:
    book = MemoryBook(store, "ana")
    book.remember("I like tea")

    with pytest.raises(RuntimeError), store.change("ana") as memories:
        memories.items.clear()
        raise RuntimeError

    assert [m.text for m in book.active()] == ["I like tea"]


def test_two_programs_can_save_at_the_same_time(tmp_path: Path) -> None:
    def save(name: str) -> None:
        book = MemoryBook(MemoryFiles(tmp_path), "ana")
        for number in range(20):
            book.remember(f"I am {name}{number}")

    threads = [threading.Thread(target=save, args=(name,)) for name in "abc"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(MemoryBook(MemoryFiles(tmp_path), "ana").active()) == 60


def test_only_the_owner_can_read_the_files(tmp_path: Path) -> None:
    MemoryBook(MemoryFiles(tmp_path / "m"), "ana").remember("I like tea")

    for path in (tmp_path / "m").iterdir():
        assert os.stat(path).st_mode & 0o077 == 0


@pytest.mark.parametrize("user", ["../ana", "", "Ana", "a/b"])
def test_a_user_name_is_never_a_path(tmp_path: Path, user: str) -> None:
    with pytest.raises(StoreError, match="not a user name"):
        MemoryFiles(tmp_path).read(user)


def test_a_damaged_file_is_not_overwritten(tmp_path: Path) -> None:
    (tmp_path / "ana.json").write_text("{")

    with pytest.raises(StoreError, match="cannot be read"):
        MemoryBook(MemoryFiles(tmp_path), "ana").remember("I like tea")

    assert (tmp_path / "ana.json").read_text() == "{"


@pytest.mark.parametrize(
    "text",
    [
        "My PIN is 4471",
        "Mi contraseña es girasol",
        "A minha senha é girassol",
        "My card is 4111 1111 1111 1111",
        "My IBAN: DE12 3456",
        "La clave del wifi es girasol",
    ],
)
def test_secrets_are_never_saved(text: str) -> None:
    book = make_book()

    with pytest.raises(MemoryProblem, match="I do not save passwords"):
        book.remember(text)
    book.remember("Mis padres iban a Bilbao")
    with pytest.raises(MemoryProblem, match="I do not save passwords"):
        book.correct(1, text)

    assert [m.text for m in book.active()] == ["Mis padres iban a Bilbao"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I'm in a cast until 10 February", date(2027, 2, 10)),
        ("I'm away until February 10th", date(2027, 2, 10)),
        ("until 31 December 2027", date(2027, 12, 31)),
        ("My mother stays until Sunday", date(2027, 1, 3)),
        ("No alcohol until March", date(2027, 3, 31)),
        ("Estamos de obras hasta el 15 de enero", date(2027, 1, 15)),
        ("Estoy fuera hasta el domingo", date(2027, 1, 3)),
        ("Vou estar no Porto até 6 de janeiro", date(2027, 1, 6)),
        ("Estou fora até ao dia 1º de março", date(2027, 3, 1)),
        ("The exam is on 20 May", None),
        ("until I find a flat", None),
        ("until 31 February", None),
        ("I was there until 3 May 2020", None),
    ],
)
def test_the_end_is_read_from_the_words(text: str, expected: date | None) -> None:
    assert find_end(text, TODAY) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We move in March", date(2027, 3, 31)),
        ("The exam is on 20 May", date(2027, 5, 20)),
        ("Nos mudamos en marzo", date(2027, 3, 31)),
        ("From 2 May to 9 May", date(2027, 5, 9)),
        ("I may march with you", None),
        ("I was born on 22 March 1990", None),
    ],
)
def test_a_date_in_the_text_is_found(text: str, expected: date | None) -> None:
    assert find_last_date(text, TODAY) == expected


def test_a_memory_is_still_used_after_its_last_day() -> None:
    clock = Clock()
    book = make_book(clock=clock)
    book.remember("I'm in a cast until 10 February")

    clock.today = date(2027, 2, 10)
    assert "true until 2027-02-10" in book.recall("weekend", 1000).text
    assert "was true" not in book.recall("weekend", 1000).text
    clock.today = date(2027, 2, 11)
    assert "cast" in book.recall("weekend", 1000).text
    assert "was true until 2027-02-10" in book.recall("weekend", 1000).text
    assert not book.to_check()


def test_a_noticed_memory_is_not_used_until_the_user_says_it_is_still_true() -> None:
    clock = Clock()
    book = make_book(clock=clock)
    book.notice(found("We are looking for a flat"), "flat", "chat", 14)

    clock.today += timedelta(days=13)
    assert book.active()
    clock.today += timedelta(days=1)
    assert not book.active()
    assert [m.id for m in book.to_check()] == [1]

    book.still_true(1)
    clock.today += timedelta(days=27)
    assert book.active()  # It waits twice as long.
    clock.today += timedelta(days=1)
    book.still_true(1, date(2027, 6, 1))
    clock.today = date(2027, 6, 1)
    assert book.active()
    clock.today = date(2027, 6, 2)
    assert book.active()
    assert not book.to_check()


def test_what_the_user_says_is_over_is_not_used_but_stays_in_the_history() -> None:
    clock = Clock()
    book = make_book(clock=clock)
    book.notice(found("We are looking for a flat"), "flat", "chat", 14)
    clock.today += timedelta(days=14)

    book.no_longer_true(1)

    assert not book.to_check()
    assert not book.active()
    assert len(book.read().items) == 1
    book.correct(1, "We found a flat")
    assert book.active()


@pytest.mark.parametrize("text", ["We move to Lisbon in March", "I'm in a cast until 10 February"])
def test_a_memory_with_a_date_is_kept_without_a_question(text: str) -> None:
    clock = Clock()
    book = make_book(clock=clock)
    book.notice(found(text), "move", "chat", 14)

    clock.today += timedelta(days=4000)

    assert book.active()
    assert not book.to_check()


def test_the_model_is_told_when_a_date_has_passed() -> None:
    clock = Clock()
    book = make_book(clock=clock)
    book.remember("We move to Lisbon in March")

    clock.today = date(2027, 3, 31)
    assert "passed" not in book.recall("move", 1000).text
    clock.today = date(2027, 4, 1)
    assert "2027-03-31 has passed" in book.recall("move", 1000).text
    book.correct(1, "We live in Lisbon")
    assert "passed" not in book.recall("move", 1000).text


def test_what_the_user_asked_for_has_no_end_without_a_date() -> None:
    clock = Clock()
    book = make_book(clock=clock)
    book.remember("I'm allergic to shellfish")

    clock.today += timedelta(days=4000)

    assert book.active()


def test_all_memories_go_to_the_model_if_they_fit() -> None:
    embedder = WordEmbedder()
    book = make_book(embedder)
    book.remember("I have a dog")
    book.remember("I like tea")

    recalled = book.recall("What is the capital of Peru?", 2000)

    assert recalled.ids == (1, 2)
    assert "Today is 2026-12-30" in recalled.text
    assert "- I have a dog (" in recalled.text
    assert embedder.embedded == []


def fill(book: MemoryBook, number: int = 30) -> None:
    for n in range(number):
        book.remember(f"My cousin number {n} lives in town {n}")


def test_the_best_memories_are_chosen_if_not_all_fit() -> None:
    embedder = WordEmbedder()
    book = make_book(embedder)
    book.remember("Soy alérgica al marisco")
    book.remember("I work at night")
    fill(book)
    book.set_always(32, on=True)

    recalled = book.recall("What can I eat?", 600)

    assert recalled.ids[0] == 1
    assert recalled.ids[-1] == 32
    assert 2 < len(recalled.ids) < 20
    assert len(recalled.text.encode()) <= 600
    assert recalled.notice == ""


def test_vectors_are_saved_and_made_again_for_another_model() -> None:
    store, first, second = MemoryInMemory(), WordEmbedder("first"), WordEmbedder("second")
    book = MemoryBook(store, "ana", first)
    fill(book)
    book.recall("town", 500)
    book.recall("town", 500)
    assert len(first.embedded) == 30

    MemoryBook(store, "ana", second).recall("town", 500)
    book = MemoryBook(store, "ana", second)
    book.correct(1, "I have a dog")
    assert book.recall("perro", 500).ids[0] == 1

    assert len(second.embedded) == 31


def test_a_text_that_changes_meanwhile_keeps_no_wrong_vector() -> None:
    class Slow(WordEmbedder):
        def embed_texts(self, texts: Sequence[str]) -> list[Vector]:
            if not self.embedded:
                other.correct(30, "I have a dog")
            return super().embed_texts(texts)

    store = MemoryInMemory()
    book, other = MemoryBook(store, "ana", Slow()), MemoryBook(store, "ana")
    fill(book)
    book.recall("town", 500)

    assert book.most_similar("perro", book.active())[0][0].id == 30


def test_keywords_are_used_without_the_embedding_model() -> None:
    embedder = WordEmbedder()
    book = make_book(embedder)
    fill(book)
    book.remember("Mañana y siempre: soy alérgica al marisco")
    embedder.is_broken = True

    recalled = book.recall("¿Tiene MARISCO?", 600)

    assert recalled.ids == (31,)
    assert recalled.notice == USED_KEYWORDS


def test_forgetting_deletes_also_what_was_replaced() -> None:
    book = make_book()
    book.remember("I live in Rome")
    book.remember("I live in Oslo")
    book.replace(1, 2)
    assert [m.id for m in book.active()] == [2]

    book.forget(2)

    assert book.read().items == {}
    assert book.remember("I like tea").id == 3


def test_undo_takes_back_only_what_the_agent_did_last() -> None:
    book = make_book()
    book.remember("I live in Rome")
    book.notice(found("We move to Oslo", "We pay 900"), "move", "chat", 60)
    book.replace(1, 2)

    last = book.undo()

    assert (last.saved, last.replaced) == ([2, 3], [1])
    assert [m.text for m in book.active()] == ["I live in Rome"]
    assert book.undo().saved == []
    assert len(book.active()) == 1


def test_commands(owner: Approvals, monkeypatch: pytest.MonkeyPatch) -> None:
    book = make_book()
    assert "Only a real terminal" in str(run_command("/remember I like tea", owner, memory=book))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    def run(text: str) -> str:
        return str(run_command(text, owner, memory=book))

    assert run("/memories") == "I have no memories."
    assert run("/remember") == run("/forget x") == run("/undo now")
    assert run("/remember I'm in a cast until 10 February").startswith(
        "Remembered until 2027-02-10: I'm in a cast"
    )
    book.notice(found("We move to Lisbon in March"), "Move to Lisbon", "chat", 60)
    listed = run("/memories")
    assert "Without a topic\n    1  I'm in a cast" in listed
    assert "Move to Lisbon\n    2  We move" in listed
    assert "2027-" not in listed.split("We move")[1]
    assert "In every chat" in run("/always 1")
    assert "always" in run("/memories")
    assert "Only when it fits" in run("/always 1 off")
    assert "I'm fine" in run("/correct 1 I'm fine")
    assert "until" not in run("/memories").split("\n")[1]
    assert "Remembered" in run("/correct 2 We move to Porto")
    assert run("/undo") == "There is nothing to undo."  # The user chose these words.
    book.start_change()
    book.notice(found("We need boxes"), "Move", "chat", 60)
    assert run("/undo") == "Undone: 1 saved, 0 replaced."
    assert run("/undo") == "There is nothing to undo."
    assert run("/forget 1") == "Forgotten: I'm fine"
    assert "no memory 1" in run("/forget 1")
    assert "I do not save passwords" in run("/remember my password is x")
    assert run_command("/memories", owner) == "Memory is off."


def test_memories_that_are_no_longer_true_are_only_in_the_full_list(owner: Approvals) -> None:
    clock = Clock()
    book = make_book(clock=clock)
    book.remember("I'm in a cast until 10 February")
    clock.today = date(2027, 3, 1)
    assert "until 2027-02-10" in str(run_command("/memories", owner, memory=book))
    book.no_longer_true(1)

    assert "1 older ones: /memories all" in str(run_command("/memories", owner, memory=book))
    assert "no longer true" in str(run_command("/memories all", owner, memory=book))


def test_the_model_gets_memories_next_to_the_request_and_no_event_has_their_text() -> None:
    model, events = FakeModel(answer("Hi"), answer("No shrimps")), MemoryEvents()
    book = make_book()
    agent = Agent(model, events, system_prompt="Be brief.", memory=book)
    context = agent.new_context()
    agent.run("Hello", context)
    book.remember("I'm allergic to shellfish")

    agent.run("Plan a dinner", context)

    assert len(model.requests[0]) == 2
    sent = [m.content for m in model.requests[1]]
    assert sent[:3] == ["Be brief.", "Hello", "Hi"]
    assert "allergic to shellfish" in sent[3]
    assert sent[4] == "Plan a dinner"
    assert not any("shellfish" in e.model_dump_json() for e in events.events)
    asked = [e for e in events.events if e.type is EventType.MODEL_REQUESTED]
    assert "memories" not in asked[0].data
    assert asked[1].data["memories"] == [1]
    assert "shellfish" not in " ".join(m.content for m in context.messages)


def test_memories_are_searched_once_for_each_request_with_the_message_before_it() -> None:
    searched: list[str] = []

    class Spy:
        def recall(self, query: str, most_bytes: int) -> Recalled:
            searched.append(query)
            return Recalled(ids=(1,), text="[About the user]", notice="Slowly.")

    ping = tool(lambda: "pong", name="ping", description="Ping")
    model = FakeModel(answer("a"), answer("b"), ask_tools(call("ping")), answer("c"))
    agent = Agent(model, MemoryEvents(), system_prompt="Be brief.", tools=[ping], memory=Spy())
    context = agent.new_context()
    for text in ("one", "two", "three"):
        response = agent.run(text, context)

    assert searched == ["one", "one\ntwo", "two\nthree"]
    assert response.notice == "Slowly."
    assert model.requests[3][5].content == "[About the user]"  # Still before the request.


def test_the_search_finds_what_was_left_out_and_what_was_true_before() -> None:
    clock = Clock()
    book = make_book(WordEmbedder(), clock)
    fill(book)
    book.remember("I work in Rome")
    book.remember("I work in Oslo")
    book.replace(31, 32)
    book.notice(found("We work on a boat"), "boat", "chat", 14)
    clock.today += timedelta(days=14)

    lines = book.search("trabajo").split("\n")

    assert lines[0] == f"- I work in Rome ({book.read().items[31].day}, no longer true)"
    assert "I work in Oslo" in lines[1]
    assert len(lines) == MOST_FOUND
    assert not any("boat" in line for line in lines)  # The user must first say if it is true.
    assert not any(memory.vector for memory in book.read().items.values())


def test_the_search_works_with_keywords_and_can_find_nothing() -> None:
    book = make_book()
    book.remember("I have a dog")
    book.remember("I like tea")
    book.set_always(2, on=True)

    assert "dog" in book.search("Which dog?")
    assert "tea" not in book.search("Which dog?")
    assert book.search("boat") == "Nothing found."


def run_with_search(
    book: MemoryBook, *replies: ModelResponse, can_search: bool = True
) -> FakeModel:
    model = FakeModel(*replies)
    model.server_limits = ModelLimits(context_tokens=6000)
    events = MemoryEvents()
    tools = [make_search(book.search)] if can_search else []
    agent = Agent(model, events, system_prompt="Be brief.", memory=book, memory_tools=tools)
    agent.run("What is my dog called?")
    return model


def test_the_model_can_search_if_something_was_left_out() -> None:
    book = make_book(WordEmbedder())
    fill(book, 100)
    book.remember("Mi perro se llama Rex")
    question = call("memory_search", '{"query": "dog"}')

    model = run_with_search(book, ask_tools(question), answer("Rex"))

    assert model.tools == [("memory_search",), ("memory_search",)]
    assert MORE in model.requests[0][1].content
    assert "Mi perro se llama Rex" in model.requests[1][-1].content


def test_the_model_gets_no_search_without_a_reason() -> None:
    book = make_book(WordEmbedder())
    book.remember("I have a dog")
    everything = run_with_search(book, answer("OK"))
    assert everything.tools == [()]
    assert MORE not in everything.requests[0][1].content

    fill(book, 100)
    without = run_with_search(book, answer("OK"), can_search=False)
    assert without.tools == [()]
    assert MORE not in without.requests[0][1].content
    assert run_with_search(book, answer("OK")).tools == [("memory_search",)]


def test_the_search_is_there_even_if_other_tools_are_not() -> None:
    class Away:
        def tools(self) -> Sequence[Tool]:
            if is_away:
                raise ToolsUnavailableError("offline")
            return [tool(lambda: "", name="ping", description="Ping")]

    book = make_book()
    toolbox = Toolbox(Away(), own=[make_search(book.search)])
    is_away = False
    toolbox.refresh()
    assert [t.name for t in toolbox.tools] == ["ping", "memory_search"]
    is_away = True
    with pytest.raises(ToolsUnavailableError):
        toolbox.refresh()
    assert [t.name for t in toolbox.tools] == ["memory_search"]


def test_memories_get_only_their_share_of_a_small_context() -> None:
    model = FakeModel(answer("Hi"))
    model.server_limits = ModelLimits(context_tokens=4000)
    book = make_book(WordEmbedder())
    fill(book, 100)

    response = Agent(model, MemoryEvents(), system_prompt="Be brief.", memory=book).run("Hi")

    assert response.text == "Hi"
    assert 100 < len(model.requests[0][1].content.encode()) <= 600  # 10% of 3,000 tokens.


def test_the_file_has_a_version(tmp_path: Path) -> None:
    MemoryBook(MemoryFiles(tmp_path), "ana").remember("I like tea")

    assert Memories.model_validate_json((tmp_path / "ana.json").read_bytes()).version == 1
