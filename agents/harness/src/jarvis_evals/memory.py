"""Measures the memory with real models: what is noticed, found and replaced."""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import ValidationError

from jarvis_evals.suite import SuiteError
from jarvis_harness.agent import StopReason
from jarvis_harness.default_agent import create_agent
from jarvis_harness.embeddings import Embedder
from jarvis_harness.events import MemoryStore
from jarvis_harness.memory import MemoryBook, MemoryInMemory, Recalled
from jarvis_harness.messages import Record
from jarvis_harness.model import Model, ModelError
from jarvis_harness.noticing import Noticer, WholeChatNoticer
from jarvis_harness.reviewing import SIMILAR
from jarvis_harness.words import split_sentences

type Part = Literal["noticing", "finding", "comparing", "answering"]
PARTS: tuple[Part, ...] = ("noticing", "finding", "comparing", "answering")
FOUND_IN = 5  # A fact counts as found if it is one of the best five.
SMALL_SPACE = 700  # Bytes for memories in a request: about five of them.


class ChatCase(Record):
    name: str
    said: tuple[str, ...]
    tuning: bool = False


class Fact(Record):
    fact: str
    questions: tuple[str, ...] = ()


class Pair(Record):
    result: Literal["same", "replaces", "different"]
    saved: str
    new: str


class Before(Record):
    """Something that was true until another fact replaced it."""

    was: str
    now: str


class Question(Record):
    question: str
    all: tuple[str, ...] = ()
    any: tuple[str, ...] = ()

    def is_answered_by(self, answer: str) -> bool:
        answer = answer.casefold()
        has = [text.casefold() in answer for text in self.any]
        return all(text.casefold() in answer for text in self.all) and (any(has) or not has)


class SmallSpace:
    """A memory that can put only a few lines in a request, as with thousands of memories."""

    def __init__(self, book: MemoryBook) -> None:
        self._book = book
        self.searches = 0

    def recall(self, query: str, most_bytes: int) -> Recalled:
        return self._book.recall(query, min(most_bytes, SMALL_SPACE))

    def search(self, query: str) -> str:
        self.searches += 1
        return self._book.search(query)


class MemorySuite(Record):
    before: tuple[Before, ...] = ()
    answers: tuple[Question, ...] = ()
    chats: tuple[ChatCase, ...]
    facts: tuple[Fact, ...]
    pairs: tuple[Pair, ...]


class Score:
    """Counts what went right, and shows what did not."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._right = self._total = 0

    def add(self, is_right: bool, otherwise: str) -> None:
        self._total += 1
        self._right += is_right
        if not is_right:
            print(f"    {self._name}: {otherwise}")

    def __str__(self) -> str:
        return f"{self._name}: {self._right} of {self._total}"


def load_memory_suite(path: Path) -> MemorySuite:
    try:
        return MemorySuite.model_validate(yaml.safe_load(path.read_text()))
    except OSError as error:
        raise SuiteError(f"Cannot read {path}: {error.strerror}") from error
    except (yaml.YAMLError, ValidationError) as error:
        raise SuiteError(f"{path} is not a memory suite: {error}") from error


def run_memory_suite(
    suite: MemorySuite,
    model: Model,
    embedder: Embedder,
    parts: Sequence[Part] = PARTS,
    names: Sequence[str] = (),
    pause_seconds: float = 0,
    is_large: bool = False,
) -> list[Score]:
    """Run the parts and print the mistakes. `names` chooses chats."""
    noticer = WholeChatNoticer(model) if is_large else Noticer(model)
    try:
        scores: list[Score] = []
        if "noticing" in parts:
            chats = [c for c in suite.chats if (c.name in names if names else not c.tuning)]
            scores += _measure_noticing(chats, noticer, pause_seconds)
        if "finding" in parts:
            scores.append(_measure_finding(suite, embedder))
        if "comparing" in parts:
            scores.append(_measure_comparing(suite.pairs, noticer, embedder))
        if "answering" in parts:
            scores.append(_measure_answering(suite, model, embedder, is_large))
        return scores
    except ModelError as error:
        raise SuiteError(str(error)) from error


def _measure_noticing(
    chats: Sequence[ChatCase], noticer: Noticer, pause_seconds: float
) -> list[Score]:
    right, needed, empty = Score("Saved and right"), Score("Needed and saved"), Score("Kept empty")
    for number, chat in enumerate(chats):
        if number:
            time.sleep(pause_seconds)
        marks = {
            sentence: text[0]
            for text in chat.said
            for sentence in split_sentences(text[1:].strip())
        }
        started = time.monotonic()
        found = noticer.notice([text[1:].strip() for text in chat.said])
        saved = found.sentences if found else ()
        about = f" ({found.topic}, {found.days} days)" if found else ""
        print(
            f"{chat.name}: {len(saved)} saved{about}, {time.monotonic() - started:.0f} s",
            flush=True,
        )
        for sentence in saved:
            right.add(marks[sentence] != "-", sentence)
        for text in chat.said:
            if text[0] == "+":
                message = text[1:].strip()
                needed.add(any(s in saved for s in split_sentences(message)), message)
        if all(text[0] == "-" for text in chat.said):
            empty.add(not saved, chat.name)
    return [right, needed, empty]


def _measure_finding(suite: MemorySuite, embedder: Embedder) -> Score:
    score = Score(f"Found in the best {FOUND_IN}")
    book = MemoryBook(MemoryInMemory(), "evals", embedder)
    for fact in suite.facts:
        book.remember(fact.fact)
    memories = book.active()
    for fact in suite.facts:
        for question in fact.questions:
            best = [m.text for m, _ in book.most_similar(question, memories)[:FOUND_IN]]
            score.add(fact.fact in best, f"{question} -> {fact.fact}")
    return score


def _measure_answering(
    suite: MemorySuite, model: Model, embedder: Embedder, is_large: bool
) -> Score:
    score = Score("Answered")
    book = MemoryBook(MemoryInMemory(), "evals", embedder)
    old = [book.remember(before.was) for before in suite.before]
    new = {fact.fact: book.remember(fact.fact) for fact in suite.facts}
    for before, memory in zip(suite.before, old, strict=True):
        book.replace(memory.id, new[before.now].id)
    for question in suite.answers:
        memory = SmallSpace(book)
        agent = create_agent(
            model, MemoryStore(), tools=(), memory=memory, can_search_memory=is_large
        )
        response = agent.run(question.question)
        if response.stop_reason is StopReason.MODEL_FAILED:
            raise ModelError(response.text)
        answer = " ".join(response.text.split())
        is_right = question.is_answered_by(answer)
        print(f"{'right' if is_right else 'WRONG'}, {memory.searches} searches", flush=True)
        score.add(is_right, f"{question.question} -> {answer[:300]}")
    return score


def _measure_comparing(pairs: Sequence[Pair], noticer: Noticer, embedder: Embedder) -> Score:
    score = Score("Compared")
    for pair in pairs:
        book = MemoryBook(MemoryInMemory(), "evals", embedder)
        [(_, similarity)] = book.most_similar(pair.new, [book.remember(pair.saved)])
        result = noticer.compare(pair.saved, pair.new) if similarity >= SIMILAR else "different"
        score.add(
            result == pair.result,
            f"{result}, not {pair.result} ({similarity:.2f}): {pair.saved} / {pair.new}",
        )
    return score
