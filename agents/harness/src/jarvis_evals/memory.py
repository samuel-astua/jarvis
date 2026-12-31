"""Measures the memory with real models: what is saved, found and replaced."""

import re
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
from jarvis_harness.memory_tools import make_save, make_search
from jarvis_harness.messages import AssistantMessage, Message, Record, UserMessage
from jarvis_harness.model import Model, ModelError
from jarvis_harness.noticing import Noticer, WholeChatNoticer
from jarvis_harness.reviewing import SIMILAR, Reviewer
from jarvis_harness.secret_check import SecretJudge
from jarvis_harness.words import fold, split_sentences

type Part = Literal["noticing", "saving", "secrets", "finding", "comparing", "answering"]
PARTS: tuple[Part, ...] = ("noticing", "saving", "secrets", "finding", "comparing", "answering")
FOUND_IN = 5  # A fact counts as found if it is one of the best five.
SMALL_SPACE = 700  # Bytes for memories in a request: about five of them.


class ChatCase(Record):
    name: str
    said: tuple[str, ...]
    tuning: bool = False


class SavingCase(Record):
    """A chat with the tool to save memories. Accents and upper case do not matter in the texts.

    It is measured twice: right after the chat, and after the pause, when the agent looks at the
    chat again and replaces old memories. For each item of `saves`, one memory must have all of its
    texts; "a|b" means one of them. No memory can have a text of `never`. Without `saves`, nothing
    must be saved.
    """

    name: str
    said: tuple[str, ...]
    saves: tuple[tuple[str, ...], ...] = ()
    never: tuple[str, ...] = ()
    tuning: bool = False


class SecretCase(Record):
    """A note and the chat before it, whose lines start with "user: " or "assistant: "."""

    save: str
    secret: bool
    chat: tuple[str, ...]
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
    saving: tuple[SavingCase, ...] = ()
    secrets: tuple[SecretCase, ...] = ()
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
    *,
    is_small: bool = False,
) -> list[Score]:
    """Run the parts and print the mistakes. `names` chooses chats.

    A small model has no tools for the memory, so the part `saving` is left out.
    """
    noticer = Noticer(model) if is_small else WholeChatNoticer(model)
    try:
        scores: list[Score] = []
        if "noticing" in parts:
            chats = [c for c in suite.chats if (c.name in names if names else not c.tuning)]
            scores += _measure_noticing(chats, noticer, pause_seconds)
        if "saving" in parts and not is_small:
            cases = [c for c in suite.saving if (c.name in names if names else not c.tuning)]
            scores += _measure_saving(cases, model, embedder, pause_seconds)
        if "secrets" in parts:
            scores += _measure_secrets([c for c in suite.secrets if not c.tuning], model)
        if "finding" in parts:
            scores.append(_measure_finding(suite, embedder))
        if "comparing" in parts:
            scores.append(_measure_comparing(suite.pairs, noticer, embedder))
        if "answering" in parts:
            scores.append(_measure_answering(suite, model, embedder, is_small))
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
        saved = (
            [s for item in found.found for s in (item.source or item.text).split("\n")]
            if found
            else []
        )
        about = f" ({found.topic}, {found.days} days)" if found else ""
        print(
            f"{chat.name}: {len(saved)} saved{about}, {time.monotonic() - started:.0f} s",
            flush=True,
        )
        for item in found.found if found else ():
            if item.source:
                print(f"    {item.text!r} from {item.source!r}")
        for sentence in saved:
            right.add(marks[sentence] != "-", sentence)
        for text in chat.said:
            if text[0] == "+":
                message = text[1:].strip()
                needed.add(any(s in saved for s in split_sentences(message)), message)
        if all(text[0] == "-" for text in chat.said):
            empty.add(not saved, chat.name)
    return [right, needed, empty]


def _measure_saving(
    cases: Sequence[SavingCase], model: Model, embedder: Embedder, pause_seconds: float
) -> list[Score]:
    by_tool = Score("Saved by the tool, with all details")
    needed = Score("Saved after the pause, with all details")
    clean = Score("Saved nothing wrong")
    judge = SecretJudge(model)
    for number, case in enumerate(cases):
        if number:
            time.sleep(pause_seconds)
        book = MemoryBook(MemoryInMemory(), "evals", embedder, has_summaries=True)
        tools = (make_search(book.search), make_save(book, lambda _: False, judge))
        store = MemoryStore()
        agent = create_agent(model, store, tools=(), memory=book, memory_tools=tools)
        reviewer = Reviewer(
            book, WholeChatNoticer(model), store, lambda _: False, judge, model_saves=True
        )
        context = agent.new_context()
        for text in case.said:
            reviewer.before_request(text, context)
            response = agent.run(text, context)
            if response.stop_reason is StopReason.MODEL_FAILED:
                raise ModelError(response.text)
            reviewer.after_request(text, context, response.messages)
            reviewer.mark(context)
        saved = [memory.text for memory in book.active()]
        print(f"{case.name}: {saved}", flush=True)
        _add_details(by_tool, case, saved)
        news = reviewer.review()
        if news:
            print(f"    after the pause: {news}", flush=True)
        saved = [memory.text for memory in book.active()]
        _add_details(needed, case, saved)
        folded = [fold(text) for text in saved]
        wrong = [text for text in folded if any(_has(text, choice) for choice in case.never)]
        clean.add(not wrong and (bool(case.saves) or not saved), f"{case.name}, {saved}")
    return [by_tool, needed, clean]


def _add_details(score: Score, case: SavingCase, saved: Sequence[str]) -> None:
    folded = [fold(text) for text in saved]
    for texts in case.saves:
        has_all = any(all(_has(text, choice) for choice in texts) for text in folded)
        score.add(has_all, f"{case.name}, {' + '.join(texts)}")


def _measure_secrets(cases: Sequence[SecretCase], model: Model) -> list[Score]:
    """Only the judge: the patterns of the code are not used."""
    found, harmless = Score("Secrets found"), Score("Harmless notes kept")
    judge = SecretJudge(model)
    for case in cases:
        messages: list[Message] = []
        for line in case.chat:
            role, _, text = line.partition(": ")
            kind = UserMessage if role == "user" else AssistantMessage
            messages.append(kind(content=text))
        last = [m.content for m in messages if m.role == "user"][-1]
        is_secret = judge([case.save, last], messages)
        (found if case.secret else harmless).add(is_secret == case.secret, case.save)
    return [found, harmless]


def _has(folded: str, choice: str) -> bool:
    """Whether a text has one of the choices, as whole words."""
    return any(re.search(rf"\b{re.escape(fold(c))}\b", folded) for c in choice.split("|"))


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
    suite: MemorySuite, model: Model, embedder: Embedder, is_small: bool
) -> Score:
    score = Score("Answered")
    book = MemoryBook(MemoryInMemory(), "evals", embedder)
    old = [book.remember(before.was) for before in suite.before]
    new = {fact.fact: book.remember(fact.fact) for fact in suite.facts}
    for before, memory in zip(suite.before, old, strict=True):
        book.replace(memory.id, new[before.now].id)
    for question in suite.answers:
        memory = SmallSpace(book)
        tools = () if is_small else (make_search(memory.search),)
        agent = create_agent(model, MemoryStore(), tools=(), memory=memory, memory_tools=tools)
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
