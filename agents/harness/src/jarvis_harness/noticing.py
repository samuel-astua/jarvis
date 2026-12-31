"""Decides what is worth remembering in a chat. If in doubt, nothing is.

A small model answers small questions with one word. Code chooses the sentences, and they are never
rewritten, because small models change facts when they write them again. In tests with lfm3:1.7b,
other ways to ask gave far worse results; see evals/memory.yaml before you change a question.

A large model reads the whole chat and writes short sentences. It must say from which sentences of
the user each one comes.
"""

import json
import re
from collections.abc import Callable, Sequence
from datetime import date

from pydantic import BaseModel, Field

from jarvis_harness.compaction import Budget
from jarvis_harness.context import Meter
from jarvis_harness.guard import has_secret
from jarvis_harness.memory import HOW_TO_WRITE, LONGEST_MEMORY, Found
from jarvis_harness.messages import Record, SystemMessage, UserMessage
from jarvis_harness.model import Model
from jarvis_harness.words import fold, split_sentences

# Messages of the user. A small model sees plans everywhere in a shorter chat.
SMALLEST_CHAT = 3
SMALLEST_CHAT_FOR_LARGE = 2
MOST_SENTENCES = 5  # For one chat, so that one mistake cannot fill the memory.
LONGEST_TOPIC = 8  # Words.
LONGEST_SENTENCE = LONGEST_MEMORY  # Longer ones are usually pasted.

KIND = """What is the user doing in this chat?

A: They plan, build, prepare or look for something of their own that takes weeks or months. \
Examples: moving house, a new job, an exam, an app, a trip, a renovation, learning to play an \
instrument.
B: Anything else. Examples: questions out of curiosity, health questions, a recipe, help with a \
program, a translation, a story, a message for someone, a problem of today.

Answer with one letter, A or B."""
SIDE_REMARK = """You get the messages of a user from one chat, and then one of them again. Does \
that one belong to the subject of the others, or is it a remark on the side? Examples of remarks \
on the side: "I'm bored", "My train is late", "Está calor", "Que dia longo".

Answer with one word: "belongs" or "side"."""
TOPIC = """Name the plan or project of the user in 2 to 4 words, in the language of the user. \
Examples: "move to Rome", "boda de Clara", "aplicação de receitas". Answer only with the name."""
HOW_LONG = """How long does it usually take until something like this is finished?

Answer with one word: "weeks", "months" or "years"."""
COMPARE = """Compare a saved fact with a new one about the same user. Answer with one word:
- same: both say the same, also if the language is different
- replaces: the new one makes the saved one wrong or outdated
- different: both can be true together"""

WHOLE_CHAT = (
    """You decide what an assistant should remember from a chat, so that it helps the \
user better in later chats. You get the messages of the user, and then the sentences that you can \
use, with numbers.

Save something only if all of this is true:
- It says something about the user's own plan, project or situation that goes on for weeks or \
longer. This can also be work, or something the user makes.
- The chat is about it. Remarks on the side are never saved, not even serious ones: "My train is \
late". A fact about health that is said once, such as "I'm allergic to nuts" while asking about a \
cold, is also a remark: the user can ask to remember it.
- It would still help in another chat, some weeks from now: a goal, a decision, a limit, a date or \
a name.

Do not save requests to write or explain something, questions that add no new fact about the \
user, problems of today, or things in a story, a translation or an example. Most short chats have \
nothing. If in doubt, do not save. Never save again what is already saved.

Answer only with JSON:
{"memories": [{"text": "the fact", "from": [numbers of the sentences that say it]}], "topic": \
"name of the plan or project in 2 to 4 words, in the language of the user", "days": number of \
days after which to ask the user if it is still true}

At most 5 memories, and only one fact in each. """
    + HOW_TO_WRITE
)

DAYS = {"weeks": 14, "months": 60, "years": 180}

_ABOUT_USER = re.compile(
    r"\b(i|my|we|our|me|mi|mis|nos|soy|tengo|vivo|vivimos|voy|vamos|hemos|he|quiero|queremos|"
    r"trabajo|estoy|estamos|nuestr\w+|haremos|necesito|meu|minha|meus|minhas|sou|tenho|temos|moro|"
    r"quero|vou|decid\w+|eu|estou|noss\w+|chose|choose|take|vai|will)\b"
)
_CLEARLY_ABOUT_USER = re.compile(r"\b(i'm|we're|my|our|soy|estoy)\b")
_QUESTION = re.compile(
    r"^(how|what|which|is |are |can |do |does |who|when|where|why|and |como|que |cual|quien|cuando|"
    r"donde|cuant|qual|quais|quem|quando|onde|quant|¿)"
)
_ORDER = re.compile(
    r"^(make|write|show|give|help me|translate|dame|hazme|haz |hazlo|pon |propon|escribe|escreve|"
    r"da-me|faz |mostra|resume)"
)
_WORK_ON_TEXT = re.compile(
    r"\b(translate|summari[sz]e|proofread|rewrite|pretend|imagine|if i were|traduce|corrige|"
    r"imagina|si yo|si fuera|si viviera|traduz|se eu fosse|how do i say|como se dice|"
    r"como se diz)\b"
)
_QUOTED = re.compile(r'["\u201c\u201d«»]')
_ASKED = re.compile(
    r"^\W*(?:please,? |por favor,? )?"
    r"(?:(?:remember|don't forget|do not forget|keep in mind)(?: that|:|,)?\s+"
    r"(?=(?:i|i'm|i've|my|we|we're|our)\b)"
    r"|(?:remember|don't forget|do not forget|keep in mind) that\s+"
    r"|(?:recuerda|no olvides|ten en cuenta|apunta) que\s+"
    r"|(?:lembra-te|nao te esquecas|nao esquecas|tem em conta|anota)(?: de)? que\s+)"
)


class Noticed(Record):
    topic: str
    found: tuple[Found, ...]
    days: int  # After this time, ask the user if it is still true.


class _Written(BaseModel):
    text: str
    numbers: list[int] = Field(alias="from")


class _Choice(BaseModel):
    memories: list[_Written] = Field(default_factory=list[_Written])
    topic: str = ""
    days: int = 60


class Stopped(Exception):
    """The user wants to go on, so the search ended early."""


def asked_to_remember(text: str) -> str | None:
    """Return what the user wants to save, if the text starts with "remember that" or similar."""
    text = text.strip()
    folded = fold(text)
    match = _ASKED.match(folded)
    if not match or text.endswith("?") or len(folded) != len(text):
        return None
    return text[match.end() :]


def possible_facts(message: str) -> list[str]:
    """Return the sentences that can say something about the user or their work."""
    return [s for s in _own_sentences(message) if _is_possible_fact(s)]


def _own_sentences(message: str) -> list[str]:
    """Return the sentences, but none from a message with a secret or with text of others.

    What the user asked to remember is already saved.
    """
    folded = fold(message)
    if asked_to_remember(message) is not None:
        return []
    if _QUOTED.search(message) or _WORK_ON_TEXT.search(folded) or has_secret(message):
        return []
    return [s for s in split_sentences(message) if len(s) <= LONGEST_SENTENCE]


def _is_possible_fact(sentence: str) -> bool:
    folded = fold(sentence)
    is_question = _QUESTION.search(folded) and folded.endswith("?")
    return (
        _ABOUT_USER.search(folded) is not None
        and not (is_question and not _CLEARLY_ABOUT_USER.search(folded))
        and not _ORDER.search(folded)
    )


class Noticer:
    """Asks the model about a chat. Between two questions it stops if `is_wanted` says no."""

    smallest_chat = SMALLEST_CHAT

    def __init__(self, model: Model, is_wanted: Callable[[], bool] = lambda: True) -> None:
        self._model = model
        self._is_wanted = is_wanted

    def notice(
        self, messages: Sequence[str], seen: int = 0, saved: Sequence[Found] = ()
    ) -> Noticed | None:
        """Return what matters in a chat, from the messages of the user after the first `seen`.

        `saved` is what was already saved from this chat.
        """
        facts = [
            (message, sentence)
            for message in messages[seen:]
            for sentence in possible_facts(message)
        ]
        if len(messages) < self.smallest_chat or not facts:
            return None
        chat = self._fit(messages)
        numbered = "\n".join(f"{number}. {text}" for number, text in enumerate(chat, 1))
        everything = f"Messages of the user:\n{numbered}"
        if not re.match(r"\W*a\b", self._ask(KIND, everything).casefold()):
            return None
        # In tests, a message with a question always belonged to the subject.
        remarks = {
            message
            for message in dict.fromkeys(message for message, _ in facts)
            if "?" not in message and self._is_side_remark(message, chat)
        }
        kept = [sentence for message, sentence in facts if message not in remarks]
        if not kept:
            return None
        topic = _name(self._ask(TOPIC, everything))
        length = self._ask(HOW_LONG, topic or kept[0]).casefold()
        return Noticed(
            topic=topic,
            found=tuple(Found(text=text) for text in dict.fromkeys(kept))[:MOST_SENTENCES],
            days=next((days for word, days in DAYS.items() if word in length), DAYS["months"]),
        )

    def compare(self, saved: str, new: str) -> str:
        """Return "same", "replaces" or "different"."""
        answer = self._ask(COMPARE, f"Saved: {saved}\nNew: {new}").casefold()
        # An unclear answer changes nothing.
        found = [word for word in ("same", "replaces", "different") if word in answer]
        return found[0] if len(found) == 1 else "different"

    def _is_side_remark(self, message: str, chat: Sequence[str]) -> bool:
        listed = "\n".join(f"- {text}" for text in chat)
        answer = self._ask(SIDE_REMARK, f"Messages:\n{listed}\n\nThe message: {message}")
        return "side" in answer.casefold()

    def _ask(self, question: str, text: str) -> str:
        """Ask with thinking, which the model does by itself if it can. The answers need it."""
        if not self._is_wanted():
            raise Stopped
        reply = self._model.complete(
            [SystemMessage(content=question), UserMessage(content=text)],
            (),
            max_tokens=Budget(self._model.limits()).reply,
        )
        return reply.message.content.strip()

    def _fit(self, messages: Sequence[str]) -> list[str]:
        """Keep the newest messages that fit in half of the context, each one shortened."""
        room = Meter().bytes(self._model.limits().context_tokens // 2)
        kept: list[str] = []
        for message in reversed(messages):
            short = " ".join(message.split())[: 2 * LONGEST_SENTENCE]
            room -= len(short.encode()) + 10
            if room < 0:
                break
            kept.insert(0, short)
        return kept


class WholeChatNoticer(Noticer):
    """For large models: they judge the whole chat at once and write the memories."""

    smallest_chat = SMALLEST_CHAT_FOR_LARGE

    def __init__(
        self,
        model: Model,
        is_wanted: Callable[[], bool] = lambda: True,
        today: Callable[[], date] = date.today,
    ) -> None:
        super().__init__(model, is_wanted)
        self._today = today

    def notice(
        self, messages: Sequence[str], seen: int = 0, saved: Sequence[Found] = ()
    ) -> Noticed | None:
        sentences = list(dict.fromkeys(s for m in messages[seen:] for s in _own_sentences(m)))
        if len(messages) < self.smallest_chat or not sentences:
            return None
        parts = [
            f"Today is {self._today().isoformat()}.",
            "Messages of the user:",
            *(f"- {text}" for text in self._fit(messages)),
            "\nAlready saved:",
            *([f"- {item.text}" for item in saved] or ["nothing"]),
            "\nSentences:",
            *(f"{number}. {text}" for number, text in enumerate(sentences, 1)),
        ]
        choice = _read_choice(self._ask(WHOLE_CHAT, "\n".join(parts)))
        found: list[Found] = []
        for written in choice.memories:
            numbers = sorted({n for n in written.numbers if 0 < n <= len(sentences)})
            text = written.text.strip()
            if numbers and text and len(text) <= LONGEST_MEMORY and not has_secret(text):
                source = "\n".join(sentences[n - 1] for n in numbers)
                found.append(Found(text=text, source=source))
        if not found:
            return None
        topic = _name(choice.topic)
        return Noticed(
            topic="" if has_secret(topic) else topic,
            found=tuple(found[:MOST_SENTENCES]),
            days=min(max(choice.days, min(DAYS.values())), max(DAYS.values())),
        )


def _read_choice(answer: str) -> _Choice:
    """Read the JSON in an answer. An answer that cannot be read chooses nothing."""
    try:
        return _Choice.model_validate(
            json.loads(answer[answer.index("{") : answer.rindex("}") + 1])
        )
    except ValueError:
        return _Choice()


def _name(answer: str) -> str:
    """Return the answer if it is a name and not an explanation, which small models like to give."""
    name = answer.strip(" .\"'*")
    return name if len(name.split()) <= LONGEST_TOPIC and "\n" not in name else ""
