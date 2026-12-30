"""Simple work with words, in English, Spanish and Portuguese."""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

_COMMON = frozenset(
    [
        "a",
        "an",
        "the",
        "i",
        "my",
        "me",
        "is",
        "are",
        "was",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "from",
        "with",
        "and",
        "or",
        "what",
        "who",
        "where",
        "when",
        "which",
        "how",
        "do",
        "does",
        "did",
        "it",
        "its",
        "am",
        "be",
        "by",
        "as",
        "this",
        "that",
        "you",
        "your",
        "we",
        "our",
        "el",
        "la",
        "los",
        "las",
        "un",
        "una",
        "de",
        "del",
        "en",
        "y",
        "o",
        "que",
        "mi",
        "mis",
        "se",
        "es",
        "son",
        "por",
        "para",
        "con",
        "al",
        "lo",
        "le",
        "su",
        "quien",
        "cual",
        "cuando",
        "donde",
        "como",
        "os",
        "um",
        "uma",
        "do",
        "da",
        "dos",
        "das",
        "no",
        "na",
        "nos",
        "nas",
        "e",
        "meu",
        "minha",
        "meus",
        "minhas",
        "sao",
        "com",
        "ao",
        "qual",
        "quem",
        "quando",
        "onde",
        "eu",
    ]
)


def fold(text: str) -> str:
    """Lower case and without accents. The length stays the same for these languages."""
    plain = unicodedata.normalize("NFKD", text.casefold().replace("\u2019", "'"))
    return "".join(c for c in plain if not unicodedata.combining(c))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def keyword_scores(query: str, texts: Sequence[str]) -> list[float]:
    """Score texts by the words they share with a query. Rare words count more (BM25)."""
    documents = [Counter(_words(text)) for text in texts]
    average = sum(sum(d.values()) for d in documents) / max(1, len(documents)) or 1
    scores = [0.0] * len(documents)
    for word in set(_words(query)):
        found = sum(word in d for d in documents)
        weight = math.log(1 + (len(documents) - found + 0.5) / (found + 0.5))
        for number, document in enumerate(documents):
            length = 0.25 + 0.75 * sum(document.values()) / average
            scores[number] += weight * document[word] * 2.2 / (document[word] + 1.2 * length)
    return scores


def _words(text: str) -> list[str]:
    return [word for word in re.findall(r"\w+", fold(text)) if word not in _COMMON]
