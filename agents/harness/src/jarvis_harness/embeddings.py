"""Turns texts into vectors. Texts with a similar meaning have similar vectors, in any language."""

import base64
import math
from array import array
from collections.abc import Sequence
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from jarvis_harness.model import ModelError

DEFAULT_EMBEDDING_MODEL = "embeddinggemma-2:270m-q8_0-text"
# These models were trained with these words. Others get the text as it is.
_WORDS = {"embeddinggemma": ("task: search result | query: {}", "title: none | text: {}")}


class Vector:
    """A list of numbers with length 1, so that the product of two says how similar they are."""

    def __init__(self, numbers: Sequence[float]) -> None:
        length = math.hypot(*numbers) or 1
        self.numbers = array("f", (n / length for n in numbers))

    def similarity(self, other: Vector) -> float:
        if len(self.numbers) != len(other.numbers):
            return 0
        return math.sumprod(self.numbers, other.numbers)

    def to_text(self) -> str:
        return base64.b64encode(self.numbers.tobytes()).decode()

    @classmethod
    def from_text(cls, text: str) -> Vector:
        numbers = array("f")
        numbers.frombytes(base64.b64decode(text))
        return cls(numbers)


class Embedder(Protocol):
    """Anything that can make vectors. Raises ModelError if it cannot."""

    @property
    def name(self) -> str: ...

    def embed_query(self, text: str) -> Vector: ...

    def embed_texts(self, texts: Sequence[str]) -> list[Vector]: ...


class _Item(BaseModel):
    index: int
    embedding: list[float]


class _Reply(BaseModel):
    data: list[_Item]


class ApiEmbedder:
    """An embedding model behind an OpenAI-style API, such as Ollama."""

    def __init__(
        self,
        base_url: str,
        name: str = DEFAULT_EMBEDDING_MODEL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = name
        self._query, self._text = next(
            (words for family, words in _WORDS.items() if name.startswith(family)), ("{}", "{}")
        )
        self._client = httpx.Client(
            base_url=base_url, timeout=60, transport=transport, trust_env=False
        )

    def embed_query(self, text: str) -> Vector:
        return self._embed([self._query.format(text)])[0]

    def embed_texts(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed([self._text.format(text) for text in texts]) if texts else []

    def _embed(self, texts: Sequence[str]) -> list[Vector]:
        try:
            reply = self._client.post("embeddings", json={"model": self.name, "input": texts})
            reply.raise_for_status()
            items = sorted(_Reply.model_validate_json(reply.content).data, key=lambda i: i.index)
        except (httpx.HTTPError, ValidationError) as error:
            raise ModelError(f"The model {self.name} cannot be used: {error}") from error
        if len(items) != len(texts):
            raise ModelError(f"The model {self.name} did not answer for every text.")
        return [Vector(item.embedding) for item in items]
