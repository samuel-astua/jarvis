import json
from typing import cast

import httpx
import pytest

from jarvis_harness.embeddings import DEFAULT_EMBEDDING_MODEL, ApiEmbedder, Vector
from jarvis_harness.model import ModelError


def test_similar_vectors_and_their_text_form() -> None:
    a, b = Vector([3, 4]), Vector([4, 3])

    assert a.similarity(a) == pytest.approx(1)
    assert a.similarity(b) == pytest.approx(0.96)
    assert Vector.from_text(a.to_text()).similarity(b) == pytest.approx(0.96)
    assert a.similarity(Vector([1, 0, 0])) == 0
    assert Vector([0, 0]).similarity(a) == 0


@pytest.mark.parametrize(
    ("name", "query"),
    [(DEFAULT_EMBEDDING_MODEL, "task: search result | query: a"), ("other:1b", "a")],
)
def test_the_request_and_the_order_of_the_reply(name: str, query: str) -> None:
    sent: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        texts = cast(list[str], sent[-1]["input"])
        data = [{"index": i, "embedding": [1, i]} for i, _ in enumerate(texts)]
        return httpx.Response(200, json={"data": data[::-1]})

    embedder = ApiEmbedder("http://models/v1", name, httpx.MockTransport(handler))
    embedder.embed_query("a")
    first, second = embedder.embed_texts(["a", "b"])

    assert sent[0] == {"model": name, "input": [query]}
    assert list(first.numbers) == [1, 0]
    assert second.numbers[1] > 0
    assert embedder.embed_texts([]) == []
    assert len(sent) == 2


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404, json={"error": "no such model"}),
        httpx.Response(200, json={"data": []}),
        httpx.Response(200, text="?"),
    ],
)
def test_a_model_that_is_not_there_is_reported(response: httpx.Response) -> None:
    embedder = ApiEmbedder("http://models/v1", "m", httpx.MockTransport(lambda _: response))

    with pytest.raises(ModelError, match="The model m "):
        embedder.embed_query("a")
