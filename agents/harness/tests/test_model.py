import json
from collections.abc import Callable

import httpx
import pytest
from fakes import call

from jarvis_harness.messages import AssistantMessage, SystemMessage, ToolMessage, Usage, UserMessage
from jarvis_harness.model import ChatCompletionsModel, ModelError, ModelInfo, ModelLimits
from jarvis_harness.tools import tool as make_tool

INFO = ModelInfo(name="small", base_url="http://models/v1")


@make_tool
def get_time(timezone: str) -> str:
    """Get the current date and time in a timezone."""
    return timezone


def make_model(handler: Callable[[httpx.Request], httpx.Response]) -> ChatCompletionsModel:
    return ChatCompletionsModel(INFO, transport=httpx.MockTransport(handler))


def reply(message: dict[str, object], finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        },
    )


def api_call(id_: str) -> dict[str, object]:
    return {"id": id_, "type": "function", "function": {"name": "get_time", "arguments": "{}"}}


def test_request_has_the_expected_format() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return reply({"content": "Hi"})

    messages = [
        SystemMessage(content="s"),
        UserMessage(content="u"),
        AssistantMessage(reasoning="private", tool_calls=(call("get_time"),)),
        ToolMessage(tool_call_id="a", name="get_time", content="noon"),
    ]
    tool = get_time
    make_model(handler).complete(messages, [tool], max_tokens=99)

    assert str(requests[0].url) == "http://models/v1/chat/completions"
    assert json.loads(requests[0].content) == {
        "model": "small",
        "max_tokens": 99,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "get_time", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "noon"},
        ],
        "tools": [{"type": "function", "function": tool.describe()}],
    }


def test_reply_is_read() -> None:
    model = make_model(lambda _: reply({"content": "Hi", "reasoning": "Hmm"}, "length"))

    response = model.complete([UserMessage(content="u")], [], max_tokens=99)

    assert response.message == AssistantMessage(content="Hi", reasoning="Hmm")
    assert response.finish_reason == "length"
    assert response.usage == Usage(input_tokens=7, output_tokens=3)


@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        (["x", "y"], ["x", "y"]),
        (["", "y"], ["call_1", "call_2"]),
        (["x", "x"], ["call_1", "call_2"]),
    ],
)
def test_missing_or_repeated_call_ids_are_replaced(sent: list[str], expected: list[str]) -> None:
    model = make_model(
        lambda _: reply({"content": None, "tool_calls": [api_call(id_) for id_ in sent]})
    )

    response = model.complete([UserMessage(content="u")], [], max_tokens=99)

    assert [c.id for c in response.message.tool_calls] == expected


def refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def time_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def always(response: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _: response


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (always(httpx.Response(404, text="model not found")), "404: model not found"),
        (always(httpx.Response(200, text="<html>")), "unexpected reply"),
        (always(httpx.Response(200, json={"choices": []})), "unexpected reply"),
        (refuse, "Cannot reach the model server"),
        (time_out, "too long"),
    ],
)
def test_failures_become_a_model_error(
    handler: Callable[[httpx.Request], httpx.Response], expected: str
) -> None:
    with pytest.raises(ModelError, match=expected):
        make_model(handler).complete([UserMessage(content="u")], [], max_tokens=99)


@pytest.mark.parametrize(
    ("statuses", "waited"),
    [([502], [1]), ([429, 503], [1, 4]), ([502, 502, 502], [1, 4]), ([500], []), ([504], [])],
)
def test_a_short_failure_of_the_server_is_tried_again(
    statuses: list[int], waited: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    monkeypatch.setattr("jarvis_harness.model.time.sleep", waits.append)
    replies = [httpx.Response(status, text="failed") for status in statuses]
    model = make_model(lambda _: replies.pop(0) if replies else reply({"content": "Hi"}))

    if len(statuses) == len(waited):
        assert model.complete([UserMessage(content="u")], [], max_tokens=99).message.content == "Hi"
    else:
        with pytest.raises(ModelError, match=f"returned {statuses[-1]}: failed"):
            model.complete([UserMessage(content="u")], [], max_tokens=99)

    assert waits == waited


def ollama(context_length: int = 16_384) -> Callable[[httpx.Request], httpx.Response]:
    answers: dict[str, dict[str, object]] = {
        "/api/generate": {"done": True},
        "/api/ps": {
            "models": [
                {"name": "other:latest", "context_length": 1},
                {"name": "small:latest", "context_length": context_length},
            ]
        },
        "/api/show": {"capabilities": ["tools", "thinking"]},
    }
    return lambda request: httpx.Response(200, json=answers[request.url.path])


@pytest.mark.parametrize(("wanted", "expected"), [(None, 16_384), (8000, 8000), (99_999, 16_384)])
def test_the_server_says_the_limits_and_the_user_can_only_lower_them(
    wanted: int | None, expected: int
) -> None:
    info = INFO.model_copy(update={"context_tokens": wanted})
    model = ChatCompletionsModel(info, transport=httpx.MockTransport(ollama()))

    assert model.limits() == ModelLimits(context_tokens=expected, can_think=True)


def not_ollama(_: httpx.Request) -> httpx.Response:
    return httpx.Response(404, json={"detail": "Not Found"})


def test_a_server_that_does_not_say_its_limits_needs_a_setting() -> None:
    with pytest.raises(ModelError, match="Set it with --context"):
        make_model(not_ollama).limits()

    info = INFO.model_copy(update={"context_tokens": 8000})
    model = ChatCompletionsModel(info, transport=httpx.MockTransport(not_ollama))
    assert model.limits() == ModelLimits(context_tokens=8000)


def test_a_model_that_ollama_does_not_have_is_explained() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'small' not found"})

    with pytest.raises(ModelError, match="does not have the model small"):
        make_model(handler).limits()


def test_thinking_can_be_turned_off() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return reply({"content": "Hi"})

    model = make_model(handler)
    model.complete([UserMessage(content="u")], [], max_tokens=99)
    model.complete([UserMessage(content="u")], [], max_tokens=99, think=False)

    assert "reasoning_effort" not in bodies[0]
    assert bodies[1]["reasoning_effort"] == "none"


def test_the_key_is_sent_but_not_part_of_the_saved_description() -> None:
    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("Authorization"))
        return reply({"content": "Hi", "reasoning_content": "Hm"})

    transport = httpx.MockTransport(handler)
    model = ChatCompletionsModel(INFO, transport, key="secret")
    response = model.complete([UserMessage(content="u")], (), max_tokens=5)
    ChatCompletionsModel(INFO, transport).complete([UserMessage(content="u")], (), max_tokens=5)

    assert sent == ["Bearer secret", None]
    assert "secret" not in model.info.model_dump_json()
    assert response.message.reasoning == "Hm"
