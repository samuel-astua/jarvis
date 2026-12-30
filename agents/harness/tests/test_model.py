import json
from collections.abc import Callable

import httpx
import pytest
from fakes import call

from jarvis_harness.messages import AssistantMessage, SystemMessage, ToolMessage, Usage, UserMessage
from jarvis_harness.model import ChatCompletionsModel, ModelError, ModelInfo
from jarvis_harness.tools import tool as make_tool

INFO = ModelInfo(name="small", base_url="http://models/v1", max_output_tokens=99)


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
    make_model(handler).complete(messages, [tool])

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

    response = model.complete([UserMessage(content="u")], [])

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

    response = model.complete([UserMessage(content="u")], [])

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
        make_model(handler).complete([UserMessage(content="u")], [])
