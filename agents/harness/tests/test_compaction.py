"""Long chats. The server here counts tokens like a real one, and refuses what does not fit."""

import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fakes import answer, ask_tools, call

from jarvis_harness.agent import Agent, AgentResponse, StopReason
from jarvis_harness.commands import run_command
from jarvis_harness.compaction import INSTRUCTIONS, Budget, user_words
from jarvis_harness.context import (
    PART_DROPPED,
    RESULT_CUT,
    RESULT_REMOVED,
    SUMMARY_TITLE,
    Context,
    Reduction,
)
from jarvis_harness.events import EVENT_VERSION, Event, EventType, MemoryStore
from jarvis_harness.gateway import Approvals
from jarvis_harness.messages import Message, ToolCall, Usage
from jarvis_harness.model import ModelError, ModelInfo, ModelLimits, ModelResponse, request_size
from jarvis_harness.tools import Tool, tool

LONG = "There is a lot to say about this subject, and none of it matters later. " * 12


class Server:
    """A model that needs `tokens_per_byte`, and answers with the text that `reply` returns."""

    def __init__(
        self,
        context_tokens: int,
        reply: Callable[[Sequence[Message]], ModelResponse] = lambda _: answer(LONG),
        name: str = "server",
        tokens_per_byte: float = 0.3,
    ) -> None:
        self.info = ModelInfo(name=name, base_url="http://server")
        self.context_tokens = context_tokens
        self.requests: list[tuple[Message, ...]] = []
        self.summary_requests: list[str] = []
        self.summary: str | BaseException = "- They talked."
        self.summary_ends = "stop"
        self.loses_messages = False
        self._reply = reply
        self._rate = tokens_per_byte

    def limits(self) -> ModelLimits:
        return ModelLimits(context_tokens=self.context_tokens, can_think=True)

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool],
        *,
        max_tokens: int,
        think: bool | None = None,
    ) -> ModelResponse:
        tokens = int(request_size(messages, tools) * self._rate)
        assert tokens + max_tokens <= self.context_tokens
        if messages[0].content == INSTRUCTIONS:
            assert think is False
            self.summary_requests.append(messages[1].content)
            if isinstance(self.summary, BaseException):
                raise self.summary
            reply = answer(self.summary, self.summary_ends)
        else:
            assert think is None
            self.requests.append(tuple(messages))
            reply = self._reply(messages)
        if self.loses_messages:
            tokens //= 2
        return reply.model_copy(update={"usage": Usage(input_tokens=tokens, output_tokens=5)})


@tool
def read(name: str) -> str:
    """Read a text."""
    return f"{name}: {LONG}"


def make_agent(server: Server, store: MemoryStore | None = None) -> Agent:
    return Agent(server, store or MemoryStore(), system_prompt="Be brief.", tools=[read])


def chat(agent: Agent, context: Context, *texts: str) -> list[AgentResponse]:
    responses = [agent.run(text, context) for text in texts]
    assert {r.stop_reason for r in responses} == {StopReason.ANSWERED}
    return responses


def sent_text(messages: Sequence[Message]) -> str:
    return "\n".join(message.content for message in messages)


def check_calls(messages: Sequence[Message]) -> None:
    """Every tool call is followed by its results, and every result has its call."""
    waiting: list[ToolCall] = []
    for message in messages:
        if message.role == "tool":
            assert message.tool_call_id == waiting.pop(0).id
        else:
            assert not waiting
        if message.role == "assistant":
            waiting = list(message.tool_calls)
    assert not waiting


@pytest.mark.parametrize("context_tokens", [3000, 8000, 20_000])
def test_a_chat_much_longer_than_the_context_keeps_what_the_user_said(context_tokens: int) -> None:
    server, store = Server(context_tokens), MemoryStore()
    agent = make_agent(server, store)
    context = agent.new_context()

    chat(agent, context, "I'm allergic to shellfish. The code is QX-4471.", "Why?")
    questions = [f"Question {number}?" for number in range(context_tokens // 150)]
    responses = chat(agent, context, *questions)

    assert request_size(context.messages) * 0.3 > 1.5 * context_tokens
    assert "allergic to shellfish. The code is QX-4471" in sent_text(context.messages)
    for request, question in zip(server.requests[2:], questions, strict=True):
        assert request[0].content == "Be brief."
        assert request[-1].content == question
    assert any("older messages to make space" in r.notice for r in responses)
    kept = sent_text(server.requests[-1])
    assert "shellfish" in kept
    assert "QX-4471" in kept
    assert agent.load(context.id).sent == context.sent
    assert agent.load(context.id).messages == context.messages


def test_a_message_is_summarized_only_once_and_from_the_original() -> None:
    server = Server(8000)
    agent = make_agent(server)
    context = agent.new_context()

    chat(agent, context, *(f"Question {number}?" for number in range(40)))

    assert len(server.summary_requests) > 2
    for request in server.summary_requests:
        assert request.startswith("<chat>\nUser: Question ")
        assert request.count("User: ") == request.count("Assistant: ")
    assert not any(SUMMARY_TITLE in request for request in server.summary_requests)
    for number in range(40):
        assert sum(f"Question {number}?" in text for text in server.summary_requests) <= 1


def test_old_tool_results_go_first_and_need_no_model() -> None:
    def reply(messages: Sequence[Message]) -> ModelResponse:
        is_question = messages[-1].role == "user"
        return ask_tools(call("read", '{"name": "a"}')) if is_question else answer("Done")

    server = Server(5000, reply)
    agent = make_agent(server)

    responses = chat(agent, agent.new_context(), *(f"Read {number}" for number in range(12)))

    results = [m.content for m in server.requests[-1] if m.role == "tool"]
    assert results[0] == RESULT_REMOVED
    assert results[-1] == f"a: {LONG}"
    assert server.summary_requests == []
    assert all(response.notice == "" for response in responses)


def test_one_long_run_with_many_tools_keeps_the_request() -> None:
    rounds = 40

    def reply(messages: Sequence[Message]) -> ModelResponse:
        check_calls(messages)
        assert messages[1].content == "Compare all texts"
        if len(server.requests) > rounds:
            return answer("Done")
        name = json.dumps({"name": f"text-{len(server.requests)}"})
        return ask_tools(call("read", name, "a"), call("read", name, "b"))

    server = Server(6000, reply)
    response = make_agent(server).run("Compare all texts")

    assert response.text == "Done"
    assert response.model_calls == rounds + 1
    assert len(response.messages) == 2 + 3 * rounds


def test_a_smaller_model_can_continue_a_chat() -> None:
    store = MemoryStore()
    large = make_agent(Server(100_000, name="large"), store)
    context = large.new_context()
    chat(large, context, "My code is QX-4471.", *(f"Question {n}?" for n in range(30)))
    assert context.summaries == ()

    small = make_agent(Server(4000, name="small", tokens_per_byte=0.45), store)
    context = small.load(context.id)
    chat(small, context, "What is my code?")

    assert context.summaries
    assert context.messages[1].content == "My code is QX-4471."


def test_a_message_larger_than_the_new_model_is_shortened_for_the_summary() -> None:
    store = MemoryStore()
    large = make_agent(Server(100_000, name="large"), store)
    context = large.new_context()
    chat(large, context, "My code is QX-4471. " + "word " * 10_000, "Thanks")

    server = Server(4000, name="small", tokens_per_byte=0.5)
    small = make_agent(server, store)
    context = small.load(context.id)
    chat(small, context, "What is my code?")

    assert "QX-4471" in sent_text(server.requests[-1])
    assert "[...]" in "".join(server.summary_requests)


def test_what_was_learned_about_a_model_is_not_used_for_another_one() -> None:
    meter = Context("Be brief.").meter
    meter.use_model("large")
    meter.learn(1000, 0, 250)
    assert meter.tokens(1000) == 250

    meter.use_model("small")

    assert meter.tokens(1000) == 500


def test_a_shorter_context_is_not_taken_for_lost_messages() -> None:
    context = Context("Be brief.")
    context.meter.learn(1000, 0, 300)
    assert context.meter.lost_tokens(1000, 0, 299)

    context.reduce(Reduction(results={}))

    assert not context.meter.lost_tokens(1000, 0, 299)


def test_the_request_stays_between_an_old_chat_and_a_long_run() -> None:
    rounds = 60

    def reply(messages: Sequence[Message]) -> ModelResponse:
        if messages[-1].content.startswith("Question"):
            return answer(LONG)
        assert "Compare all texts" in [m.content for m in messages]
        check_calls(messages)
        if len(server.requests) > rounds:
            return answer("Done")
        return ask_tools(call("read", '{"name": "a"}'))

    server = Server(6000, reply)
    agent = make_agent(server)
    context = agent.new_context()

    chat(agent, context, *(f"Question {n}?" for n in range(4)), "Compare all texts")

    parts = [m.content.split("\n")[0] for m in server.requests[-1]]
    request = parts.index("Compare all texts")
    assert SUMMARY_TITLE in parts[:request]
    assert SUMMARY_TITLE in parts[request:]


def test_a_nearly_full_context_is_not_summarized_after_every_message() -> None:
    # The instructions alone are larger than the target, so there is never enough space.
    server = Server(8000, lambda _: answer("Yes."))
    instructions = "Be brief. " * 1100
    agent = Agent(server, MemoryStore(), system_prompt=instructions)

    chat(agent, agent.new_context(), *(f"Question {number}?" for number in range(120)))

    assert 1 <= len(server.summary_requests) < 20


def test_a_tool_result_that_is_too_long_is_cut_and_the_model_knows() -> None:
    @tool
    def read_book() -> str:
        """Read a book."""
        return "Chapter. " * 10_000

    def reply(messages: Sequence[Message]) -> ModelResponse:
        return answer("Done") if messages[-1].role == "tool" else ask_tools(call("read_book"))

    server = Server(4000, reply)
    agent = Agent(server, MemoryStore(), system_prompt="Be brief.", tools=[read_book])
    response = agent.run("Read the book")

    assert response.text == "Done"
    assert server.requests[-1][-1].content.endswith(RESULT_CUT)
    assert len(server.requests[-1][-1].content) > 1000
    assert response.messages[2].content == "Chapter. " * 10_000


def test_a_request_that_is_too_long_is_refused_and_the_chat_still_works() -> None:
    server, store = Server(4000), MemoryStore()
    agent = make_agent(server, store)
    context = agent.new_context()
    chat(agent, context, "Hello")

    response = agent.run("word " * 10_000, context)

    assert response.stop_reason is StopReason.TOO_LONG
    assert "too long for server" in response.text
    assert len(server.requests) == 1
    chat(agent, context, "Hello again")
    assert PART_DROPPED in server.requests[-1][-2].content
    assert agent.load(context.id).sent == context.sent


def test_a_server_that_leaves_out_messages_is_noticed() -> None:
    server, store = Server(20_000), MemoryStore()
    agent = make_agent(server, store)
    context = agent.new_context()
    chat(agent, context, "One", "Two", "Three")

    server.loses_messages = True
    response = agent.run("Four", context)

    assert response.stop_reason is StopReason.MODEL_FAILED
    assert "left out a part of the chat" in response.text


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), ModelError("offline")])
def test_a_summary_that_fails_changes_nothing(stop: BaseException) -> None:
    server, store = Server(5000), MemoryStore()
    agent = make_agent(server, store)
    context = agent.new_context()
    server.summary = stop
    response = agent.run("Question?", context)
    while response.stop_reason is StopReason.ANSWERED:
        response = agent.run("Question?", context)

    assert response.stop_reason in (StopReason.CANCELLED, StopReason.MODEL_FAILED)
    assert context.summaries == ()
    server.summary = "- They talked."
    chat(agent, context, "Again?")
    assert context.summaries


def test_a_crash_during_a_summary_only_repeats_the_summary() -> None:
    class Crash(BaseException):
        pass

    server, store = Server(5000), MemoryStore()
    agent = make_agent(server, store)
    context = agent.new_context()
    server.summary = Crash()
    with pytest.raises(Crash):
        for _ in range(50):
            agent.run("Question?", context)

    server.summary = "- They talked."
    response = agent.resume(context.id)

    assert response is not None
    assert response.stop_reason is StopReason.ANSWERED
    summarized = sum(s.last - s.first + 1 for s in agent.load(context.id).summaries)
    assert response.notice == f"I summarized {summarized} older messages to make space."
    assert agent.load(context.id).summaries[0].first == 1


def test_the_notes_of_the_model_go_before_the_words_of_the_user() -> None:
    server = Server(4000)
    server.summary = "- " + "Not important. " * 60
    agent = make_agent(server)
    context = agent.new_context()

    responses = chat(agent, context, "I'm left-handed.", *(f"Why {n}?" for n in range(60)))

    assert context.summaries[0].text == ""
    assert context.summaries[-1].text
    assert "I'm left-handed." in sent_text(server.requests[-1])
    assert not any("no longer fits" in response.notice for response in responses)
    counted = [int(n) for r in responses for n in re.findall(r"summarized (\d+) older", r.notice)]
    assert sum(counted) == sum(s.last - s.first + 1 for s in context.summaries)


def test_the_oldest_words_are_dropped_in_the_end_and_the_user_is_told() -> None:
    server = Server(4000)
    agent = make_agent(server)
    context = agent.new_context()

    texts = [" ".join(f"Item {n}-{k} is important." for k in range(9)) for n in range(80)]
    responses = chat(agent, context, *texts)

    assert context.summaries[0].is_empty
    assert not context.summaries[-1].is_empty
    assert any("no longer fits. Consider a new chat" in r.notice for r in responses)
    assert sent_text(server.requests[-1]).count(PART_DROPPED) == 1


def test_an_empty_summary_is_tried_again_and_the_words_of_the_user_stay() -> None:
    server = Server(5000)
    server.summary = ""
    agent = make_agent(server)
    context = agent.new_context()

    chat(agent, context, "I'm left-handed.", *(f"Question {n}?" for n in range(12)))

    assert server.summary_requests[0] == server.summary_requests[1]
    assert "I'm left-handed." in context.summaries[0].words


def test_a_summary_that_is_cut_off_loses_only_its_last_line() -> None:
    server = Server(5000)
    server.summary, server.summary_ends = "- One.\n- Tw", "length"
    agent = make_agent(server)
    context = agent.new_context()

    chat(agent, context, *(f"Question {n}?" for n in range(12)))

    assert context.summaries[-1].text == "- One."


def test_summaries_count_as_used_tokens() -> None:
    server, store = Server(5000), MemoryStore()
    agent = make_agent(server, store)
    context = agent.new_context()
    response = chat(agent, context, "Question?")[0]
    while not server.summary_requests:
        response = chat(agent, context, "Question?")[0]

    assert response.model_calls == 1
    assert response.usage.output_tokens == 5 * (1 + len(server.summary_requests))


@pytest.mark.parametrize("context_tokens", [4096, 16_384, 131_072])
def test_all_sizes_follow_the_context_of_the_model(context_tokens: int) -> None:
    budget = Budget(ModelLimits(context_tokens=context_tokens))

    assert budget.reply == context_tokens // 4
    assert budget.reply + budget.most == context_tokens
    assert budget.target < budget.start < budget.most
    assert budget.block <= 3000


@pytest.mark.parametrize(
    ("text", "summary", "expected"),
    [
        ("I like tea. Is it hot?", "", ["I like tea."]),
        (
            "Does the train at 14:32 stop?",
            "They asked about a train",
            ["Does the train at 14:32 stop?"],
        ),
        ("Does the train at 14:32 stop?", "The train at 14:32", []),
        ("Is 1,850 enough?", "Budget: 1850", []),
        ("Is 185 enough?", "Budget: 1850", ["Is 185 enough?"]),
        ("Is QX-4471 right?", "The code is 4471", ["Is QX-4471 right?"]),
        ("¿Es el 14 de marzo? Soy zurdo.", "", ["¿Es el 14 de marzo?", "Soy zurdo."]),
    ],
)
def test_the_words_of_the_user_are_kept(text: str, summary: str, expected: list[str]) -> None:
    assert user_words([text], summary, 1000) == expected


def test_missing_details_go_first_when_there_is_little_room() -> None:
    assert user_words(["I like tea. It costs 12 euros."], "", 20) == ["It costs 12 euros."]


def test_context_command_shows_how_full_the_context_is(tmp_path: Path) -> None:
    server = Server(8000)
    agent = make_agent(server)
    context = agent.new_context()
    chat(agent, context, *(f"Question {number}?" for number in range(20)))
    owner = Approvals("http://unused", tmp_path)

    text = str(run_command("/context", owner, lambda: agent.context_use(context)))

    assert text.startswith("server, context 8,000. Using about ")
    assert "of 6,000 tokens" in text
    use = agent.context_use(context)
    assert use.used_tokens == pytest.approx(  # pyright: ignore[reportUnknownMemberType]
        request_size(context.sent, [read]) * 0.3, abs=5
    )
    assert use.summaries == len(context.summaries) > 0
    assert "in a chat" in str(run_command("/context", owner))


def test_chats_of_the_version_before_can_be_continued() -> None:
    store, chat_id, run_id = MemoryStore(), str(uuid4()), str(uuid4())
    system = {"role": "system", "content": "Be brief."}
    user = {"role": "user", "content": "I am Ana"}
    data: list[tuple[EventType, dict[str, object]]] = [
        (EventType.RUN_STARTED, {"input": "I am Ana", "system_prompt": "Be brief."}),
        (EventType.MODEL_REQUESTED, {"messages": [system, user], "tools": []}),
        (EventType.MODEL_RESPONDED, answer("Hi Ana").model_dump(mode="json")),
        (EventType.RUN_FINISHED, {"text": "Hi Ana"}),
    ]
    for number, (type_, content) in enumerate(data, 1):
        event = {
            "version": 2,
            "time": datetime.now(UTC),
            "context_id": chat_id,
            "run_id": run_id,
            "seq": number,
            "type": type_,
            "data": content,
        }
        store.write(Event.model_validate(event))
    server = Server(8000)
    agent = make_agent(server, store)

    context = agent.load(chat_id)
    chat(agent, context, "Who am I?")

    assert [m.content for m in server.requests[0]] == [
        "Be brief.",
        "I am Ana",
        "Hi Ana",
        "Who am I?",
    ]
    assert {event.version for event in store.events} == {2, EVENT_VERSION}
    assert agent.load(chat_id).messages == context.messages
