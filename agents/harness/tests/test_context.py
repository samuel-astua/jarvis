import pytest
from fakes import call
from pydantic import TypeAdapter

from jarvis_harness.context import (
    PART_DROPPED,
    SUMMARY_TITLE,
    Context,
    Reduction,
    Summary,
    format_summaries,
)
from jarvis_harness.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
)


def result(id_: str) -> ToolMessage:
    return ToolMessage(tool_call_id=id_, name="ping", content="pong")


def test_starts_with_the_system_prompt() -> None:
    assert Context("Be brief.").messages == (SystemMessage(content="Be brief."),)


def test_a_second_system_message_is_refused() -> None:
    with pytest.raises(ValueError, match="set once"):
        Context("Be brief.").add(SystemMessage(content="Be long."))


def test_every_tool_call_needs_a_result_before_the_next_message() -> None:
    context = Context("")
    context.add(AssistantMessage(tool_calls=(call("ping", id_="1"), call("ping", id_="2"))))
    context.add(result("2"))

    with pytest.raises(ValueError, match="needs a result"):
        context.add(UserMessage(content="Hi"))

    context.add(result("1"))
    context.add(UserMessage(content="Hi"))
    assert context.open_calls == ()


def test_a_result_needs_an_open_call() -> None:
    with pytest.raises(ValueError, match="No open tool call"):
        Context("").add(result("1"))


def test_call_ids_must_be_different() -> None:
    with pytest.raises(ValueError, match="must be different"):
        Context("").add(AssistantMessage(tool_calls=(call("a"), call("b"))))


def test_context_prints_as_a_readable_conversation() -> None:
    context = Context("Be brief.")
    context.add(UserMessage(content="Hi"))
    context.add(AssistantMessage(reasoning="Hmm", tool_calls=(call("ping", '{"x": 1}'),)))
    context.add(ToolMessage(tool_call_id="a", name="ping", content="broken", is_error=True))

    assert str(context) == (
        "[system]\nBe brief.\n\n[user]\nHi\n\n"
        '[assistant]\n(reasoning) Hmm\n-> ping({"x": 1})\n\n[tool error: ping]\nbroken'
    )


def test_messages_survive_a_trip_through_json() -> None:
    messages: list[Message] = [
        SystemMessage(content="s"),
        UserMessage(content="¿Qué tal?"),
        AssistantMessage(content="a", reasoning="r", tool_calls=(call("ping"),)),
        result("a"),
    ]
    adapter = TypeAdapter[list[Message]](list[Message])

    assert adapter.validate_json(adapter.dump_json(messages)) == messages


def test_a_new_summary_takes_the_place_of_the_ones_inside_it() -> None:
    context = Context("Be brief.")
    context.add(UserMessage(content="a"))
    context.add(UserMessage(content="b"))
    context.add(UserMessage(content="c"))
    context.reduce(Reduction(summary=Summary(first=3, last=3, text="Notes")))

    context.reduce(Reduction(summary=Summary(first=2, last=3)))

    assert context.summaries == (Summary(first=2, last=3),)
    assert [m.content for m in context.sent[:2]] == ["Be brief.", "a"]
    assert PART_DROPPED in context.sent[2].content
    assert len(context.messages) == 4


def test_summaries_that_follow_each_other_do_not_repeat_the_headings() -> None:
    summaries = [
        Summary(first=1, last=2, words=("a",)),
        Summary(first=3, last=4, words=("b",)),
        Summary(first=5, last=6, text="Notes", words=("c",)),
    ]

    expected = [SUMMARY_TITLE, "The user said:", "- a", "- b", "Notes", "The user said:", "- c"]
    assert format_summaries(summaries).splitlines() == expected
