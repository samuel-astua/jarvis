"""The agent as we use it: its instructions and its tools.

The command line and the evals both use this, so the evals test the real agent.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from jarvis_harness.agent import NO_LIMITS, Agent, RunLimits
from jarvis_harness.events import EventStore
from jarvis_harness.model import Model
from jarvis_harness.tools import DEFAULT_TIMEOUT_SECONDS, get_time_tool, read_note_tool

SYSTEM_PROMPT = (
    "You are a helpful agent. Use a tool only when it is needed. "
    "If required information is missing, ask for it. If you cannot do something, say so. "
    "Never invent information. Keep answers short and use the language of the user."
)


def create_agent(
    model: Model,
    store: EventStore,
    *,
    notes: Path,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    tool_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    limits: RunLimits = NO_LIMITS,
) -> Agent:
    return Agent(
        model,
        store,
        system_prompt=SYSTEM_PROMPT,
        tools=[get_time_tool(now), read_note_tool(notes)],
        tool_timeout_seconds=tool_timeout_seconds,
        limits=limits,
    )
