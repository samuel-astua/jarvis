"""The agent as we use it: its instructions and its tools.

The command line and the evals both use this, so the evals test the real agent.
"""

from collections.abc import Sequence

from jarvis_harness.agent import NO_LIMITS, Agent, Recall, RunLimits
from jarvis_harness.compaction import DEFAULT_SHARES, Shares
from jarvis_harness.events import EventStore
from jarvis_harness.model import Model
from jarvis_harness.tools import DEFAULT_TIMEOUT_SECONDS, Owner, Tool, ToolSource

SYSTEM_PROMPT = (
    "You are a helpful agent. Use a tool only when it is needed. "
    "If required information is missing, ask for it. If you cannot do something, say so. "
    "Never invent information. Keep answers short and use the language of the user."
)


def create_agent(
    model: Model,
    store: EventStore,
    *,
    tools: Sequence[Tool] | ToolSource,
    owner: Owner | None = None,
    tool_timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    limits: RunLimits = NO_LIMITS,
    shares: Shares = DEFAULT_SHARES,
    memory: Recall | None = None,
    can_search_memory: bool = False,
) -> Agent:
    return Agent(
        model,
        store,
        system_prompt=SYSTEM_PROMPT,
        tools=tools,
        tool_timeout_seconds=tool_timeout_seconds,
        limits=limits,
        owner=owner,
        shares=shares,
        memory=memory,
        can_search_memory=can_search_memory,
    )
