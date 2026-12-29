# 0008. A2A between agents

**Status:** Accepted
**Date:** 2026-12-29

## Context

Jarvis will grow from one agent into teams of agents, and should also be able to use outside agents such as Claude Code.

## Decision

We will start with one main agent that can delegate. Agents will talk to each other through the A2A protocol, and to tools through MCP. An outside agent without A2A support gets a small adapter. A delegated agent has its own limits and never has more permission than the agent that called it. We add a specialist agent only when tests show that it helps.

## Considered alternatives

- **Function calls inside one process:** simpler and faster, but outside agents would need a second approach.
- **A message system such as NATS:** good for many services, but it does not define how agents describe or track tasks. We can still add one underneath later.
- **A swarm from the start:** appealing, but failures are hard to trace before a single agent works well.

## Consequences

- Our own agents and outside agents are used in the same way.
- A2A adds a network call and more setup, even between two local agents.
- Every agent needs its own identity, so that permissions and logs stay clear.
