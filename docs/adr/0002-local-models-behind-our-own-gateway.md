# 0002. Local models behind our own AI gateway

**Status:** Accepted
**Date:** 2026-12-29

## Context

Jarvis handles personal data, so prompts should stay at home by default. Some tasks may still need a stronger cloud model later. Local models and the programs that run them change often.

## Decision

We will run existing open models locally, starting with Ollama as the model runner. Every model call will go through a small gateway that we write in Go and that offers an OpenAI-style API. The gateway handles routing, limits, logging and any cloud access. Cloud models are off by default and are enabled per use case. Until the gateway exists, the harness calls Ollama directly through the same style of API.

Claude Code is not a model behind the gateway. Jarvis can launch it as a separate agent (see [ADR 0008](0008-a2a-between-agents.md)).

## Considered alternatives

- **Call the model runner directly forever:** simpler, but every client would need its own limits, logs and cloud rules.
- **Use an existing gateway such as LiteLLM:** faster to start, but building this part is a learning goal.
- **Cloud models by default:** better answers today, but personal data would leave home.

## Consequences

- Models and runners can change without changing the agents.
- There is one place to enforce and audit cloud use.
- Local models are weaker, so tasks must be tested against them.
- The gateway is a single point of failure for every agent.
