# 0002. Large models by default, behind our own AI gateway

**Status:** Accepted
**Date:** 2026-12-29, changed on 2026-12-31: large models are now the default, before it was local ones

## Context

Jarvis handles personal data, so it would be best if prompts stayed at home. But in our tests, the small models that run on a laptop missed about a quarter of what matters and changed facts, while large models hardly made these mistakes (see [ADR 12](0012-memory-between-chats.md)). Models and the programs that run them change often.

## Decision

We build for large models with an OpenAI-style API. Such a model can run at home, if the computer is strong enough, or at a provider.

- **The user chooses the model and its server.** There is no default for them, so nothing is sent to a server that the user did not choose.
- **`--small-model`** uses a small model on this computer, with Ollama. Then all prompts stay at home.
- **Embeddings run on this computer** by default, also with a large model.

Every model call will go through a small gateway that we write in Go. The gateway handles routing, limits and logging. Until it exists, the harness calls the model server directly.

Claude Code is not a model behind the gateway. Jarvis can launch it as a separate agent (see [ADR 0008](0008-a2a-between-agents.md)).

## Considered alternatives

- **Call the model runner directly forever:** simpler, but every client would need its own limits, logs and cloud rules.
- **Use an existing gateway such as LiteLLM:** faster to start, but building this part is a learning goal.
- **Small local models by default:** this was our first decision. Nothing leaves home, but they need more code and still make more mistakes.

## Consequences

- Models and runners can change without changing the agents.
- With a model at a provider, messages, memories and the results of tools leave home. The user must trust the provider.
- There will be one place to limit and check what goes to a provider.
- Small models are weaker, so what `--small-model` offers must be tested on its own.
- The gateway is a single point of failure for every agent.
