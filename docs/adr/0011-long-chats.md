# 0011. Long chats

**Status:** Accepted
**Date:** 2026-12-30

## Context

A model gets the whole chat again for every answer, and its context has a maximum size. Above it, some servers remove messages without an error, and the model then invents an answer. In our tests, `granite4:micro` on Ollama did this. The size also changes with the model and with the settings of the server.

## Decision

The agent asks the server for the size of the context, and works out every other size as a share of it. When a chat is nearly full, it makes space in this order:

1. Remove old tool results.
2. Summarize the oldest messages, one block at a time. A summary is never summarized again.
3. Shorten the oldest summaries. What the model wrote goes first, and what the user said goes last. The agent tells the user when it drops their words.

The instructions, the current request and the newest messages always stay. Code, not the model, keeps what the user said next to each summary, word for word. The complete messages stay in the events.

## Considered alternatives

- **Drop the oldest messages:** simple, but everything from the start of a chat is forgotten.
- **One summary that is updated:** what most agents do. In our tests, `lfm3:1.7b` lost dates, a budget and an allergy by the third update.
- **Fixed sizes in the settings:** wrong as soon as the model changes.

## Consequences

- A chat can be continued with a smaller model.
- An answer takes longer when a summary is made first.
- Large blocks give bad summaries with a small model, so a block has a maximum that does not grow with the context.
- A server that does not say its size needs `--context`.
- Saved chats no longer repeat every message for each call to the model. What was sent follows from the events.
