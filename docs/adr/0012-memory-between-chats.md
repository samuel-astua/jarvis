# 0012. Memory between chats

**Status:** Accepted
**Date:** 2026-12-30

## Context

The agent should know in a new chat what matters from earlier ones. Small local models are bad at deciding what matters: in our tests, `lfm3:1.7b` picked the right sentences in 44% of the cases when it got a whole chat and one instruction. They also change facts when they write them again.

## Decision

Something is saved in two cases only:

- **The user asks**, for example with "remember that…". It is saved at once.
- **It matters in the chat:** the user works on something of their own that takes weeks or months, and the sentence belongs to it. The agent looks for this when the chat pauses. If in doubt, it saves nothing. It tells the user, who can undo it.

How it works:

- Code chooses the sentences that can be facts. The model answers small questions about them with one word. The words of the user are saved unchanged.
- A memory with a date is kept and used after the date too. Code tells the model when the date has passed, because small models are bad at comparing dates.
- If a noticed memory has no date, the agent asks "Is this still true?" after two weeks to six months, and waits twice as long after each "yes". Until the user answers, the model does not get the memory. What the user asked to remember is never checked.
- All memories go to the model, next to the request, if they fit in a tenth of the context. Otherwise an embedding model chooses the best ones, or keywords if that model is not available.
- A new memory can replace an older one, which stays in the history.
- Passwords, PINs and card numbers are refused. From a chat that read untrusted text, only what the user asks for is saved.
- The model has no tool for the memory and never sees the commands for it.
- Memories are part of the agent, kept for each user in files or Postgres. The event log has only their numbers. A forgotten memory can still be read in the chat where the user said it, and in answers that used it, until those chats are deleted.

## Considered alternatives

- **A memory tool for the model:** a web page could then tell the model to save something, and small models forget to use it.
- **Save everything and search it:** fills the memory with remarks such as "I have the flu".
- **Summaries of the user written by the model:** in our tests, small models lost or changed facts.
- **A vector database:** a personal memory has hundreds of facts, not millions. Comparing them all is fast enough.

## Consequences

- Something said only once in passing, even an allergy, is not saved unless the user asks.
- The model still makes mistakes. In two runs of our test chats, 26 of 27 saves were right, and 5 of 22 important messages were missed. The user can add it with `/remember`.
- Looking through a chat takes up to a minute with a small model. A message of the user goes first.
- `evals/memory.yaml` measures all of this. Run it before changing a model or a question.
