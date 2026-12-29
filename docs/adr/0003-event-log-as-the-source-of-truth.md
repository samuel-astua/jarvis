# 0003. Event log as the source of truth

**Status:** Accepted
**Date:** 2026-12-29

## Context

A task can wait hours for approval, and the process can stop at any time. Jarvis must continue without repeating an action it already took.

## Decision

We will record every step of a run as an append-only event, and rebuild the state of a run from its events. Each tool call has a unique ID that is also sent to the tool. If a crash leaves the outcome of an action unknown, Jarvis retries only when the tool is marked safe to repeat. Otherwise it checks the real state or asks the owner.

## Considered alternatives

- **Save only the latest state:** less data, but no replay, no history and no way to see what was in progress during a crash.
- **Use a workflow engine such as Temporal:** proven, but it would hide the part of the harness we most want to learn.

## Consequences

- Pause, resume, audit and test replay all use the same records.
- Event formats need versions, because old runs must stay readable.
- Deleting a chat must also delete its events and any memories made from them. Chats are kept until the owner deletes them, with an optional automatic deletion after a set time, such as one year. Raw audio is never stored.
