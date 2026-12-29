# 0004. Risk-based approvals outside the model

**Status:** Accepted
**Date:** 2026-12-29

## Context

Jarvis should do most things alone. A model can make mistakes, and text in an email or web page can try to steer it. Asking about every write would train the owner to approve without reading.

## Decision

We will check every tool call in a permission gate that runs as a separate process from the agent. A tool with no rule is blocked.

| Level | Applies to |
|---|---|
| Allow | Reading, and small actions that are easy to undo |
| Ask | Deleting, sending, spending, unlocking and changing the system |
| Block | Actions the owner has ruled out, and any change by an agent to its own rules |

Once a run has read untrusted content, any action that sends or changes something needs approval.

An approval covers one exact call and expires. The owner can approve in the web portal, the desktop app, on the phone or by voice. Each rule states which of these methods it accepts, because a voice can be cloned or played back.

## Considered alternatives

- **Ask before every write:** safer on paper, but it leads to approval fatigue.
- **Let the model judge the risk:** flexible, but the same text that misleads the model could also approve the action.

## Consequences

- A misled model still cannot run a dangerous action alone.
- Every new tool needs a rule before it works.
- If the gate is down, no tools run.
- Approval by voice is convenient but proves less than an unlocked device.
