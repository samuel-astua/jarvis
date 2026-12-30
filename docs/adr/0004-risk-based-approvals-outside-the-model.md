# 0004. Risk-based approvals outside the model

**Status:** Accepted
**Date:** 2026-12-29

## Context

Jarvis should do most things alone. A model can make mistakes, and text in an email or web page can try to steer it. Asking about every write would train the owner to approve without reading.

## Decision

We will check every tool call in a permission gate that runs as a separate process from the agent. A tool with no rule is blocked. [ADR 10](0010-tool-gateway.md) describes this gate.

| Level | Applies to |
|---|---|
| Allow | Reading, and small actions that are easy to undo |
| Ask | Deleting, sending, spending, unlocking and changing the system |
| Block | Actions the owner has ruled out, and any change by an agent to its own rules |

Once a run has read untrusted content, any action that sends or changes something needs approval.

An approval covers one exact call and expires, unless the owner chooses to approve in advance (see ADR 10). The owner can approve in the web portal, the desktop app, on the phone or by voice. Every method works for every approval, including spending, unlocking and deleting. Before a voice approval, Jarvis says exactly what it is about to do.

## Considered alternatives

- **Ask before every write:** safer on paper, but it leads to approval fatigue.
- **Require an unlocked device for the riskiest actions:** safer, because a voice can be cloned or played back, but the owner prefers to approve everything hands-free.
- **Let the model judge the risk:** flexible, but the same text that misleads the model could also approve the action.

## Consequences

- A misled model still cannot run a dangerous action alone, unless the owner approved it in advance.
- Every new tool needs a rule before it works.
- If the gate is down, no tools run.
- A cloned, recorded or overheard voice could approve any action. We accept this risk, and the audit log records how each approval was given.
