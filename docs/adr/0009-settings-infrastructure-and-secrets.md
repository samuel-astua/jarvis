# 0009. Homes for settings, infrastructure and secrets

**Status:** Accepted
**Date:** 2026-12-29

## Context

The owner should be able to change the agent's name, persona and behavior at any time. Infrastructure should be rebuilt from code. The project uses one public repository, so nothing private can be committed.

## Decision

| What | Where |
|---|---|
| Name, persona, voice, languages and preferences | Postgres, edited in the portal, with a change history |
| Default settings, code and infrastructure | This repository |
| Passwords and keys | OpenBao |
| Private values such as addresses and host names | Outside Git, supplied at deploy time |

Code uses neutral names, so renaming the agent needs no code change. Reusable libraries and services can move to their own repositories, decided case by case.

## Considered alternatives

- **All settings in Git:** full history, but every small change would need a commit and a deploy.
- **Everything in the database:** easy to edit, but a new installation could not be rebuilt from code.

## Consequences

- Personal changes apply immediately and can be undone.
- A full rebuild needs three things: this repository, a Postgres backup and the OpenBao backup.
- A new spoken wake word may need its own trained model.
