# 0007. Postgres first, Ceph later

**Status:** Accepted
**Date:** 2026-12-29

## Context

Losing one disk or machine should not lose data. Ceph can provide this, but it confirms a write only after its copies are stored, so it needs several machines with fast links between them.

## Decision

We will keep events, memory and settings in Postgres, with continuous backups to another machine and regular restore tests. We will add Ceph only inside one location that has at least three nodes with dedicated disks and a fast network. We will not stretch Ceph across locations.

## Considered alternatives

- **Ceph from the start on one PC:** good practice, but it adds work without protecting against the loss of that PC.
- **Ceph across locations:** every write would wait on the link between them.

## Consequences

- Early data safety depends on backups that we have actually restored.
- The most recent writes can be lost if the PC fails.
- Images, video and other large files will need object storage later. Ceph can provide it once it exists.
