# 0006. One Kubernetes cluster per place

**Status:** Accepted
**Date:** 2026-12-29

## Context

Jarvis should be reachable from anywhere and may later run in more than one location. Kubernetes stores its state in etcd, which needs fast and stable links between its servers.

## Decision

We will run one Kubernetes cluster in each location, starting with a single k3s node, and copy data between locations in the background. Images are built for x86 and ARM. Early harness work runs as plain processes, without Kubernetes.

## Considered alternatives

- **One cluster across all locations:** a single view of everything, but a slow or broken link could stop the whole cluster.
- **No Kubernetes:** simpler for one machine, but Kubernetes is a goal of the project and helps when more nodes arrive.

## Consequences

- Each location keeps working when the link to the others is down.
- A single node gives restarts but no failover. Jarvis is unavailable when that node loses power or internet, until a second location exists.
- Moving work between locations must be designed later.
