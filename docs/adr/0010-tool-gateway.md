# 0010. One gateway for all tools

**Status:** Accepted
**Date:** 2026-12-29

## Context

ADR 4 puts a permission gate between the agent and its tools. If the agent asks the gate and then runs the tool itself, a mistake in the agent can skip the gate. Each agent would also need the access and the passwords of every tool. We expect several agents, and tools that are added often.

## Decision

The gate is a small MCP gateway, `tool-gateway`, and the only way to reach tools. Agents connect to it, and it connects to the MCP servers that hold the tools.

- **Tools are found automatically, but not trusted automatically.** A new tool is blocked until the owner accepts it. If its definition changes, it is blocked again.
- **Each agent has its own key and its own rules:** allow, ask or block. A tool without a rule is blocked.
- **The owner answers approvals** in the agent's prompt or with a command. Only a clear yes approves. Agent keys cannot approve anything.
- **Every call is logged** before it runs. If it cannot be logged, it does not run.

We write it ourselves in Go, and use the official Go library only for the MCP protocol.

## Considered alternatives

- **The agent asks the gate, then runs the tool:** simpler, but the agent could skip the gate and would hold every password.
- **An existing MCP gateway, such as ContextForge:** more features, but far more than we need, and it hides the part we want to learn.
- **Write the MCP protocol ourselves:** more to learn, but slower and more likely to fail with other servers.

## Consequences

- No tool works while the gateway is down. The agent can still chat.
- The gateway can reach everything, so it must stay small and well tested.
- The first version accepts connections only from the same computer.
- The gateway checks what a tool says about itself, not what it really does. A server must still be trusted before it is added.
