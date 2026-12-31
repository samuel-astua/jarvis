# 0010. One gateway for all tools

**Status:** Accepted
**Date:** 2026-12-29

## Context

ADR 4 puts a permission gate between the agent and its tools. If the agent asks the gate and then runs the tool itself, a mistake in the agent can skip the gate. Each agent would also need the access and the passwords of every tool. We expect several agents, and tools that are added often.

## Decision

The gate is a small MCP gateway, `tool-gateway`, and the only way to reach tools that work outside the agent. Agents connect to it, and it connects to the MCP servers that hold the tools.

- **Tools are found automatically, but not trusted automatically.** A new tool is blocked until the owner accepts it. If its definition changes, it is blocked again.
- **Each agent has its own key and its own rules:** allow, ask or block. A tool without a rule is blocked.
- **Users answer approvals** in the agent's prompt or with a command. A yes approves only that exact call, once. Agent keys cannot approve anything. A request waits up to 24 hours, and an approved call must run within 10 minutes.
- **A user can approve in advance.** `always` covers one tool of one agent, until the tool changes. Auto mode covers everything that would ask. Both belong to one user and count in all of their chats. Neither can run a blocked tool, and only a user's key can change them.
- **A chat belongs to the first user who claims it** with their key. Only that user can approve its calls. For a chat that nobody claimed, the gateway always asks.
- **Every call has an ID.** If the agent repeats a call after a crash, the gateway recognizes it and does not run it twice.
- **Untrusted text raises the level.** After a chat reads text that others can write, every tool that is not read-only needs approval in that chat, and approvals in advance do not count.
- **Every call is logged** before it runs. If it cannot be logged, it does not run.

Two kinds of tool servers exist, and all of them are listed in a catalog in this repository:

| | Where the code is | How the gateway reaches it |
|---|---|---|
| Basic: time and notes | Next to the gateway | The gateway starts it and talks over stdio |
| All others | In their own repository | It runs on its own, and the gateway connects over HTTPS |

One exception: the tools for the memory are a part of the agent, because they only work with what the user said (see [ADR 12](0012-memory-between-chats.md)). They have the label `memory`, which only our own code can set.

We write it ourselves in Go, and use the official Go library only for the MCP protocol.

## Considered alternatives

- **The agent asks the gate, then runs the tool:** simpler, but the agent could skip the gate and would hold every password.
- **An existing MCP gateway, such as ContextForge:** more features, but far more than we need, and it hides the part we want to learn.
- **Start every server from the gateway:** one place to run everything, but the gateway would need the code, the passwords and the access of each server on its own machine.
- **Auto mode for each agent or chat:** a smaller risk, but the owner wants one switch for everything they do.
- **Write the MCP protocol ourselves:** more to learn, but slower and more likely to fail with other servers.

## Consequences

- No tool works while the gateway is down. The agent can still chat.
- The gateway can reach everything, so it must stay small and well tested.
- With auto mode, a misled or mistaken model can delete or send something without a question. We accept this. It can have a time limit, and the log says why each call ran.
- The first version accepts connections only from the same computer.
- The gateway checks what a tool says about itself, not what it really does. A server must still be trusted before it is added.
- A read-only tool can still leak data through its arguments, such as a web address. We must decide about this before we add web tools.
- The keys and requests are files on this computer. Any program that runs as the same user can read them, so a shell for agents needs its own user or sandbox.
- For remote servers, we use the current MCP transport, "Streamable HTTP". It streams with SSE, but it is not the old transport that only uses SSE.
