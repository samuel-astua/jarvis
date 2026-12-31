# Jarvis

A personal voice agent that runs on hardware at home, using local models.

**Status:** early development. The agent answers typed questions, tells the time, reads,
creates and deletes notes, and remembers what matters between chats.

## Goals

- **Local:** speech, reasoning and memory run at home, with no cloud models.
- **Built from scratch:** a custom agent harness, without an agent framework.
- **Safe by default:** every action passes a permission gate, and risky ones need approval.
- **Voice first:** start on a Linux PC, then add the phone and the home.

## Development

You need [uv](https://docs.astral.sh/uv/), [Go](https://go.dev/dl/) and `make`. uv downloads the right
Python version. The
Postgres tests start their own temporary server, and are skipped if Postgres is not installed.

```bash
make check   # formatting, lint, types and tests
make fix     # format the code and fix simple problems
make build   # build the Go programs
```

| Folder | What it is |
|---|---|
| [`agents/harness/`](agents/harness/) | `jarvis-agentic-harness`: the agent and its evals, in Python |
| [`services/tool-gateway/`](services/tool-gateway/) | The gateway for tools, its basic tools and the catalog, in Go |
| [`docs/adr/`](docs/adr/) | The main decisions and their reasons |

`agents/` has agents, and `services/` has programs that run in the background. `apps/`, for what you
open yourself, and `infra/` will follow when they have content.

## Run the agent

The agent needs a model and the tool gateway, each in its own terminal.

**1. The model.** You need [Ollama](https://ollama.com) with a model that can call tools:

```bash
ollama pull lfm3:1.7b
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

This gives the model a context of 16,384 tokens. The agent asks Ollama for the size, so any other size
works too.

**2. The tool gateway.** The first time, prepare it:

```bash
make build
cd services/tool-gateway
cp example.yaml tool-gateway.yaml   # your servers, and the rules of each agent
./bin/tool-gateway key jarvis       # a key for the agent
./bin/tool-gateway serve
```

New tools are blocked until you accept them. In another terminal, look at each one and accept it:

```bash
cd services/tool-gateway
./bin/tool-gateway accept time_get_time notes_read_note notes_create_note notes_delete_note
```

**3. The agent.**

```bash
cd agents/harness
uv run agent "What time is it in Tokyo?"          # one question
uv run agent                                      # a chat
uv run agent --steps "What is in groceries.md?"   # also show each message and tool call
```

The notes are in `services/tool-gateway/notes/`.

### Approve a call

With the rules of `example.yaml`, deleting a note needs your approval. The agent shows the exact call
and waits:

| You type | What happens |
|---|---|
| `yes` or `y` | This call runs, once |
| `always` | This call runs, and the agent never asks you about this tool again |
| `no` or `n` | It does not run |
| Anything else | It does not run, and the agent reads what you typed |

You can also answer in another terminal. The first answer counts:

```bash
./bin/tool-gateway answer
```

A call waits up to 24 hours, also if you restart the agent or the gateway. Continue an agent that
stopped with `uv run agent --resume last`.

### Fewer questions

There are two ways to be asked less. Both are saved, and count in all your chats:

- **`always`** covers one tool of one agent, with any arguments. If the tool changes, you are asked
  again.
- **Auto mode** approves every call that would ask you, for all agents. The agent says when it starts
  that auto mode is on.

In a chat, type `/auto on`, `/auto on 1h` or `/auto off`. The model does not see these commands and
cannot use them. You can also use another terminal:

```bash
./bin/tool-gateway auto on 1h                       # without a time, it stays on until you turn it off
./bin/tool-gateway auto off
./bin/tool-gateway always                           # the tools you always approve
./bin/tool-gateway forget jarvis notes_delete_note  # ask again
```

Blocked tools never run, and after untrusted text you are still asked (see [Tools](#tools)). With auto
mode, a mistake of the model can delete something without a question, so prefer a time limit.

### More than one user

Add names to `users` in `tool-gateway.yaml` and restart the gateway. Each user has a key, their own
auto mode and their own `always` list. A chat belongs to the user who started it, and only they can
approve its calls. Without a name, you are `owner`:

```bash
uv run agent --user ana
./bin/tool-gateway -user ana answer
```

This keeps preferences apart, but it is not a login: a user of this computer who can read the key files
can act as any of these users.

## Tools

```bash
./bin/tool-gateway catalog   # the servers that exist, and which ones are on
./bin/tool-gateway tools     # the tools they offer, and who may use them
```

- **Rules** are in `tool-gateway.yaml`, for each agent and tool: `allow`, `ask` or `block`. Without a
  rule, a tool is blocked. Changes work at once.
- **A tool that changes** is blocked until you accept it again.
- **Untrusted text:** after a chat reads something that others can write, such as a web page, every
  tool that changes or sends something needs your approval in that chat, also with auto mode or
  `always`.
- **The log** of all calls, with their arguments and why they ran, is `services/tool-gateway/state/calls.jsonl`.
  Git ignores it.

### Add a tool server

Only the basic servers, time and notes, are part of this repository. Every other MCP server lives in
its own repository and runs on its own. The gateway reaches it over HTTPS:

1. Add it to [`catalog.yaml`](services/tool-gateway/catalog.yaml) with its description and repository.
2. Add its `url`, and a `key_file` if it needs one, under `servers` in `tool-gateway.yaml`.
3. Add rules for its tools, restart the gateway and accept the tools.

The server must support the MCP "Streamable HTTP" transport, which streams with SSE. The older
transport that only uses SSE is not supported.

## Long chats

A model can only read a limited amount of text at once: its context. When a chat is nearly full, the
agent makes space. It removes old tool results first, and then replaces the oldest messages with
summaries. It keeps what you said word for word next to them, and drops that last. If it has to, it
tells you.

- All sizes follow the model that you use. You can continue a chat with another model, also a smaller
  one.
- In a chat, `/context` shows how full it is.
- `--context 8000` uses less than the server allows, which can be faster. A server that does not say its
  size, unlike Ollama, needs this option.
- A message that is too long for the model is refused.

The saved chat always has the complete messages. See [the decision](docs/adr/0011-long-chats.md).

## Use a larger model

Any server with an OpenAI-style API works. Most of them do not say how large the context is, so set it:

```bash
export JARVIS_MODEL_KEY=...   # only if the server needs a key. It is never saved
uv run agent --url https://models.example/v1 --model NAME --context 128000 --large-model \
  --embedding-url http://127.0.0.1:11434/v1
```

- Your messages, your memories and the results of tools go to that server.
- **`--large-model`** is for a model that is good with tools and long texts. It reads a whole chat at once
  to find what to remember, and it can search your memories when not all of them fit. Without
  this option, the model gets many small questions instead, which small models answer better.
- **`--embedding-url`** keeps the embedding model on your computer, for a server that has none.
- Models that think need space for it. Use a context of at least 32,000 tokens.

## Memory

The agent remembers things between chats, in your own words:

- **You ask for it:** "Remember that I'm allergic to shellfish", "Recuerda que…" or "Lembra-te de que…".
- **It matters in the chat:** when you work on something of your own, such as a move or an exam, the
  agent saves what belongs to it. It does this when you pause for two minutes or leave, and tells you.
  Remarks such as "I have the flu" are not saved.

It uses a small embedding model to find memories in any language. Without it, it uses keywords:

```bash
ollama pull embeddinggemma-2:270m-q8_0-text
```

| In a chat, type | What happens |
|---|---|
| `/memories` | Lists your memories. `/memories all` also shows old ones |
| `/remember I'm left-handed` | Saves this |
| `/forget 3` | Deletes memory 3. The saved chats that mention it do not change |
| `/correct 3 I'm right-handed` | Changes its words |
| `/always 3` | Sends it to the model in every chat. `/always 3 off` stops this |
| `/undo` | Takes back what was saved last by itself |

A memory with a date, such as "I'm in a cast until 10 February", is kept after that date, and the agent
knows that it is over. If something it noticed has no date, the agent asks you after some time if it is
still true. Until you answer, it does not use it. Passwords, PINs and card numbers are never saved, and neither is anything from a chat that
read untrusted text, unless you ask.

Memories are in `agents/harness/logs/memory/`, or in Postgres with your chats, for each user.
With a larger model, add `--large-model` (see [Use a larger model](#use-a-larger-model)). `--no-memory`
turns all of this off. See [the decision](docs/adr/0012-memory-between-chats.md).

## Limits and saved chats

Each tool has a time limit of 30 seconds, which `--tool-timeout` changes. A run has no limit unless
you set one with `--max-seconds` or `--max-tokens`.

Each chat is saved in `agents/harness/logs/`, one JSON object per line. The files contain full
conversations. Git ignores the folder. A saved chat can be continued, even after a crash:

```bash
uv run agent --list                        # the saved chats
uv run agent --resume last                 # finish the last run if needed, then keep chatting
uv run agent --resume CHAT_ID "And now?"   # one more question in a saved chat
```

Finished tools never run again. If a tool was running when the agent stopped, the agent repeats the
call, and the gateway returns the result it already has.

### Save chats in Postgres

Files are the default and need no setup. Use Postgres when several programs or machines need the same
chats. Create a database and give the agent its address; it creates the table itself:

```bash
createdb jarvis
export JARVIS_DATABASE_URL=postgresql:///jarvis
uv run agent "What time is it in Tokyo?"
```

Chats saved in files do not move to Postgres. Use `unset JARVIS_DATABASE_URL` to go back to files.

## Measure the agent

Evals are tasks with a known correct result, written in YAML or JSON. This prints a score:

```bash
cd agents/harness
make -C ../.. build
uv run evals run evals/basic.yaml
```

See [how to write and compare evals](agents/harness/evals/README.md).

## License

[Apache 2.0](LICENSE)
