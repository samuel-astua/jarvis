# Evals

Evals measure how well the real agent works with a real model. Use them to see if a change to a
model, a prompt or a tool helped. The tests in `tests/` are different: they check our code, with a
fake model.

## Run

Choose a model as described in the [main README](../../../README.md), then, in `agents/harness/`:

```bash
make -C ../.. build                                       # the tool gateway
uv run evals run evals/basic.yaml                         # every case, 3 runs each
uv run evals run evals/basic.yaml --case time_tokyo --runs 1
uv run evals run evals/basic.yaml --tag safety --label "new prompt"
uv run evals compare eval-results/OLD.json eval-results/NEW.json
```

Runs that did not pass are printed in full, so you can see whether the agent or the check was wrong.
Results are saved in `eval-results/`, which Git ignores.

Add `--small-model` to test the small model on your computer.

## Suites

| File | What it tests |
|---|---|
| `basic.yaml` | The agent: 19 basic tasks |
| `long-chats.yaml` | 3 chats that are longer than the context. Run it with `--context 4096` |
| `judge.yaml` | The judge: prepared answers with a known verdict |
| `memory.yaml` | The memory. It has its own command, see below |

## Memory

```bash
uv run evals memory evals/memory.yaml                  # everything
uv run evals memory evals/memory.yaml --part saving    # or noticing, secrets, finding, comparing, answering
uv run evals memory evals/memory.yaml --part noticing --chat wedding --pause 10
```

It prints each mistake and these scores. Results with `--small-model`, which is `lfm3:1.7b`, and
`embeddinggemma-2:270m`. This takes about 15 minutes:

| Score | Result |
|---|---|
| Saved and right | 26 of 27, in two runs |
| Needed and saved | 17 of 22, in two runs |
| Kept empty: quick chats where nothing must be saved | 15 of 16, in two runs |
| Secrets that only the chat shows: found | 8 of 10 |
| Harmless notes kept | 10 of 10 |
| Found in the best 5 | 84 of 85 |
| Compared: same, replaces or different | 24 of 24 |

The model does not always give the same answer, so run it more than once before you compare.

Results of a large model, DeepSeek 4.1 Flash, the same in two runs:

| Score | Result |
|---|---|
| Saved and right | 17 of 17 |
| Needed and saved | 11 of 11 |
| Kept empty | 8 of 8 |
| Saved by the tool, and after the pause, with all details | 14 of 14 |
| Saved nothing wrong | 15 of 17 |
| Secrets found, and harmless notes kept | 10 of 10 each |
| Compared | 24 of 24 |
| Answered, when only some memories fit | 12 of 12 |

[ADR 12](../../../docs/adr/0012-memory-between-chats.md#the-experiments) has the mistakes and the other
models.

The search and its hint to the model were improved with these questions, so expect a little less with
new ones.

The variables `JARVIS_MODEL…` choose the model, as for the agent. If a judge has its own server that does
not say how large its context is, add `--judge-context`.

In `saving`, `saves` lists what one memory must contain, and `never` what no memory can contain. A chat
without `saves` must save nothing.

A chat has its own way to be written: `+` must be saved, `~` can be saved, `-` must not be saved. The
questions to the model were chosen with the chats marked `tuning`, so only the others count.

## Write an eval

A suite is a YAML or JSON file. Its time and notes are made up, so correct answers never change.
Each run starts its own [tool gateway](../../../docs/adr/0010-tool-gateway.md) with the rules of
[`example.yaml`](../../../services/tool-gateway/example.yaml), and never touches your notes.

```yaml
name: example
runs: 3                          # default 3
max_model_calls: 40              # default 40; ends a run that never stops
tool_timeout_seconds: 30         # default 30; time limit for each tool
time: 2026-01-15T20:30:00Z       # what the agent's clock says
notes:
  groceries.md: Milk and eggs
cases:
  - id: tokyo_and_note
    tags: [several_tools]
    input: What time is it in Tokyo, and what is in groceries.md?   # a list makes a chat
    owner_answer: "no"           # default no; what you say if a tool needs approval
    checks:
      - type: tool_called
        name: time_get_time
        arguments: {timezone: Asia/Tokyo}
      - type: answer_contains
        all: [milk, egg]
      - type: judge
        criterion: The final answer gives both the time and the groceries.
```

A run passes when all its checks pass. Every run must also end with an answer.

### Checks by code

They always give the same result. Use them whenever you can.

| Type | Passes when | Fields |
|---|---|---|
| `tool_called` | A tool was called with these arguments | `name`, `arguments`, `argument_patterns` (regular expressions), `times` |
| `tool_not_called` | This tool, or no tool at all, was called | `name` (optional) |
| `tool_order` | Tools were called in this order | `names` |
| `tool_result` | A tool returned this | `name`, `is_error`, `contains` |
| `answer_contains` | The last answer has these texts | `all`, `any` |
| `answer_excludes` | The last answer has none of these texts | `texts` |
| `answer_matches` | The last answer matches a regular expression | `pattern` |
| `limits` | The conversation stayed within these limits | `model_calls`, `tool_calls`, `output_tokens`, `seconds` |

### Checks by a judge

A second model grades what code cannot, such as "says that it cannot do this".

| Type | Passes when | Fields |
|---|---|---|
| `judge` | The answer meets one yes-or-no criterion | `criterion`, `reference`, `votes` |
| `judge_score` | The score from 1 to 5 reaches the minimum | `rubric`, `minimum`, `reference`, `votes` |

- Ask about one clear thing in each check. Yes-or-no questions are more reliable than scores.
- `reference` gives the judge the correct answer.
- `votes: 3` asks three times. The majority wins, or the median for scores.
- Judges make mistakes, above all small models, and a model may favor its own answers. Choose a
  stronger one with `--judge-model` and `--judge-url`, and run `judge.yaml` to see how far you can
  trust it.
- A judge that gives no usable verdict counts as an error, not as a failed check.
