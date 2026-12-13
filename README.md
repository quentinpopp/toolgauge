# toolgauge

[![CI](https://github.com/quentinpopp/toolgauge/actions/workflows/ci.yml/badge.svg)](https://github.com/quentinpopp/toolgauge/actions/workflows/ci.yml)

**toolgauge tests whether AI agents use their tools correctly.** You describe a
task and what should happen, and toolgauge runs it against a model many times,
checks the tool calls, and flags quality regressions in CI. Because language
models are non-deterministic, it uses statistics instead of single runs, so a
real regression is told apart from noise. It also lets you compare different
wordings of a tool description and see which one actually works best.

## Why

An agent integration can break without a single line of code changing: someone
rewords a tool description, adds a similar tool, or the model behind it gets
updated. Unit tests do not catch that, and a single manual check does not
either, because the same prompt can succeed on one run and fail on the next.

toolgauge treats tool use like any other behaviour worth testing:

- **Scenarios as data.** A YAML file lists the tools and, for each user
  request, the tool and arguments a correct agent would use.
- **Many runs per scenario.** Every scenario runs N times in parallel, and
  results are reported as pass rates with 95% confidence intervals.
- **Regressions that mean something.** `toolgauge compare` uses Fisher's exact
  test with Holm correction across scenarios, so a CI gate fails on real drops
  and not on sampling noise.
- **Failures by cause.** Wrong tool, missing call, call that should not have
  happened, and right tool with wrong arguments are counted separately,
  because each needs a different fix.

## Quick start

No API key needed: the built-in mock provider imitates a model whose choice
of tool depends on how well the descriptions match the request (see
[Design](docs/DESIGN.md#the-mock-provider)).

```bash
go install github.com/quentinpopp/toolgauge/cmd/toolgauge@latest
git clone https://github.com/quentinpopp/toolgauge && cd toolgauge

toolgauge run --out baseline.json examples/github-issues/suite.yaml
```

```
SCENARIO                  PASS     RATE  95% CI   EXAMPLE FAILURE
report-bug                14/20    70%   48–85%   wrong_tool: called close_issue, expected create_issue
feature-request           20/20    100%  84–100%
find-open-issues          18/20    90%   70–97%   bad_args: state=open-typo, want "open"
...
TOTAL                     183/200  92%   87–95%

failures: wrong_tool 3, bad_args 10, unexpected_call 4
```

Now simulate a careless refactor that makes the tool descriptions vague, and
compare against the baseline:

```bash
toolgauge run --descriptions examples/github-issues/descriptions-vague.yaml \
  --out current.json examples/github-issues/suite.yaml
toolgauge compare baseline.json current.json
```

```
note: tool definitions or system prompt differ from the baseline

SCENARIO                  BASELINE       CURRENT       DELTA    P (HOLM)  STATUS
report-bug                70% (14/20)    0% (0/20)     -70 pp   <0.001    REGRESSED
feature-request           100% (20/20)   10% (2/20)    -90 pp   <0.001    REGRESSED
find-open-issues          90% (18/20)    25% (5/20)    -65 pp   <0.001    REGRESSED
list-closed               100% (20/20)   0% (0/20)     -100 pp  <0.001    REGRESSED
close-fixed               95% (19/20)    85% (17/20)   -10 pp   1.000     unchanged
...
TOTAL                     92% (183/200)  43% (86/200)  -49 pp   <0.001    REGRESSED

regression detected
```

`compare` exits with 1, so a CI job fails. Running the unchanged suite again
with another seed (`--seed 7`) gives 181/200 instead of 183/200, and toolgauge
correctly reports that as noise (p = 0.43, no regression).

## Running against Cohere

```bash
export COHERE_API_KEY=...        # a free trial key works
toolgauge run --provider cohere --runs 10 --out cohere.json examples/github-issues/suite.yaml
```

```
cohere · model command-a-03-2025 · 100 trials · at most 20 requests/min, so up to 5m0s if nothing is cached
...
requests: 100 sent, 0 from cache · billed tokens: …
```

Trial keys allow 20 chat requests per minute and 1,000 per month, so the
runner is built to spend them carefully:

- **Pacing.** Requests are spaced to stay under `--rate-limit` (20/min by
  default for Cohere). A `429` is retried after the server's `Retry-After`.
- **Cache.** Responses are stored in `.toolgauge-cache/`, keyed by everything
  the model sees, so rerunning a baseline costs nothing and only changed tool
  descriptions are sent again. `--no-cache` turns it off.
- **Budget.** `--max-requests` stops the run before it exceeds a number of
  API calls, retries included, and saves the finished trials as an
  incomplete report.

`--model` picks another Cohere model, for example `command-r7b-12-2024`.

## Comparing wordings of tool descriptions

Tool descriptions are prompts, and they get changed by hand and by feel.
`toolgauge tune` tries several wordings and tells you whether one of them is
really better:

```bash
toolgauge tune --variants examples/github-issues/variants.yaml examples/github-issues/suite.yaml
```

```
scenarios: 5 for ranking, 5 held out for confirmation, 50% (feature-request, find-open-issues, ...)

VARIANT        TRAIN        Δ TRAIN  HELD-OUT     Δ HELD-OUT  P (HOLM)  VERDICT
baseline       92% (46/50)  –        88% (44/50)  –           –         –
concise        38% (19/50)  -54 pp   40% (20/50)  -48 pp      <0.001    worse
with-synonyms  92% (46/50)  +0 pp    88% (44/50)  +0 pp       1.000     same
with-examples  92% (46/50)  +0 pp    88% (44/50)  +0 pp       1.000     same

No variant beat the baseline by at least 5 pp on the training scenarios. Keep the current descriptions.
```

A variants file maps a name to replacement descriptions for some tools; the
suite as written is the baseline. The point is the split: the scenarios are
divided into a **training set**, on which variants are ranked, and a
**held-out set**, which is only used to check the winner. Try enough
wordings on the same scenarios and one of them will look better by luck. A
variant that gains on the training set but not on the held-out one is
reported as "train gain only", and the recommendation says so. This table is
from the mock provider, so it shows how the mechanics work, not which wording
suits a real model.

The held-out check uses the same test as `compare` (Fisher's exact test,
one-sided) with Holm correction across all variants, because each extra
variant is another chance to get lucky. Use `--holdout` to change the
fraction (default 0.3; small groups round up, see below), `--min-delta` for the smallest difference that
counts, and `--out` to save the full result as JSON. With a paid provider,
`tune` prints the number of requests it plans before sending any; the cache
makes a rerun free, and changing one variant only sends that variant again.
If the run stops early (budget or Ctrl-C), `tune` shows what finished but
gives no recommendation, since the variants that did not run could change it.

The split is made per expected tool, and every tool keeps at least one
scenario on each side. With only two scenarios per tool, as in the example
suite, that means half of them are held out whatever `--holdout` says; the
split line prints the actual share. Add scenarios to get closer to the
requested fraction.

## Using toolgauge from a coding agent (MCP)

`toolgauge mcp` runs toolgauge as a [Model Context Protocol](https://modelcontextprotocol.io)
server, so an agent such as Claude Code or Cursor can measure its own edits
to tool descriptions instead of guessing. Ask it to "make the `search_issues`
description clearer, but prove it did not make anything worse", and it can
record a baseline, try a wording, and compare, all without leaving the chat.

| Tool | What it does | Cost |
|---|---|---|
| `validate_suite` | Check a suite and list its tools and scenarios | free |
| `run_suite` | Run a suite, optionally with replacement `descriptions` and `save_as` a report | requests |
| `compare_reports` | Fisher + Holm comparison of two reports, `regressed: true/false` | free |
| `tune_descriptions` | Rank several wordings with a held-out check | requests |

Claude Code (this repository also ships a `.mcp.json` that does the same with
`go run`, which compiles on first start; for daily use, install the binary):

```bash
claude mcp add toolgauge -- toolgauge mcp --root .
```

Cursor and other clients take the usual JSON configuration:

```json
{ "mcpServers": { "toolgauge": { "command": "toolgauge", "args": ["mcp", "--root", "."] } } }
```

The person starting the server decides what the agent may spend; the agent
cannot change it:

- `--providers mock` (default) allows only the free mock provider. Add
  `cohere` (`--providers mock,cohere`, with `COHERE_API_KEY` set) to let the
  agent call a real model.
- `--max-requests 200` (default) is a budget for the whole session, retries
  included, shared by all calls. Answers from the cache do not count.
- `--root` confines every path the agent passes (suites, reports, `save_as`)
  to one directory, symlinks included. Reports are written only as `.json`,
  and an existing file is only replaced if it is itself a toolgauge report,
  so `package.json` or `.mcp.json` cannot be overwritten. The response cache
  also lives under the root.

Each call returns the same text tables as the CLI plus structured JSON
(`structuredContent`), reports progress for long runs, and stops when the
client cancels it; a cancelled run writes no report.

## Writing a suite

```yaml
name: github-issues
tools:
  - name: close_issue
    description: >
      Close an issue by number, optionally with a closing comment. Use this when
      an issue is fixed, resolved, a duplicate or no longer relevant.
    parameters:                     # JSON Schema, as in MCP and chat APIs
      type: object
      properties:
        repo: {type: string}
        number: {type: integer}
        comment: {type: string}
      required: [repo, number]

scenarios:
  - id: close-duplicate
    prompt: "Close acme/api issue 7, it is a duplicate of 3."
    expect:
      tool: close_issue
      args:
        repo: acme/api              # plain value: must be equal
        number: 7
        comment: {contains: duplicate}   # also: one_of, present

  - id: no-tool-smalltalk           # agents should not call tools needlessly
    prompt: "Thanks, that was helpful!"
    expect:
      no_tool: true
```

An argument written as a mapping is always a matcher, so a typo such as
`{contians: login}` is an error rather than a silent equality check. To expect
an object value, wrap it: `filter: {equals: {state: open}}`.

`toolgauge validate` checks a suite before you spend tokens on it: unknown
tools, arguments the tool does not have, duplicate IDs and typos in field
names or matchers are all reported at once.

## Commands

| Command | Purpose |
|---|---|
| `toolgauge validate <suite>` | Check a suite file |
| `toolgauge run [flags] <suite>` | Run every scenario `--runs` times (default 20) with `--concurrency` parallel requests, retries with backoff for transient errors and timeouts, and an optional `--out` JSON report |
| `toolgauge compare <baseline> <current>` | Per-scenario significance test; exit code 1 on regression |
| `toolgauge tune --variants <file> [flags] <suite>` | Rank alternative tool descriptions on training scenarios and confirm the winner on held-out ones |
| `toolgauge mcp [flags]` | Serve validate, run, compare and tune as MCP tools on stdio |

`run --descriptions <file>` swaps in alternative tool descriptions without
copying the suite, which is how you compare wordings.

Reports record a fingerprint of each scenario and of the tool definitions.
`compare` marks a scenario whose prompt or expectation was edited as
`changed` instead of testing it, and notes when the tool definitions differ
from the baseline. If a run is interrupted (Ctrl-C), the trials that finished
are still written to `--out`, marked as incomplete.

Exit codes: `0` ok, `1` regression, `2` invalid input or internal error.

## Status and roadmap

This is an early version. It works end to end with the mock provider and
with Cohere.

- [x] Suite format, validation, matchers
- [x] Parallel runner with retries, timeouts, reproducible seeds
- [x] Pass rates with Wilson intervals, Fisher + Holm regression test
- [x] Cohere provider (Chat API v2 with tools), with pacing, response cache and request budget
- [x] Description tuning: rank several wordings, with a held-out set against overfitting
- [x] MCP server, so coding agents can test their own description changes
- [ ] Multi-step scenarios checked against the end state of a mock API
- [ ] Anthropic and OpenAI providers
- [ ] Markdown report for pull request comments, GitHub Action

## How this was built

I used AI coding assistants while building toolgauge and reviewed every change
myself. Correctness rests on the test suite (run with `-race` in CI), and the
statistical reference values in the tests were checked independently.

## License

MIT
