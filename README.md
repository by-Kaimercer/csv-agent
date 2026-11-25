# csv-agent

A fully local data-analysis agent that answers questions about a CSV by writing and running pandas code in a
sandbox. It is built from scratch, with no agent framework, following Anthropic's
[Building effective agents](https://www.anthropic.com/engineering/building-effective-agents). It runs on a 7B model
(`qwen2.5:7b` through Ollama, using native tool calling) on a laptop GPU with 8 GB of VRAM.

On a 42-question benchmark with checkable answers, the agent gets **97%** of answerable questions right.
A single LLM call that is shown the full summary-statistics profile of the dataset gets **31%**.

| System | Accuracy (answerable, n=36) | Profile (n=10) | Compute (n=14) | Multi-step (n=12) | Refuses unanswerable (n=6) | False refusals | Grounded answers | Tool calls / q | LLM calls / q | Latency p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Single-shot LLM (profile in prompt) | **31%** | 80% | 14% | 8% | 83% | 36% | n/a | 0.0 | 1.0 | 1.5s |
| Agent, no self-check | **97%** | 100% | 100% | 92% | 83% | 0% | n/a | – | – | – |
| Agent + self-check | **97%** | 100% | 100% | 92% | 83% | 0% | 100% | 2.3 | 4.4 | 9.4s |
| Routed (router → single-shot or agent) | **86%** | 80% | 86% | 92% | 83% | 6% | 100% | 1.6 | 4.2 | 10.7s |

Router accuracy: 86%. Self-check: it sent 5 answers back for revision, of which 0 went from wrong to right and
0 from right to wrong. Full per-question results, including every agent trace, are in
[`results/eval.json`](results/eval.json). The run log is in [`results/eval_log.txt`](results/eval_log.txt).

## What the numbers say

**The agent wins wherever the answer has to be computed.** The single-shot model can read numbers off the profile
(it scores 80% on profile questions), but it cannot filter, group or correlate. On those questions it either guesses
wrong (it said 46.2% where the true value is 24.2%) or refuses. It refuses 36% of answerable questions. The agent
inspects the schema, writes one pandas snippet and is right on 35 of 36 answerable questions.

**The agent missed 2 of the 42 questions, and they are different kinds of failure:**
- *q35* ("which cultivar has the lowest ratio of mean total_phenols to mean nonflavanoid_phenols"): the model wrote
  pandas that failed five times in a row, hit the 8-step budget, and answered from a broken intermediate result.
- *q42* ("how many wines are sparkling?"): the model found no relevant column and answered `0` instead of `N/A`.
  This is a plausible-sounding answer to a question the data cannot answer, and it is the most worrying failure
  type. The single-shot baseline got this one right.

**Routing cost accuracy here, and it did not save time.** The router is meant to send cheap questions to one LLM
call. It sent two compute questions (q22, q24) to the single-shot path, which refused them, and the single-shot path
also misses 2 of 10 profile questions that the agent gets right. The router call itself adds about 3 s per question on average.
Because most questions in this set are complex, the routed system is *slower* at the median than the agent alone.
Routing pays off only when cheap questions dominate the traffic. On this benchmark, the right call is to always
use the agent.

**The self-check is net zero on accuracy in this run.** Its two halves behaved very differently:
- The **deterministic grounding gate** (is the final number actually present in some tool output?) did useful work.
  In the first full run, a sandbox bug made every `scipy` import fail. The model then "reasoned out" a correlation of
  0.785 (the true value is 0.028). The gate caught that hallucination and sent the answer back. The agent then ran
  out of steps, so the wrong answer stood, but it was flagged as ungrounded rather than passing silently.
- The **LLM reviewer** (the same 7B model) never caught a real error. It sent back 5 *correct* `N/A` answers, each
  time with an "issue" that merely restated why N/A was right. That cost extra calls and changed nothing.
  With a model this small, the reviewer does not pay for itself; the cheap deterministic check does.

## Architecture, mapped to the guide

```mermaid
flowchart LR
    Q[question] --> R{router<br/>1 LLM call, JSON}
    R -- simple --> S[single-shot<br/>profile in prompt]
    R -- complex --> A[agent loop<br/>≤ 8 steps]
    A <--> T[tools<br/>inspect_schema · run_python · calculator]
    A --> E{self-check<br/>grounding gate + LLM review}
    E -- revise, once --> A
    E -- pass --> OUT[ANSWER: value]
    S --> OUT
```

| Guide pattern | Where | What it does here |
|---|---|---|
| **Augmented LLM** | [`llm.py`](csv_agent/llm.py), [`tools.py`](csv_agent/tools.py) | `qwen2.5:7b` with Ollama's native tool calling over three tools, each with a JSON schema and a description written for the model. |
| **Agent** (tool-use loop with environment feedback) | `run_agent` in [`agent.py`](csv_agent/agent.py) | The model calls tools until it writes `ANSWER: <value>`. Tool errors (tracebacks, sandbox denials) go back to it as observations. There is a hard budget of 8 steps, and every step is recorded in a trace. |
| **Routing** | `route` in `agent.py` | A JSON-mode classifier decides whether the answer is literally in the dataset profile (single-shot) or must be computed (agent). |
| **Evaluator-optimizer** | `evaluate` in `agent.py` | After the first answer, a deterministic gate checks that the number appears in a tool output, and an LLM reviewer looks for concrete mistakes. On "revise", the feedback goes back to the agent once. |

The guide also asks for *transparency* (the CLI prints every step) and for *careful tool design*. In this project
that means:
- `inspect_schema` lists category values, so the model doesn't invent labels.
- `run_python` echoes a trailing expression like a REPL and tells the model to `print()` when there is no output.
- Outputs are truncated at 3,000 characters to protect the 8K context.

### The sandbox

Model-written code runs in a separate `python -E -B` process. That process has a temporary working directory and a
20-second timeout. Once pandas, numpy and scipy are loaded, the runner installs a
[PEP 578](https://peps.python.org/pep-0578/) audit hook. The hook refuses:
- file writes, deletes and renames
- sockets
- subprocesses and `os.system`/`exec`/`spawn`
- `ctypes`

This is defence in depth, not a security boundary against a determined attacker, since audit hooks can be bypassed
from inside the interpreter. For untrusted users, run it in a container.

## Example trace

```
$ python -m csv_agent "How many wines have flavanoids above the mean flavanoids of their own cultivar?"
Q: How many wines have flavanoids above the mean flavanoids of their own cultivar?
[router] -> complex

[step 1] inspect_schema  (1.6s)
    Dataset wine.csv: 178 rows x 14 columns. Loaded as `df` in run_python.
    - cultivar (str, 0 nulls): categorical, values: cultivar_1, cultivar_2, cultivar_3
    - alcohol (float64, 0 nulls): numeric, range 11.03 to 14.83
    ...

[step 2] run_python  (5.11s)
    > import pandas as pd
    > mean_flavanoids_per_cultivar = df.groupby('cultivar')['flavanoids'].transform('mean')
    > above_mean_mask = df['flavanoids'] > mean_flavanoids_per_cultivar
    > count_above_mean = above_mean_mask.sum()
    > count_above_mean
    np.int64(78)

[step 3] answer  (1.42s)
    ANSWER: 78

[self-check: llm] PASS

=> 78   (5 LLM calls, 2 tool calls, 11.0s)
```

The single-shot baseline refuses this question (`N/A`). The correct answer is 78.

## The benchmark

The data is the UCI Wine Recognition dataset: 178 wines from three cultivars, with 13 chemical measurements each.
It is bundled with scikit-learn, so [`data/build_dataset.py`](data/build_dataset.py) rebuilds `data/wine.csv`
without any download.

[`evals/questions.jsonl`](evals/questions.jsonl) has 42 questions, each stored with the pandas expression that
computes its gold answer. [`evals/build_questions.py`](evals/build_questions.py) regenerates the file. The questions
fall into four types:

| Type | n | Example |
|---|---|---|
| profile | 10 | "What is the 75th percentile of flavanoids across all wines?" (the answer is in the summary statistics) |
| compute | 14 | "How many wines have color_intensity above 7 and hue below 0.8?" |
| multi | 12 | "For the cultivar with the highest mean alcohol, what is its mean malic_acid?" |
| unanswerable | 6 | "What is the average price of the wines?" (correct answer: N/A) |

Grading is deterministic, with no LLM judge:
- Numbers must be within one unit of the requested last decimal place. Integer counts must be exact.
- Names must match exactly.
- Unanswerable questions must be answered `N/A`.

Two further metrics:
- "Grounded answers" is the share of non-refusal answers whose value appears in a tool output.
- "Agent, no self-check" is the agent's first answer from the same run. The loop is identical up to that point, so
  it is an exact ablation. Its cost columns are blank because they can't be separated from the full run.

Every LLM call is temperature 0, fixed seed, and cached in SQLite by request hash. The cache keeps each call's
original latency, so a rerun reproduces the table, latency included, in under two minutes (only the sandboxed tool
calls run again).

**Changes made after looking at results, disclosed:**
1. After a 5-question pilot:
   - the single-shot parser accepts a bare first-line answer such as `N/A`, a fix in the baseline's favour;
   - the reviewer prompt asks for "revise" only when it can name a mistake that changes the answer.
2. After the first full run:
   - scipy is pre-imported in the sandbox, which fixed q36;
   - latency is accounted from the cached call times instead of wall-clock.

The first run's table is kept in [`results/REPORT_run1.md`](results/REPORT_run1.md). The agent scored 94% there.
No prompts were tuned against individual questions.

**Limits:**
- 42 questions is small. One question is about 2.8 points of accuracy.
- All questions use one 178-row dataset.
- With three cultivars, a blind guess on a "which cultivar" question is right a third of the time, which flatters
  the single-shot baseline slightly.

## Run it

```bash
ollama pull qwen2.5:7b
pip install -r requirements.txt
python -m csv_agent "Which cultivar has the highest mean proline?"     # routed, prints the trace
python -m csv_agent --agent "..."                                       # always use the agent
python -m csv_agent --single-shot "..."                                 # baseline
python -m evals.run_eval                                                # full benchmark -> results/
```

Set `OLLAMA_URL` or `CSV_AGENT_MODEL` to point at another server or model. To use your own CSV, change
`DATA_PATH` in `tools.py`. The agent prompt and the single-shot profile name the wine dataset, so adjust those too.

## Layout

```
csv_agent/
  llm.py             Ollama chat + tool calling, SQLite cache
  tools.py           inspect_schema, run_python, calculator + JSON schemas
  sandbox_runner.py  child process: loads df, audit hook, runs code
  agent.py           router, single-shot baseline, agent loop, self-check
  __main__.py        CLI with step-by-step trace
evals/               question builder, questions.jsonl, run_eval.py
data/                wine.csv + build_dataset.py
results/             REPORT.md, eval.json (all traces), eval_log.txt, example traces
```
