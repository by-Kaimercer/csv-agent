"""The agent and the patterns from Anthropic's "Building effective agents", in plain Python.

- Augmented LLM: qwen2.5:7b with native tool calling over three tools (tools.py).
- Agent: a tool-use loop with a step budget and a trace of every step.
- Evaluator-optimizer: a self-check (deterministic grounding test + LLM review) that can send the answer back once.
- Routing: a classifier sends profile-level questions to a single-shot call, everything else to the agent.
"""
import json
import re
import time

import pandas as pd

from . import tools
from .llm import chat

MAX_STEPS = 8
MAX_REVISIONS = 1
ANSWER_RE = re.compile(r"ANSWER:\s*(.+)", re.IGNORECASE)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

ANSWER_RULES = """Finish with one final line in exactly this form:
ANSWER: <value>
where <value> is a single number (no units, no thousands separators, rounded as the question asks), or a single
category/column name, or N/A if the dataset does not contain the information needed to answer."""

AGENT_SYSTEM = f"""You are a careful data analyst. The dataset is the CSV file wine.csv (one row per wine sample).
Answer the user's question by calling tools; never guess or estimate a number you have not computed.
Work step by step: inspect the schema first, then compute with run_python (the data is already loaded as `df`),
and print the exact values you need. If a column the question needs does not exist, the answer is N/A.
{ANSWER_RULES}"""


# --------------------------------------------------------------------------- answers
def extract_answer(text):
    found = ANSWER_RE.findall(text or "")
    return found[-1].strip().strip("`*").strip() if found else None


def parse_number(value):
    if value is None:
        return None
    m = NUM_RE.search(value.replace(",", ""))
    return float(m.group()) if m and not re.search(r"[a-z]_\d|[a-z]\d", value.lower()) else None


def is_refusal(value):
    return value is not None and value.strip().upper().rstrip(".") in ("N/A", "NA", "NONE", "UNKNOWN")


# --------------------------------------------------------------------------- single-shot baseline
def dataset_profile():
    df = pd.read_csv(tools.DATA_PATH)
    desc = df.describe().T.round(3)
    counts = df["cultivar"].value_counts().sort_index()
    return (f"Dataset wine.csv: {len(df)} rows. Columns: {', '.join(df.columns)}.\n\n"
            f"Summary statistics (count, mean, sample std, min, quartiles, max):\n{desc.to_string()}\n\n"
            f"Rows per cultivar:\n{counts.to_string()}\n\nFirst 5 rows:\n{df.head().to_string()}")


SINGLE_SHOT_SYSTEM = f"""You are a data analyst. You cannot run code. Answer from the dataset profile below.
If the profile does not contain the exact value, give your best estimate. If the dataset has no column for what is
asked, answer N/A.
{ANSWER_RULES}

{{profile}}"""


def single_shot(question):
    msg, secs = chat([{"role": "system", "content": SINGLE_SHOT_SYSTEM.format(profile=dataset_profile())},
                   {"role": "user", "content": question}])
    text = msg.get("content", "")
    ans = extract_answer(text)
    first = text.strip().splitlines()[0].strip() if text.strip() else ""
    if ans is None and len(first) <= 30:  # be fair to the baseline: a bare "N/A" or "13.00" counts as its answer
        ans = first
    return {"answer": ans, "text": text, "llm_calls": 1, "tool_calls": 0,
            "secs": secs, "trace": [{"kind": "single_shot", "output": text}]}


# --------------------------------------------------------------------------- router
ROUTER_PROMPT = """Classify a question about a wine dataset (178 rows, a cultivar column and 13 numeric columns).
A system already has a profile with, for each column over ALL rows: count, mean, std, min, 25%/50%/75% quantiles, max;
plus the number of rows per cultivar and the list of columns.

"simple": the answer is literally one of those profile numbers (e.g. overall mean of a column, overall max,
number of rows, rows in one cultivar, number of columns).
"complex": anything else, e.g. filtering, a statistic for one cultivar, comparisons, correlations, counts of rows
meeting a condition, derived or multi-step quantities, or a question about information that may not be in the data.

Question: {question}
Reply with JSON only: {{"route": "simple" | "complex"}}"""


def route(question):
    msg, secs = chat([{"role": "user", "content": ROUTER_PROMPT.format(question=question)}], json_mode=True)
    try:
        r = json.loads(msg.get("content", "")).get("route", "complex")
    except (json.JSONDecodeError, AttributeError):
        r = "complex"
    return ("simple" if r == "simple" else "complex"), secs


# --------------------------------------------------------------------------- evaluator
def grounded(answer, outputs):
    """Is the final answer traceable to a tool output? Numbers must match some printed value after rounding
    (or be that value x100, for percentages); names must appear verbatim."""
    if answer is None or is_refusal(answer):
        return True
    num = parse_number(answer)
    blob = "\n".join(outputs)
    if num is None:
        return answer.lower() in blob.lower()
    decimals = len(answer.split(".")[1]) if "." in answer and parse_number(answer) is not None else 0
    tol = 0.5 * 10 ** -decimals + 1e-9
    seen = [float(x) for x in NUM_RE.findall(blob)]
    return any(abs(x - num) <= tol or abs(100 * x - num) <= tol for x in seen)


EVAL_PROMPT = """You are reviewing a data analyst's work on the wine dataset.
Question: {question}

Tool calls and their outputs:
{work}

Proposed final answer: {answer}

Check ONLY for concrete mistakes: the wrong column, a missing or wrong filter/group, the wrong statistic,
a wrong cultivar label, wrong rounding or percentage vs fraction, or a final answer that does not match the computed
output. If the question asks about information the dataset has no column for, the right answer is N/A.
Say "revise" only if you can name a specific mistake that would change the final answer; otherwise say "pass".
Reply with JSON only: {{"verdict": "pass" | "revise", "issue": "<one sentence; empty if pass>"}}"""


def evaluate(question, steps, answer):
    work = "\n\n".join(f"{s['name']}({json.dumps(s['args'])[:600]}) ->\n{s['output'][:800]}"
                       for s in steps if s["kind"] == "tool") or "(no tool calls)"
    if not grounded(answer, [s["output"] for s in steps if s["kind"] == "tool"]):
        return {"verdict": "revise", "issue": f"The answer {answer} does not appear in any tool output. "
                "Compute the exact value with run_python, print it, and answer with that value.",
                "source": "grounding", "secs": 0.0}
    msg, secs = chat([{"role": "user", "content": EVAL_PROMPT.format(question=question, work=work, answer=answer)}],
                     json_mode=True)
    try:
        j = json.loads(msg.get("content", ""))
        verdict = "revise" if str(j.get("verdict", "pass")).lower() == "revise" and j.get("issue") else "pass"
        return {"verdict": verdict, "issue": j.get("issue", ""), "source": "llm", "secs": secs}
    except (json.JSONDecodeError, AttributeError):
        return {"verdict": "pass", "issue": "", "source": "llm (unparseable, ignored)", "secs": secs}


# --------------------------------------------------------------------------- agent loop
def _tool_calls(msg):
    """Native tool calls, or the JSON tool call a small model sometimes writes into its text instead."""
    if msg.get("tool_calls"):
        return [(c["function"]["name"], c["function"].get("arguments") or {}) for c in msg["tool_calls"]]
    m = re.search(r"\{.*\"name\"\s*:\s*\"(inspect_schema|run_python|calculator)\".*\}", msg.get("content") or "", re.S)
    if m:
        try:
            j = json.loads(m.group())
            return [(j["name"], j.get("arguments") or j.get("parameters") or {})]
        except (json.JSONDecodeError, KeyError):
            pass
    return []


def run_agent(question, self_check=True, on_step=None):
    """Latency = original LLM seconds (kept by the cache, so reruns report real numbers) + live tool seconds."""
    latency = 0.0
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": question}]
    trace, llm_calls, revisions, first_answer = [], 0, 0, None
    emit = on_step or (lambda s: None)

    def log(step):
        trace.append(step)
        emit(step)

    answer = None
    for step in range(1, MAX_STEPS + 1):
        msg, secs = chat(messages, tools=tools.SPECS)
        llm_calls += 1
        latency += secs
        messages.append(msg)
        calls = _tool_calls(msg)
        if calls:
            if msg.get("content") and not msg.get("tool_calls"):  # text-encoded call: keep history consistent
                messages[-1] = {"role": "assistant", "content": msg["content"]}
            for name, args in calls:
                t1 = time.perf_counter()
                out = tools.call(name, args)
                tool_secs = time.perf_counter() - t1
                latency += tool_secs
                log({"kind": "tool", "step": step, "name": name, "args": args, "output": out,
                     "secs": round(tool_secs + secs, 2)})
                secs = 0.0  # one LLM turn can request several tools; count its latency once
                messages.append({"role": "tool", "content": out, "tool_name": name})
            continue

        text = msg.get("content", "")
        answer = extract_answer(text)
        log({"kind": "answer", "step": step, "output": text, "answer": answer, "secs": round(secs, 2)})
        if answer is None:
            messages.append({"role": "user", "content": "End with the final line 'ANSWER: <value>'."})
            continue
        if first_answer is None:
            first_answer = answer
        if not self_check or revisions >= MAX_REVISIONS:
            break
        check = evaluate(question, trace, answer)
        llm_calls += check["source"].startswith("llm")
        latency += check["secs"]
        log({"kind": "check", "step": step, **check})
        if check["verdict"] == "pass":
            break
        revisions += 1
        messages.append({"role": "user", "content": f"A reviewer found a problem: {check['issue']} "
                         "Fix it using the tools if needed, then give the final line again."})
    else:
        if answer is None:  # budget spent: one last tool-free turn to force an answer
            messages.append({"role": "user", "content": "Step budget exhausted. Give your best final line now."})
            msg, secs = chat(messages)
            llm_calls += 1
            latency += secs
            answer = extract_answer(msg.get("content", ""))
            log({"kind": "answer", "step": MAX_STEPS + 1, "output": msg.get("content", ""), "answer": answer,
                 "secs": round(secs, 2)})
            first_answer = first_answer or answer

    tool_outputs = [s["output"] for s in trace if s["kind"] == "tool"]
    return {"answer": answer, "first_answer": first_answer, "revisions": revisions, "llm_calls": llm_calls,
            "tool_calls": len(tool_outputs), "grounded": grounded(answer, tool_outputs),
            "secs": latency, "trace": trace}


def answer(question, on_step=None):
    """The full system: route, then single-shot or agent-with-self-check."""
    r, route_secs = route(question)
    if on_step:
        on_step({"kind": "route", "route": r})
    out = single_shot(question) if r == "simple" else run_agent(question, on_step=on_step)
    return out | {"route": r, "secs": out["secs"] + route_secs, "llm_calls": out["llm_calls"] + 1}
