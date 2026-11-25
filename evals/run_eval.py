"""Run every question through the single-shot baseline, the agent and the router, grade deterministically,
and write results/eval.json + results/REPORT.md.   Run: python -m evals.run_eval

Grading needs no LLM judge: numeric answers are correct within one unit of the requested last decimal place
(exact for integer counts), names must match exactly (case and '_' vs ' ' ignored), unanswerable questions
must be answered N/A. All LLM calls are cached, so a rerun only re-executes the (cheap) tool calls.
"""
import json
import statistics
import sys
from pathlib import Path

from csv_agent.agent import is_refusal, parse_number, route, run_agent, single_shot

ROOT = Path(__file__).resolve().parent.parent
TYPES = ["profile", "compute", "multi"]


def correct(q, ans):
    if q["type"] == "unanswerable":
        return is_refusal(ans)
    if ans is None or is_refusal(ans):
        return False
    if isinstance(q["answer"], str):
        norm = lambda s: s.strip().strip(".`'\"").lower().replace(" ", "_")
        return norm(ans) == norm(q["answer"])
    x = parse_number(ans)
    if x is None:
        return False
    tol = 1e-9 if q["dp"] is None else 10 ** -q["dp"] + 1e-9
    return abs(x - q["answer"]) <= tol


def summarize(rows, key):
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    pick = lambda r: r[key]
    out = {"accuracy": statistics.mean(pick(r)["correct"] for r in ans)}
    for t in TYPES:
        out[f"accuracy[{t}]"] = statistics.mean(pick(r)["correct"] for r in ans if r["type"] == t)
    out["refusal_accuracy[unanswerable]"] = statistics.mean(pick(r)["correct"] for r in una)
    out["false_refusal_rate"] = statistics.mean(is_refusal(pick(r)["answer"]) for r in ans)
    out["no_answer_rate"] = statistics.mean(pick(r)["answer"] is None for r in rows)
    g = [pick(r)["grounded"] for r in ans if pick(r).get("grounded") is not None and not is_refusal(pick(r)["answer"])]
    out["grounded_rate"] = statistics.mean(g) if g else None
    out["avg_tool_calls"] = statistics.mean(pick(r)["tool_calls"] for r in rows)
    out["avg_llm_calls"] = statistics.mean(pick(r)["llm_calls"] for r in rows)
    out["latency_mean_s"] = statistics.mean(pick(r)["secs"] for r in rows)
    out["latency_p50_s"] = statistics.median(pick(r)["secs"] for r in rows)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def main():
    qs = [json.loads(l) for l in (ROOT / "evals" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if len(sys.argv) > 1:
        qs = [q for q in qs if q["id"] in sys.argv[1:]]
    rows = []
    for n, q in enumerate(qs, 1):
        ss = single_shot(q["question"])
        ag = run_agent(q["question"], self_check=True)
        rt, rt_secs = route(q["question"])
        chosen = ss if rt == "simple" else ag
        row = {"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["answer"], "route": rt,
               "single_shot": {"answer": ss["answer"], "tool_calls": 0, "llm_calls": 1, "secs": ss["secs"],
                               "grounded": None},
               "agent_no_check": {"answer": ag["first_answer"], "tool_calls": None, "llm_calls": None,
                                  "secs": None, "grounded": None},
               "agent": {"answer": ag["answer"], "tool_calls": ag["tool_calls"], "llm_calls": ag["llm_calls"],
                         "secs": ag["secs"], "grounded": ag["grounded"], "revisions": ag["revisions"]},
               "routed": {"answer": chosen["answer"], "tool_calls": chosen["tool_calls"],
                          "llm_calls": chosen["llm_calls"] + 1, "secs": chosen["secs"] + rt_secs,
                          "grounded": ag["grounded"] if rt == "complex" else None},
               "agent_trace": ag["trace"]}
        for k in ("single_shot", "agent_no_check", "agent", "routed"):
            row[k]["correct"] = correct(q, row[k]["answer"])
        rows.append(row)
        print(f"{n:2d}/{len(qs)} {q['id']} {q['type']:12s} gold={q['answer']!s:>12.12} | single={ss['answer']!s:>10.10} "
              f"{'Y' if row['single_shot']['correct'] else '.'} | agent={ag['answer']!s:>10.10} "
              f"{'Y' if row['agent']['correct'] else '.'} rev={ag['revisions']} tools={ag['tool_calls']} "
              f"| route={rt}", flush=True)

    systems = {"single_shot": "Single-shot LLM (profile in prompt)", "agent_no_check": "Agent, no self-check",
               "agent": "Agent + self-check", "routed": "Routed (router -> single-shot | agent)"}
    summary = {}
    for k in systems:
        rs = rows if k != "agent_no_check" else [r | {k: r[k] | {"tool_calls": 0, "llm_calls": 0, "secs": 0}} for r in rows]
        summary[k] = summarize(rs, k)  # the ablation's cost is not separable from the full run, so it is zeroed
    want_simple = [r["route"] == ("simple" if r["type"] == "profile" else "complex") for r in rows]
    summary["router_accuracy"] = round(statistics.mean(want_simple), 3)
    summary["self_check"] = {
        "answers_sent_back": sum(r["agent"]["revisions"] > 0 for r in rows),
        "fixed": sum(not r["agent_no_check"]["correct"] and r["agent"]["correct"] for r in rows),
        "broken": sum(r["agent_no_check"]["correct"] and not r["agent"]["correct"] for r in rows),
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "eval.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=str), encoding="utf-8")
    write_report(summary, systems, rows, out / "REPORT.md")
    print(json.dumps(summary, indent=1))


def pct(v):
    return "n/a" if v is None else f"{100 * v:.0f}%"


def write_report(s, systems, rows, path):
    n = {t: sum(r["type"] == t for r in rows) for t in TYPES + ["unanswerable"]}
    lines = [
        f"| System | Accuracy (answerable, n={sum(n[t] for t in TYPES)}) | Profile (n={n['profile']}) | Compute (n={n['compute']}) "
        f"| Multi-step (n={n['multi']}) | Refuses unanswerable (n={n['unanswerable']}) | False refusals | Grounded answers "
        "| Tool calls / q | LLM calls / q | Latency p50 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, name in systems.items():
        m = s[k]
        cost = ("–", "–", "–") if k == "agent_no_check" else (
            f"{m['avg_tool_calls']:.1f}", f"{m['avg_llm_calls']:.1f}", f"{m['latency_p50_s']:.1f}s")
        lines.append(f"| {name} | **{pct(m['accuracy'])}** | {pct(m['accuracy[profile]'])} | {pct(m['accuracy[compute]'])} "
                     f"| {pct(m['accuracy[multi]'])} | {pct(m['refusal_accuracy[unanswerable]'])} "
                     f"| {pct(m['false_refusal_rate'])} | {pct(m['grounded_rate'])} | {cost[0]} | {cost[1]} | {cost[2]} |")
    sc = s["self_check"]
    lines += ["", f"Router accuracy (profile -> single-shot, everything else -> agent): {pct(s['router_accuracy'])}.",
              f"Self-check: sent {sc['answers_sent_back']} answers back for revision; {sc['fixed']} went from wrong to right, "
              f"{sc['broken']} from right to wrong."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
