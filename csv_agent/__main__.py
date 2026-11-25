"""CLI: python -m csv_agent "Which cultivar has the highest mean proline?"  [--agent | --single-shot]"""
import argparse
import json
import textwrap

from .agent import answer, run_agent, single_shot


def show(step):
    k = step["kind"]
    if k == "route":
        print(f"[router] -> {step['route']}")
    elif k == "tool":
        args = step["args"].get("code") or step["args"].get("expression") or ""
        print(f"\n[step {step['step']}] {step['name']}  ({step['secs']}s)")
        if args:
            print(textwrap.indent(args.strip(), "    > "))
        out = step["output"] if len(step["output"]) < 900 else step["output"][:900] + "\n..."
        print(textwrap.indent(out, "    "))
    elif k == "answer":
        print(f"\n[step {step['step']}] answer  ({step['secs']}s)\n" + textwrap.indent(step["output"].strip(), "    "))
    elif k == "check":
        print(f"\n[self-check: {step['source']}] {step['verdict'].upper()}" + (f": {step['issue']}" if step["issue"] else ""))


def main():
    p = argparse.ArgumentParser(description="Local data-analysis agent over wine.csv (Ollama qwen2.5:7b).")
    p.add_argument("question", nargs="+")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--agent", action="store_true", help="skip the router; always use the agent")
    g.add_argument("--single-shot", action="store_true", help="baseline: one LLM call, no tools")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = p.parse_args()
    q = " ".join(a.question)
    print(f"Q: {q}")
    if a.single_shot:
        out = single_shot(q)
        print(out["text"])
    elif a.agent:
        out = run_agent(q, on_step=show)
    else:
        out = answer(q, on_step=show)
        if out["route"] == "simple":
            print(out["text"])
    print(f"\n=> {out['answer']}   ({out['llm_calls']} LLM calls, {out['tool_calls']} tool calls, {out['secs']:.1f}s)")
    if a.json:
        print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
