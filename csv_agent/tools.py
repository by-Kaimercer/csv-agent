"""The agent's three tools, plus their JSON schemas for Ollama's native tool calling."""
import ast
import math
import operator
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "wine.csv"
RUNNER = Path(__file__).with_name("sandbox_runner.py")
MAX_OUT = 3000
TIMEOUT_S = 20


def inspect_schema(csv_path=DATA_PATH):
    """Column names, dtypes, null counts, value ranges / categories, and three sample rows."""
    df = pd.read_csv(csv_path)
    lines = [f"Dataset {Path(csv_path).name}: {len(df)} rows x {df.shape[1]} columns. Loaded as `df` in run_python.", ""]
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            desc = f"numeric, range {s.min():g} to {s.max():g}"
        else:
            desc = f"categorical, values: {', '.join(map(str, sorted(s.unique())))}"
        lines.append(f"- {col} ({s.dtype}, {s.isna().sum()} nulls): {desc}")
    lines += ["", "Sample rows:", df.head(3).to_string()]
    return "\n".join(lines)


def run_python(code, csv_path=DATA_PATH):
    """Run pandas code in a sandboxed subprocess. Returns stdout (and the error, if any), truncated."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            p = subprocess.run(
                [sys.executable, "-E", "-B", str(RUNNER), str(Path(csv_path).resolve())],
                input=code, capture_output=True, text=True, timeout=TIMEOUT_S, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return f"Error: code timed out after {TIMEOUT_S}s"
    out = p.stdout
    if p.returncode != 0:
        err = p.stderr.strip().splitlines()
        out += "\nError: " + (err[-1] if err else f"exit code {p.returncode}")
    out = out.strip() or "(no output: print() the values you need, or end with an expression)"
    return out if len(out) <= MAX_OUT else out[:MAX_OUT] + "\n... (output truncated)"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "abs": abs, "round": round, "min": min, "max": max}


def calculator(expression):
    """Safely evaluate an arithmetic expression (no names except a few math functions)."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*map(ev, n.args))
        raise ValueError(f"unsupported syntax: {ast.dump(n)[:60]}")
    try:
        return repr(ev(ast.parse(expression, mode="eval").body))
    except Exception as e:  # the model sees the error and can retry
        return f"Error: {e}"


SPECS = [
    {"type": "function", "function": {
        "name": "inspect_schema",
        "description": "Show the dataset's columns, dtypes, null counts, value ranges, category values and sample rows. "
                       "Call this first.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Execute Python code with pandas (pd) and numpy (np); the dataset is already loaded as `df`. "
                       "Use print() or end with an expression to see results. No file, network or process access.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python code to run."}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, e.g. '(13.74 - 12.28) / 12.28 * 100'. "
                       "Supports + - * / ** % and sqrt, log, exp, abs, round, min, max.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "Arithmetic expression."}}, "required": ["expression"]}}},
]


def call(name, args):
    args = args or {}
    if name == "inspect_schema":
        return inspect_schema()
    if name == "run_python":
        return run_python(str(args.get("code", "")))
    if name == "calculator":
        return calculator(str(args.get("expression", "")))
    return f"Error: unknown tool '{name}'. Available: inspect_schema, run_python, calculator."
