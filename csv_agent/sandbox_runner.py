"""Child process for run_python. Loads the CSV as `df`, then runs model-written code read from stdin.

Guard rails (defence in depth, not a security boundary against a determined attacker):
- launched with `python -E -B` (ignore PYTHON* env vars, no bytecode writes) in a temp working directory, with a wall-clock timeout (parent side);
- a PEP 578 audit hook, installed after pandas is imported, refuses file writes, deletes and renames,
  sockets, subprocesses, os.system/exec/spawn and ctypes.
"""
import ast
import os
import sys

import numpy as np
import pandas as pd

try:  # scipy loads native code via ctypes on import, which the audit hook would block, so import it up front
    import scipy.stats  # noqa: F401
except ImportError:
    pass

csv_path = sys.argv[1]
df = pd.read_csv(csv_path)
pd.set_option("display.max_rows", 40)
pd.set_option("display.width", 120)

BLOCKED_PREFIXES = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                    "os.remove", "os.unlink", "os.rename", "os.rmdir", "os.mkdir", "shutil.", "ctypes.", "winreg.")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def audit(event, args):
    if event.startswith(BLOCKED_PREFIXES):
        raise PermissionError(f"sandbox: '{event}' is not allowed")
    if event == "open":
        mode, flags = args[1], args[2]
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and flags & WRITE_FLAGS):
            raise PermissionError("sandbox: writing files is not allowed")


code = sys.stdin.read()
sys.addaudithook(audit)
env = {"df": df, "pd": pd, "np": np}
tree = ast.parse(code)
last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
exec(compile(tree, "<agent>", "exec"), env)
if last is not None:  # REPL-style: show the value of a trailing expression
    value = eval(compile(ast.Expression(last.value), "<agent>", "eval"), env)
    if value is not None:
        print(repr(value) if not isinstance(value, (pd.DataFrame, pd.Series)) else value)
