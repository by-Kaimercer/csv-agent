"""Thin Ollama chat client with native tool calling and an on-disk cache (reruns are free and deterministic)."""
import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("CSV_AGENT_MODEL", "qwen2.5:7b")
CACHE_PATH = ROOT / ".cache" / "llm.sqlite"

_lock = threading.Lock()
_db = None


def _cache():
    global _db
    if _db is None:
        CACHE_PATH.parent.mkdir(exist_ok=True)
        _db = sqlite3.connect(CACHE_PATH, check_same_thread=False)
        _db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
    return _db


def chat(messages, tools=None, json_mode=False, num_ctx=8192, use_cache=True):
    """One deterministic (temperature 0) chat turn. Returns (assistant_message_dict, seconds).
    Cached calls report the latency of the original call, so latency numbers survive reruns."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "seed": 7, "num_ctx": num_ctx},
    }
    if tools:
        payload["tools"] = tools
    if json_mode:
        payload["format"] = "json"
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    if use_cache:
        with _lock:
            row = _cache().execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
        if row:
            hit = json.loads(row[0])
            return hit["message"], hit["secs"]

    t0 = time.perf_counter()
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
    r.raise_for_status()
    msg = r.json()["message"]
    msg = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
    secs = time.perf_counter() - t0
    with _lock:
        _cache().execute("INSERT OR REPLACE INTO c VALUES (?, ?)", (key, json.dumps({"message": msg, "secs": secs})))
        _cache().commit()
    return msg, secs
