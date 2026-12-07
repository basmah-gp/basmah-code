# Privacy-preserving incident log (stores no prompt text).

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import os
import sqlite3
from pathlib import Path

import pandas as pd

from . import config

COLUMNS = [
    ("incident_id", "INTEGER PRIMARY KEY AUTOINCREMENT"),
    ("ts", "TEXT"), ("user_ref", "TEXT"), ("ai_tool", "TEXT"), ("action", "TEXT"),
    ("track", "TEXT"), ("explicit_types", "TEXT"), ("source_doc_id", "TEXT"),
    ("doc_classification", "TEXT"), ("score", "REAL"), ("prompt_len", "INTEGER"),
    ("prompt_lang", "TEXT"), ("prompt_hmac", "TEXT"), ("config_version", "TEXT"),
    ("user_choice", "TEXT"),
]


def db_path() -> Path:
    return Path(os.environ.get("BASMA_DB", config.data_dir() / "incidents.sqlite"))


def _connect(path: Path | None = None) -> sqlite3.Connection:
    p = path or db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    con = sqlite3.connect(p)
    cols = ", ".join(f"{n} {t}" for n, t in COLUMNS)
    con.execute(f"CREATE TABLE IF NOT EXISTS incidents ({cols})")
    con.execute("CREATE TABLE IF NOT EXISTS daily_counts (day TEXT, action TEXT, n INTEGER, "
                "PRIMARY KEY (day, action))")
    if new:
        config.restrict(p)
    return con


def prompt_hmac(prompt: str) -> str:
    key = os.environ.get("BASMA_HMAC_KEY")
    if not key:
        raise RuntimeError("set BASMA_HMAC_KEY (a long random secret) before logging incidents")
    return hmac.new(key.encode(), prompt.encode("utf-8"), hashlib.sha256).hexdigest()


def _bump(con, action: str, day: str) -> None:
    con.execute("INSERT INTO daily_counts(day, action, n) VALUES (?, ?, 1) "
                "ON CONFLICT(day, action) DO UPDATE SET n = n + 1", (day, action))


def log_incident(row: dict, path: Path | None = None) -> int:
    row = dict(row)
    prompt = row.pop("prompt", None)
    if prompt is not None:
        row.setdefault("prompt_len", len(prompt))
        row["prompt_hmac"] = prompt_hmac(prompt)
    now = dt.datetime.now().isoformat(timespec="seconds")
    row.setdefault("ts", now)
    day = row["ts"][:10]
    allowed = {n for n, _ in COLUMNS if n != "incident_id"}
    row = {k: v for k, v in row.items() if k in allowed}
    with _connect(path) as con:
        _bump(con, row.get("action", "SAFE"), day)
        if row.get("action") == "SAFE":
            return 0
        keys = list(row)
        cur = con.execute(f"INSERT INTO incidents ({', '.join(keys)}) VALUES "
                          f"({', '.join('?' * len(keys))})", [row[k] for k in keys])
        return int(cur.lastrowid)


def set_choice(incident_id: int, choice: str, path: Path | None = None) -> None:
    with _connect(path) as con:
        con.execute("UPDATE incidents SET user_choice = ? WHERE incident_id = ?",
                    (choice, incident_id))


def counts(day: str | None = None, path: Path | None = None) -> dict:
    out = {"SAFE": 0, "WARN": 0, "BLOCK": 0}
    with _connect(path) as con:
        q = "SELECT action, SUM(n) FROM daily_counts" + (" WHERE day = ?" if day else "") + \
            " GROUP BY action"
        for a, n in con.execute(q, (day,) if day else ()):
            out[a] = int(n)
    return out


def daily_table(path: Path | None = None) -> pd.DataFrame:
    with _connect(path) as con:
        return pd.read_sql_query("SELECT day, action, n FROM daily_counts ORDER BY day", con)


def list_incidents(path: Path | None = None) -> pd.DataFrame:
    with _connect(path) as con:
        return pd.read_sql_query("SELECT * FROM incidents ORDER BY incident_id DESC", con)


def table_columns(path: Path | None = None) -> list[str]:
    with _connect(path) as con:
        return [r[1] for r in con.execute("PRAGMA table_info(incidents)")]
