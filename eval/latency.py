# Measures the latency of each track and of the full engine.

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import common  # noqa: F401
import numpy as np

from basma import config, explicit, retrieval
from basma.data import load_prompts
from basma.engine import Basma, semantic_decision


def _ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        pass
    if os.name == "nt":
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = _MemStatus()
        m.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.ullTotalPhys / 2**30
    return float("nan")


def machine() -> str:
    ram = _ram_gb()
    return f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs, {ram:.0f} GB RAM, " \
           f"Python {platform.python_version()}"


def main(split: str, final: bool, n: int) -> None:
    fin = config.load_yaml("configs/final.yaml")
    eng = Basma(fin, log=False)
    prompts = load_prompts(split, final=final)["prompt_text"].tolist()[:n]
    t_exp, t_sem, t_all, consistent = [], [], [], 0
    for p in prompts:
        t0 = time.perf_counter(); hits = explicit.scan(p); t_exp.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); rows = retrieval.retrieve(p, eng.cfg)
        a2, _ = semantic_decision(rows, eng.cfg); t_sem.append((time.perf_counter() - t0) * 1e3)
        r = eng.check(p); t_all.append(r["latency_ms"])
        expect = max(explicit.action_of(hits), a2, key=lambda a: config.SEVERITY[a])
        consistent += int(r["action"] == expect)
    def pct(v):
        return {"p50": round(float(np.percentile(v, 50)), 1), "p95": round(float(np.percentile(v, 95)), 1)}
    out = {"n": len(prompts), "consistent": consistent, "machine": machine(),
           "selected": fin["selected"],
           "latency": {"explicit": pct(t_exp), "semantic": pct(t_sem), "total": pct(t_all)}}
    path = config.results_dir() / f"{split}_latency.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if out["latency"]["total"]["p95"] > 2000:
        print("p95 > 2 s: try top_k: 10 on Dev and record it as a decision BEFORE day 5")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        ap.error("test is frozen: it runs once, on day 5, with --final")
    main(a.split, a.final, a.n)
