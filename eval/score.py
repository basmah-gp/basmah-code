# Computes retrieval scores for the six methods.

from __future__ import annotations

import argparse
import time

import common  # noqa: F401  (sets sys.path)
import pandas as pd

from basma import config
from basma.data import load_prompts
from basma.retrieval import release_models, retrieve
from common import SCORE_COLS, scores_path


def run(split: str, final: bool, names: list[str]) -> None:
    import json
    prompts = load_prompts(split, final=final)
    timing_file = config.results_dir() / f"{split}_timing.json"
    timing = json.loads(timing_file.read_text()) if timing_file.exists() else {}
    order = sorted(names, key=lambda n: str(config.CONFIG_SPECS[n].get("model", "")))
    prev_model = None
    for name in order:
        cfg = dict(config.CONFIG_SPECS[name], top_k=config.TOP_K, rrf_k=config.RRF_K)
        if prev_model and cfg.get("model") != prev_model:
            release_models()
        prev_model = cfg.get("model") or prev_model
        retrieve("warm up", cfg)
        t0 = time.perf_counter()
        rows = []
        for pid, text in zip(prompts["prompt_id"], prompts["prompt_text"]):
            for rank, r in enumerate(retrieve(text, cfg), start=1):
                rows.append({"prompt_id": pid, "rank": rank, **{k: r[k] for k in SCORE_COLS[2:]}})
        out = scores_path(split, name)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=SCORE_COLS).to_csv(out, index=False)
        secs = time.perf_counter() - t0
        timing[name] = round(1000 * secs / max(1, len(prompts)), 1)
        print(f"{name:11s} {len(prompts)} prompts  {secs:6.1f}s  -> {out}")
    timing_file.parent.mkdir(parents=True, exist_ok=True)
    timing_file.write_text(json.dumps(timing, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--final", action="store_true", help="required for test (day 5 only)")
    ap.add_argument("--configs", nargs="*", default=list(config.CONFIG_SPECS))
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        ap.error("test is frozen: it runs once, on day 5, with --final")
    run(a.split, a.final, a.configs)
