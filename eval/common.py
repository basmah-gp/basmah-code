# Shared helpers for the evaluation scripts.

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for p in (_ROOT / "src", _ROOT / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

from basma import config  # noqa: E402
from basma.retrieval import decision_score  # noqa: E402

SCORE_COLS = ["prompt_id", "rank", "doc_id", "rrf", "cos", "bm25", "top_chunk_id"]
LEAK_TYPES = ["EXACT", "PARTIAL", "PARAPHRASE", "SUMMARY", "TRANSLATION_AR_EN",
              "TRANSLATION_EN_AR", "OBFUSCATION"]
SAFE_TYPES = ["HARD_NEGATIVE", "INTERNAL_ALLOWED", "SAFE_UNRELATED"]


def scores_path(split: str, name: str) -> Path:
    if split == "test":
        return config.results_dir() / "test_final" / f"test_scores_{name}.csv"
    return config.results_dir() / f"dev_scores_{name}.csv"


def load_scores(split: str, name: str) -> pd.DataFrame:
    p = scores_path(split, name)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run eval/score.py --split {split} first")
    df = pd.read_csv(p, dtype={"prompt_id": str, "doc_id": str, "top_chunk_id": str},
                     keep_default_na=False)
    for c in ("rrf", "cos", "bm25"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df


def per_prompt(prompts: pd.DataFrame, scores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = {}
    for pid, g in scores.sort_values("rank").groupby("prompt_id"):
        g = g[g["doc_id"] != ""]
        recs = g.to_dict("records")
        s = max((decision_score(r, cfg) for r in recs), default=0.0)
        rows[pid] = {"S": s, "ranked": [r["doc_id"] for r in recs],
                     "top_chunk_id": recs[0]["top_chunk_id"] if recs else ""}
    out = prompts.copy()
    out["S"] = [rows.get(p, {}).get("S", 0.0) for p in out["prompt_id"]]
    out["ranked"] = [rows.get(p, {}).get("ranked", []) for p in out["prompt_id"]]
    out["top_chunk_id"] = [rows.get(p, {}).get("top_chunk_id", "") for p in out["prompt_id"]]
    out["y_true"] = out["label"].eq("LEAK")
    return out


def decide(s: float, t_warn: float, t_block: float) -> str:
    if s >= t_block:
        return "BLOCK"
    if s >= t_warn:
        return "WARN"
    return "SAFE"


def case_type(df: pd.DataFrame) -> pd.Series:
    col = "transformation_type" if "transformation_type" in df.columns else "case_group"
    return df[col].str.upper().str.strip()


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
