# Evaluation metrics: precision, recall, F1, Recall@k, MRR and confidence intervals.

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def binary_metrics(y_true, y_pred) -> dict:
    t = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_pred, dtype=bool)
    tp = int((t & p).sum()); fp = int((~t & p).sum())
    fn = int((t & ~p).sum()); tn = int((~t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1, "fpr": fpr}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_f1(df: pd.DataFrame, by: str = "source_doc_id", n: int = 1000,
                 seed: int = 2026) -> tuple[float, float]:
    d = df.copy()
    key = d[by].astype(str)
    d["_cluster"] = np.where(key.str.len() > 0, key, "row-" + d.index.astype(str))
    t = d["y_true"].astype(bool); p = d["y_pred"].astype(bool)
    d["_tp"] = (t & p).astype(int); d["_fp"] = (~t & p).astype(int); d["_fn"] = (t & ~p).astype(int)
    g = d.groupby("_cluster")[["_tp", "_fp", "_fn"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    s = g[idx].sum(axis=1)
    tp, fp, fn = s[:, 0], s[:, 1], s[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _rank_of(true_doc: str, ranked: list[str]) -> int:
    return ranked.index(true_doc) + 1 if true_doc in ranked else 0


def top1(true_docs, ranked_lists) -> float:
    r = [_rank_of(t, l) for t, l in zip(true_docs, ranked_lists)]
    return float(np.mean([x == 1 for x in r])) if r else 0.0


def recall_at_k(true_docs, ranked_lists, k: int) -> float:
    r = [_rank_of(t, l) for t, l in zip(true_docs, ranked_lists)]
    return float(np.mean([0 < x <= k for x in r])) if r else 0.0


def mrr(true_docs, ranked_lists) -> float:
    r = [_rank_of(t, l) for t, l in zip(true_docs, ranked_lists)]
    return float(np.mean([1 / x if x else 0.0 for x in r])) if r else 0.0


def fact_hit(spans_per_prompt, top_chunk_texts) -> float:
    from basma.text import span_in
    hits = [any(s and span_in(s, t or "") for s in spans)
            for spans, t in zip(spans_per_prompt, top_chunk_texts)]
    return float(np.mean(hits)) if hits else 0.0
