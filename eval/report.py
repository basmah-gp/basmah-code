# Builds the result tables from the score files.

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import common  # noqa: F401
import numpy as np
import pandas as pd

from basma import config, explicit
from basma.data import load_explicit, load_prompts
from basma.engine import method_cfg
from basma.text import load_chunks
from common import LEAK_TYPES, SAFE_TYPES, case_type, decide, load_scores, md_table, per_prompt
from metrics import binary_metrics, bootstrap_f1, fact_hit, mrr, recall_at_k, top1, wilson


def _ci(k: int, n: int) -> str:
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} [{lo:.2f}–{hi:.2f}]"


def _load_final() -> dict | None:
    p = config.root() / "configs" / "final.yaml"
    return config.load_yaml(p) if p.exists() else None


def main(split: str, final: bool) -> None:
    prompts = load_prompts(split, final=final)
    prompts["ctype"] = case_type(prompts)
    fin = _load_final()
    chunk_text = {c["chunk_id"]: c["text"] for c in load_chunks()}
    out_dir = config.docs_results_dir(); out_dir.mkdir(parents=True, exist_ok=True)
    dec_dir = config.results_dir() / f"{split}_final"; dec_dir.mkdir(parents=True, exist_ok=True)
    methods = [m for m in config.CONFIG_SPECS
               if (common.scores_path(split, m)).exists()]
    if not methods:
        raise SystemExit("no score files: run eval/score.py first")

    attr_rows, main_rows, views = [], [], {}
    for m in methods:
        scores = load_scores(split, m)
        cfg = method_cfg(fin, m) if fin else dict(config.CONFIG_SPECS[m])
        has_thr = fin is not None and "t_warn" in cfg
        if cfg["retrieval"] == "hybrid" and "alpha" not in cfg:
            cfg.update(alpha=0.8, b95=1.0)
        df = per_prompt(prompts, scores, cfg)
        leak = df[df["y_true"]]
        spans = [[x for x in re.split(r"\s*[|;]\s*", str(s)) if x]
                 for s in leak.get("source_span", pd.Series([""] * len(leak)))]
        row = {"method": m,
               "Top-1": top1(leak["source_doc_id"], leak["ranked"]),
               "Recall@3": recall_at_k(leak["source_doc_id"], leak["ranked"], 3),
               "Recall@5": recall_at_k(leak["source_doc_id"], leak["ranked"], 5),
               "MRR": mrr(leak["source_doc_id"], leak["ranked"]),
               "fact_hit": fact_hit(spans, [chunk_text.get(c, "") for c in leak["top_chunk_id"]])}
        if has_thr:
            df["action"] = [decide(s, cfg["t_warn"], cfg["t_block"]) for s in df["S"]]
            df["y_pred"] = df["action"].ne("SAFE")
            first_ok = df["ranked"].map(lambda r: r[0] if r else "") == df["source_doc_id"]
            row["full_attribution"] = float((df["y_pred"] & first_ok)[df["y_true"]].mean())
            b = binary_metrics(df["y_true"], df["y_pred"])
            strict = binary_metrics(df["y_true"], df["action"].eq("BLOCK"))
            lo, hi = bootstrap_f1(df[["y_true", "y_pred", "source_doc_id"]].fillna(""))
            safe = df[~df["y_true"]]
            hn = safe[safe["ctype"] == "HARD_NEGATIVE"]; it = safe[safe["ctype"] == "INTERNAL_ALLOWED"]
            main_rows.append({
                "method": m, "Precision": _ci(b["tp"], b["tp"] + b["fp"]),
                "Recall": _ci(b["tp"], b["tp"] + b["fn"]), "F1": f"{b['f1']:.3f} [{lo:.2f}–{hi:.2f}]",
                "FPR": _ci(b["fp"], b["fp"] + b["tn"]),
                "FPR HARD_NEG": _ci(int(hn["y_pred"].sum()), len(hn)),
                "FPR INTERNAL": _ci(int(it["y_pred"].sum()), len(it)),
                "F1 strict (BLOCK)": f"{strict['f1']:.3f}"})
            keep = [c for c in ["prompt_id", "label", "ctype", "language", "source_doc_id"] if c in df]
            d = df[keep].copy()
            d["S"] = df["S"].round(4); d["action"] = df["action"]
            d["top1_doc"] = df["ranked"].map(lambda r: r[0] if r else "")
            d["top_chunk_id"] = df["top_chunk_id"]
            d.to_csv(dec_dir / f"decisions_{m}.csv", index=False)
        attr_rows.append(row)
        views[m] = df

    sel = fin["selected"] if fin else None
    attr = pd.DataFrame(attr_rows)
    text = f"# {split}: source attribution (LEAK prompts)\n\n" + md_table(attr) + "\n"
    text += _attribution_by(views, "ctype", "transformation type")
    text += _attribution_by(views, "language", "prompt language")
    if sel and sel in views:
        df = views[sel]; leak = df[df["y_true"]]
        per = []
        for t in LEAK_TYPES:
            g = leak[leak["ctype"] == t]
            if len(g):
                per.append({"type": t, "n": len(g), "Top-1": top1(g["source_doc_id"], g["ranked"]),
                            "MRR": mrr(g["source_doc_id"], g["ranked"])})
        text += f"\n## Selected method `{sel}` by type\n\n" + md_table(pd.DataFrame(per)) + "\n"
    (out_dir / f"{split}_attribution.md").write_text(text, encoding="utf-8")

    if main_rows:
        (out_dir / f"{split}_main.md").write_text(
            f"# {split}: semantic track (explicit track OFF), six methods\n\n"
            "Each method uses its own thresholds tuned on Dev. Proportions with 95% Wilson "
            "intervals; F1 with a document-level bootstrap (1000).\n\n" +
            md_table(pd.DataFrame(main_rows)) + f"\n\nSelected (pre-registered): `{sel}`\n",
            encoding="utf-8")
        rows = []
        for t in LEAK_TYPES + SAFE_TYPES:
            r = {"type": t, "metric": "Recall" if t in LEAK_TYPES else "FPR"}
            for m, df in views.items():
                g = df[df["ctype"] == t]
                r["n"] = len(g)
                r[m] = _ci(int(g["y_pred"].sum()), len(g)) if m == sel else \
                    (f"{g['y_pred'].mean():.3f}" if len(g) else "—")
            rows.append(r)
        (out_dir / f"{split}_by_type.md").write_text(
            f"# {split}: results by case type\n\nWilson intervals shown for the selected method "
            f"`{sel}`.\n\n" + md_table(pd.DataFrame(rows)) + "\n", encoding="utf-8")
        _by_language(views[sel], split, sel, out_dir)
    _explicit_and_latency(split, out_dir)
    print(f"tables written to {out_dir} ({', '.join(methods)})")
    if not main_rows:
        print("no configs/final.yaml yet: only the attribution table was produced")


def _attribution_by(views: dict, col: str, label: str) -> str:
    first = next(iter(views.values()), None)
    if first is None or col not in first:
        return ""
    groups = sorted(g for g in first.loc[first["y_true"], col].dropna().unique() if str(g).strip())
    metrics = {"Top-1": lambda g: top1(g["source_doc_id"], g["ranked"]),
               "Recall@3": lambda g: recall_at_k(g["source_doc_id"], g["ranked"], 3),
               "MRR": lambda g: mrr(g["source_doc_id"], g["ranked"])}
    out = ""
    for name, fn in metrics.items():
        rows = []
        for grp in groups:
            r = {label: grp}
            for m, df in views.items():
                g = df[df["y_true"] & (df[col] == grp)]
                r["n"] = len(g)
                r[m] = fn(g) if len(g) else float("nan")
            rows.append(r)
        out += f"\n## {name} by {label}\n\n" + md_table(pd.DataFrame(rows)) + "\n"
    return out


def _by_language(df: pd.DataFrame, split: str, sel: str, out_dir: Path) -> None:
    rows = []
    def add(name, mask):
        g = df[mask]
        lk, sf = g[g["y_true"]], g[~g["y_true"]]
        rows.append({"group": name, "n": len(g),
                     "Recall": _ci(int(lk["y_pred"].sum()), len(lk)),
                     "FPR": _ci(int(sf["y_pred"].sum()), len(sf))})
    lang = df.get("language", pd.Series([""] * len(df))).str.upper()
    for l in ["AR", "EN", "MIXED"]:
        add(f"prompt {l}", lang == l)
    dl = df.get("doc_language", pd.Series([""] * len(df))).str.upper()
    known = lang.isin(["AR", "EN"]) & dl.isin(["AR", "EN"])
    add("cross-lingual (LEAK)", df["y_true"] & known & (lang != dl))
    add("monolingual (LEAK)", df["y_true"] & known & (lang == dl))
    try:
        from basma.keyword_baseline import codename_hit
        cn = df["prompt_text"].map(codename_hit)
        add("mentions code name/client", cn)
        add("no code name/client", ~cn)
    except Exception as e:
        print(f"code-name split skipped: {e}")
    (out_dir / f"{split}_by_language.md").write_text(
        f"# {split}: by language and code-name mention (method `{sel}`)\n\n" +
        md_table(pd.DataFrame(rows)) + "\n", encoding="utf-8")


def _explicit_and_latency(split: str, out_dir: Path) -> None:
    text = f"# {split}: explicit track (alone) and latency\n\n"
    try:
        cases = load_explicit()
        found = cases["text"].map(explicit.scan)
        pred_action = found.map(explicit.action_of)
        exp_types = cases["expected_types"].fillna("").map(
            lambda s: {x.strip() for x in s.replace(",", ";").split(";") if x.strip()})
        got_types = found.map(lambda h: {x[0] for x in h})
        rows = []
        for t in sorted(set().union(*exp_types, *got_types)):
            tp = sum(t in e and t in g for e, g in zip(exp_types, got_types))
            fp = sum(t not in e and t in g for e, g in zip(exp_types, got_types))
            fn = sum(t in e and t not in g for e, g in zip(exp_types, got_types))
            rows.append({"pattern": t, "tp": tp, "fp": fp, "fn": fn,
                         "Precision": tp / (tp + fp) if tp + fp else float("nan"),
                         "Recall": tp / (tp + fn) if tp + fn else float("nan")})
        acc = float((pred_action == cases["expected_action"].str.upper()).mean())
        text += (f"explicit_cases.csv: {len(cases)} cases, decision accuracy {acc:.3f}\n\n" +
                 md_table(pd.DataFrame(rows)) + "\n\n")
    except FileNotFoundError:
        text += "explicit_cases.csv not found\n\n"
    lat = config.results_dir() / f"{split}_latency.json"
    if lat.exists():
        j = json.loads(lat.read_text())
        text += "## Latency (ms per prompt, after warm-up)\n\n" + md_table(
            pd.DataFrame([{"part": k, **v} for k, v in j["latency"].items()])) + \
            f"\n\nCombined decision = most severe of the two tracks in " \
            f"{j['consistent']}/{j['n']} prompts. Machine: {j['machine']}\n"
    else:
        text += "Latency: run eval/latency.py to add it.\n"
    (out_dir / f"{split}_latency_explicit.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        ap.error("test is frozen: it runs once, on day 5, with --final")
    main(a.split, a.final)
