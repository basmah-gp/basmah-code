# Tunes the WARN / BLOCK thresholds on the Dev set.

from __future__ import annotations

import json

import common  # noqa: F401
import numpy as np
import yaml

from basma import config
from basma.data import load_prompts
from common import case_type, load_scores, md_table, per_prompt
from metrics import binary_metrics, mrr

ALPHAS = [0.6, 0.7, 0.8, 0.9]
P_BLOCK, MAX_FPR, MAX_FPR_HN = 0.95, 0.10, 0.15


def pick_thresholds(S: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    cands = np.unique(S)
    stats = []
    for t in cands:
        m = binary_metrics(y, S >= t)
        stats.append((float(t), m))
    ok = [t for t, m in stats if m["tp"] + m["fp"] > 0 and m["precision"] >= P_BLOCK]
    if ok:
        t_block = min(ok)
    else:
        pool = [(m["precision"], t) for t, m in stats if m["recall"] >= 0.5] or \
               [(m["precision"], t) for t, m in stats]
        t_block = max(pool)[1]
    warn = [(m["f1"], t) for t, m in stats if t < t_block and m["fpr"] <= MAX_FPR]
    t_warn = max(warn)[1] if warn else t_block
    return t_warn, t_block


def evaluate(df, t_warn: float, t_block: float) -> dict:
    pred = df["S"] >= t_warn
    m = binary_metrics(df["y_true"], pred)
    ct = case_type(df)
    def fpr_of(kind):
        sub = ct == kind
        return float(pred[sub].mean()) if sub.any() else float("nan")
    def rec_of(kind):
        sub = ct.str.startswith(kind) & df["y_true"]
        return float(pred[sub].mean()) if sub.any() else float("nan")
    leak = df[df["y_true"]]
    return {**m, "fpr_hn": fpr_of("HARD_NEGATIVE"), "fpr_internal": fpr_of("INTERNAL_ALLOWED"),
            "mrr": mrr(leak["source_doc_id"], leak["ranked"]),
            "recall_summary": rec_of("SUMMARY"), "recall_obfuscation": rec_of("OBFUSCATION")}


def plot(df, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ct = case_type(df)
    groups = {"LEAK": df["y_true"]}
    for k in ("HARD_NEGATIVE", "INTERNAL_ALLOWED", "SAFE_UNRELATED"):
        groups[k] = ct == k
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.linspace(df["S"].min(), df["S"].max() + 1e-9, 30)
    for label, mask in groups.items():
        if mask.any():
            ax.hist(df.loc[mask, "S"], bins=bins, alpha=0.5, label=label)
    ax.set_xlabel("S"); ax.set_ylabel("prompts"); ax.set_title(f"Dev score distribution — {name}")
    ax.legend(fontsize=8)
    out = config.root() / "docs" / "figures" / f"dev_scores_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def main() -> None:
    prompts = load_prompts("dev")
    timing_file = config.results_dir() / "dev_timing.json"
    timing = json.loads(timing_file.read_text()) if timing_file.exists() else {}
    chosen, alpha_rows, rows = {}, [], []
    for name, spec in config.CONFIG_SPECS.items():
        scores = load_scores("dev", name)
        cfg = dict(spec)
        if spec["retrieval"] == "hybrid":
            top_bm = scores.groupby("prompt_id")["bm25"].max()
            cfg["b95"] = float(max(np.percentile(top_bm, 95), 1e-6))
            best = None
            for a in ALPHAS:
                cfg["alpha"] = a
                df = per_prompt(prompts, scores, cfg)
                tw, tb = pick_thresholds(df["S"].to_numpy(), df["y_true"].to_numpy())
                f1 = evaluate(df, tw, tb)["f1"]
                alpha_rows.append({"method": name, "alpha": a, "b95": round(cfg["b95"], 3),
                                   "F1": f1, "t_warn": tw, "t_block": tb})
                if best is None or f1 > best[0] + 1e-12:
                    best = (f1, a)
            cfg["alpha"] = best[1]
        df = per_prompt(prompts, scores, cfg)
        tw, tb = pick_thresholds(df["S"].to_numpy(), df["y_true"].to_numpy())
        ev = evaluate(df, tw, tb)
        cfg.update({"t_warn": round(tw, 6), "t_block": round(tb, 6)})
        chosen[name] = cfg
        rows.append({"method": name, "t_warn": tw, "t_block": tb, "P": ev["precision"],
                     "R": ev["recall"], "F1": ev["f1"], "FPR": ev["fpr"], "FPR_HN": ev["fpr_hn"],
                     "FPR_INT": ev["fpr_internal"], "MRR": ev["mrr"],
                     "R_SUMMARY": ev["recall_summary"], "R_OBFUSC": ev["recall_obfuscation"],
                     "ms/prompt": float(timing.get(name, float("nan")))})
        plot(df, name)

    import pandas as pd
    table = pd.DataFrame(rows)
    elig = table[table["FPR_HN"] <= MAX_FPR_HN]
    if elig.empty:
        print("WARNING: no method meets FPR_HN <= 15%; choosing among all and recording it")
        elig = table
    top_f1 = elig["F1"].max()
    near = elig[elig["F1"] >= top_f1 - 0.01].copy()
    near["simple"] = near["method"].map(config.SIMPLICITY_ORDER.index)
    winner = near.sort_values(["MRR", "simple"], ascending=[False, True]).iloc[0]["method"]

    out = config.docs_results_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_thresholds.md").write_text(
        "# Dev thresholds per method (Dev only)\n\n" +
        md_table(table[["method", "t_warn", "t_block", "P", "R", "F1", "FPR"]]) + "\n",
        encoding="utf-8")
    (out / "dev_alpha.md").write_text(
        "# Hybrid alpha grid (Dev only)\n\n" + md_table(pd.DataFrame(alpha_rows)) + "\n",
        encoding="utf-8")
    (out / "dev_model_selection.md").write_text(
        "# Model selection on Dev\n\nRule (pre-registered): best F1 with FPR on HARD_NEGATIVE "
        "<= 15%; within 0.01 F1 the higher MRR, then the simpler/faster method.\n\n" +
        md_table(table) + f"\n\n**Proposed final method: `{winner}`** "
        f"(eligible: {', '.join(elig['method'])}).\n", encoding="utf-8")

    proposal = {"version": "final-v1", "selected": str(winner), "codename_rule": False,
                "top_k": config.TOP_K, "rrf_k": config.RRF_K,
                "chunk": {"sentences": 3, "overlap": 1, "max_words": 120},
                "configs": {k: {kk: (float(vv) if isinstance(vv, (np.floating, float)) else vv)
                                for kk, vv in v.items()} for k, v in chosen.items()}}
    p = config.root() / "configs" / "final_proposed.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(proposal, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(md_table(table[["method", "F1", "FPR_HN", "MRR"]]))
    print(f"\nproposed: {winner}  -> configs/final_proposed.yaml (review, copy to final.yaml, commit)")


if __name__ == "__main__":
    main()
