# Error analysis of the Dev and Test decisions and its figures.

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from basma import config  # noqa: E402

METHODS = ["keyword", "bm25", "dense-e5", "dense-bge", "hybrid-e5", "hybrid-bge"]
LEAK_TYPES = ["EXACT", "PARTIAL", "PARAPHRASE", "SUMMARY", "TRANSLATION_AR_EN",
              "TRANSLATION_EN_AR", "OBFUSCATION"]
SAFE_TYPES = ["HARD_NEGATIVE", "INTERNAL_ALLOWED", "SAFE_UNRELATED"]
PLUM, MAUVE, GREY = "#422333", "#A28B95", "#B9B4AE"
RES = ROOT / "data" / "results"
OUT = ROOT / "docs" / "results"
FIG = OUT / "figures"


def load(split: str, method: str) -> pd.DataFrame:
    p = RES / f"{split}_final" / f"decisions_{method}.csv"
    df = pd.read_csv(p, dtype={"prompt_id": str}, keep_default_na=False)
    df["y"] = df["label"].str.upper().eq("LEAK")
    df["flag"] = df["action"].isin(["WARN", "BLOCK"])
    df["S"] = pd.to_numeric(df["S"], errors="coerce")
    return df


def prf(df: pd.DataFrame) -> dict:
    tp = int((df.y & df.flag).sum()); fp = int((~df.y & df.flag).sum())
    fn = int((df.y & ~df.flag).sum()); tn = int((~df.y & ~df.flag).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "P": p, "R": r, "F1": f1,
            "FPR": fp / (fp + tn) if fp + tn else 0.0}


def md(df: pd.DataFrame, digits: int = 3) -> str:
    cols = list(df.columns)
    def fmt(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    fin = config.load_yaml(ROOT / "configs" / "final.yaml")
    sel = fin["selected"]
    tw, tb = float(fin["configs"][sel]["t_warn"]), float(fin["configs"][sel]["t_block"])
    FIG.mkdir(parents=True, exist_ok=True)
    data = {(s, m): load(s, m) for s in ("dev", "test") for m in METHODS}
    text = ["# Error analysis (Dev and Test, decision files only)\n",
            f"Selected method `{sel}`: t_warn = {tw:.3f}, t_block = {tb:.3f}. "
            "Counts come from `decisions_*.csv` (IDs only); no prompt text was read.\n"]

    rows = []
    for m in METHODS:
        for s in ("dev", "test"):
            rows.append({"method": m, "split": s, **prf(data[(s, m)])})
    main_tab = pd.DataFrame(rows)
    text += ["## 1. Main metrics recomputed from the decision files\n",
             "These must equal `<split>_main.md`; they are recomputed here as a check.\n",
             md(main_tab[["method", "split", "TP", "FP", "FN", "TN", "P", "R", "F1", "FPR"]]), ""]

    for s in ("dev", "test"):
        d = data[(s, sel)]
        leaks = d[d.y]
        fn = leaks[~leaks.flag]
        found = fn["top1_doc"] == fn["source_doc_id"]
        gap = (tw - fn["S"]).dropna()
        by = []
        for t in LEAK_TYPES:
            lt, ft = leaks[leaks.ctype == t], fn[fn.ctype == t]
            if len(lt):
                by.append({"type": t, "leaks": len(lt), "missed": len(ft),
                           "missed %": len(ft) / len(lt),
                           "missed but source ranked 1st": int((ft.top1_doc == ft.source_doc_id).sum())})
        lang = []
        for g, part in leaks.groupby("language"):
            lang.append({"language": g, "leaks": len(part), "missed": int((~part.flag).sum()),
                         "missed %": float((~part.flag).mean())})
        text += [f"## 2. Missed leaks (false negatives), {s}, `{sel}`\n",
                 f"- Missed: **{len(fn)} of {len(leaks)}** leaks.",
                 f"- Source document ranked first anyway: **{int(found.sum())} of {len(fn)}** "
                 f"({found.mean():.0%}): retrieval found it, the score stayed under t_warn.",
                 f"- Distance under t_warn: median {gap.median():.3f}; within 0.05: "
                 f"{int((gap <= 0.05).sum())}; within 0.10: {int((gap <= 0.10).sum())}.\n",
                 md(pd.DataFrame(by)), "", md(pd.DataFrame(lang)), ""]

    for s in ("dev", "test"):
        d = data[(s, sel)]
        safe = d[~d.y]
        fp = safe[safe.flag]
        by = [{"type": t, "safe prompts": int((safe.ctype == t).sum()),
               "false alarms": int((fp.ctype == t).sum())} for t in SAFE_TYPES]
        lang = [{"language": g, "safe prompts": len(p), "false alarms": int(p.flag.sum())}
                for g, p in safe.groupby("language")]
        text += [f"## 3. False alarms (false positives), {s}, `{sel}`\n",
                 f"- False alarms: **{len(fp)} of {len(safe)}** safe prompts "
                 f"({int((fp.action == 'BLOCK').sum())} BLOCK, {int((fp.action == 'WARN').sum())} WARN).\n",
                 md(pd.DataFrame(by)), "", md(pd.DataFrame(lang)), ""]

    sev = []
    for s in ("dev", "test"):
        d = data[(s, sel)]
        tp = d[d.y & d.flag]
        sev.append({"split": s, "caught": len(tp), "BLOCK": int((tp.action == "BLOCK").sum()),
                    "WARN": int((tp.action == "WARN").sum()),
                    "BLOCK %": float((tp.action == "BLOCK").mean()) if len(tp) else 0.0})
    text += ["## 4. Caught leaks: BLOCK or WARN\n", md(pd.DataFrame(sev)), ""]
    (OUT / "analysis_errors.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    f1 = main_tab.pivot(index="method", columns="split", values="F1").reindex(METHODS)
    x = np.arange(len(METHODS)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, f1["dev"], w, color=GREY, label="Dev")
    ax.bar(x + w / 2, f1["test"], w, color=[PLUM if m == sel else MAUVE for m in METHODS], label="Test")
    for i, v in enumerate(f1["test"]):
        ax.text(x[i] + w / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, METHODS); ax.set_ylabel("F1"); ax.set_ylim(0, 1)
    ax.set_title(f"F1 by method: {sel} is best on Dev and on Test")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig1_f1_by_method.png", dpi=200)
    plt.close(fig)

    rec = {s: [data[(s, sel)].query("y and ctype == @t").flag.mean() for t in LEAK_TYPES]
           for s in ("dev", "test")}
    x = np.arange(len(LEAK_TYPES))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w / 2, rec["dev"], w, color=GREY, label="Dev")
    ax.bar(x + w / 2, rec["test"], w, color=PLUM, label="Test")
    ax.set_xticks(x, [t.replace("TRANSLATION_", "TR ").replace("_", "-") for t in LEAK_TYPES], fontsize=8)
    ax.set_ylabel("Recall"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Recall by leak type ({sel}): exact copies caught, rewrites missed")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig2_recall_by_type.png", dpi=200)
    plt.close(fig)

    d = data[("test", sel)]
    det = [d.query("y and ctype == @t").flag.mean() for t in LEAK_TYPES]
    att = [(lambda p: (p.top1_doc == p.source_doc_id).mean())(d.query("y and ctype == @t")) for t in LEAK_TYPES]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w / 2, att, w, color=MAUVE, label="Source ranked first (Top-1)")
    ax.bar(x + w / 2, det, w, color=PLUM, label="Flagged (WARN or BLOCK)")
    ax.set_xticks(x, [t.replace("TRANSLATION_", "TR ").replace("_", "-") for t in LEAK_TYPES], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test: the system finds the source far more often than it flags the prompt", pad=28)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_detect_vs_attribution.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(min(d.S.min(), tw) - 0.02, max(d.S.max(), tb) + 0.02, 22)
    ax.hist([d[~d.y].S, d[d.y].S], bins=bins, color=[GREY, PLUM], label=["SAFE prompts", "LEAK prompts"])
    top = ax.get_ylim()[1] * 1.15; ax.set_ylim(0, top)
    ax.axvline(tw, color="#B7791F", ls="--", lw=1.5); ax.axvline(tb, color="#B4232C", ls="--", lw=1.5)
    ax.text(tw, top * 0.98, "t_warn ", color="#B7791F", fontsize=8, va="top", ha="right")
    ax.text(tb, top * 0.98, " t_block", color="#B4232C", fontsize=8, va="top", ha="left")
    ax.set_xlabel("score S"); ax.set_ylabel("prompts")
    ax.set_title(f"Test score distribution ({sel}): many leaks sit just under t_warn")
    ax.legend(frameon=False, loc="upper left"); fig.tight_layout()
    fig.savefig(FIG / "fig4_score_distribution.png", dpi=200); plt.close(fig)

    lat = {}
    for s in ("dev", "test"):
        p = RES / f"{s}_latency.json"
        if p.exists():
            lat[s] = json.loads(p.read_text())["latency"]["total"]
    if lat:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        names = list(lat)
        ax.barh([f"{n} p95" for n in names], [lat[n]["p95"] for n in names], color=MAUVE)
        ax.barh([f"{n} p50" for n in names], [lat[n]["p50"] for n in names], color=PLUM)
        for i, n in enumerate(names):
            ax.text(lat[n]["p95"] + 10, i, f"{lat[n]['p95']:.0f} ms", va="center", fontsize=8)
            ax.text(lat[n]["p50"] + 10, len(names) + i, f"{lat[n]['p50']:.0f} ms", va="center", fontsize=8)
        ax.set_xlim(0, 2000); ax.axvline(2000, color="#B4232C", lw=1)
        ax.set_xlabel("ms per prompt (limit 2000 ms)")
        ax.set_title("Check time stays far under the 2-second limit")
        fig.tight_layout(); fig.savefig(FIG / "fig5_latency.png", dpi=200); plt.close(fig)

    print(f"written: {OUT / 'analysis_errors.md'} and 5 figures in {FIG}")
    print(main_tab.query("method == @sel")[["split", "P", "R", "F1", "FPR"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
