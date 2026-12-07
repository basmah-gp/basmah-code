# Compares the app engine with the saved Dev decisions.

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basma import config  # noqa: E402

DEV = ROOT / "data" / "prompts" / "dev.csv"
DEC_DIR = ROOT / "data" / "results" / "dev_final"


def decisions() -> pd.DataFrame:
    files = sorted(DEC_DIR.glob("decisions_*bge*.csv"))
    if not files:
        sys.exit(f"no decisions_*bge*.csv in {DEC_DIR}")
    print(f"reference: {files[0].name}")
    return pd.read_csv(files[0])


def sample(dec: pd.DataFrame) -> pd.DataFrame:
    lab = pd.read_csv(DEV, usecols=["prompt_id", "label"]).set_index("prompt_id")["label"]
    leak = dec["prompt_id"].map(lab).eq("LEAK")
    groups = [
        dec[dec["action"] == "BLOCK"].sample(3, random_state=42),
        dec[dec["action"] == "WARN"].sample(3, random_state=42),
        dec[(dec["action"] == "SAFE") & ~leak].sample(2, random_state=42),
        dec[(dec["action"] == "SAFE") & leak].sample(2, random_state=42),
    ]
    out = pd.concat(groups).reset_index(drop=True)
    out.index += 1
    return out


EXPL = ROOT / "data" / "explicit" / "explicit_cases.csv"


def explicit_cases() -> pd.DataFrame:
    return pd.read_csv(EXPL, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def xsample(df: pd.DataFrame) -> pd.DataFrame:
    want = {"BLOCK": 4, "WARN": 2, "SAFE": 2}
    act = df["expected_action"].str.strip().str.upper()
    parts = [df[act == a].sample(min(n, int((act == a).sum())), random_state=42) for a, n in want.items()]
    out = pd.concat(parts).reset_index(drop=True)
    out.index += 1
    return out


def explicit_main(mode: str) -> None:
    df = explicit_cases()
    if mode == "xpick":
        print(xsample(df)[["case_id", "language", "expected_action", "expected_types"]].to_string())
    elif mode == "xcopy":
        k = int(sys.argv[2])
        r = xsample(df).loc[k]
        subprocess.run("clip", input=r["text"].encode("utf-16le"), check=True)
        print(f"explicit case {k} ({r['case_id']}) copied to the clipboard.")
    else:
        from basma.engine import Basma
        eng = Basma(config.load_yaml("configs/final.yaml"), log=False)
        rows = []
        for r in df.itertuples():
            out = eng.check(r.text, user_ref="explicit-check")
            exp_t = sorted(t for t in r.expected_types.split(";") if t)
            rows.append({"case_id": r.case_id, "expected": r.expected_action.strip().upper(),
                         "explicit": out["explicit_action"], "final": out["action"],
                         "types_ok": out["explicit_types"] == exp_t})
        res = pd.DataFrame(rows)
        ok = res["explicit"] == res["expected"]
        print(f"cases: {len(res)}")
        print(f"explicit action same as expected: {int(ok.sum())}/{len(res)}")
        print(f"detected types same as expected: {int(res['types_ok'].sum())}/{len(res)}")
        print(f"final action raised by semantic track: {int((res['final'] != res['explicit']).sum())}")
        if (~ok).any():
            print("\nmismatches (IDs only):")
            print(res.loc[~ok, ["case_id", "expected", "explicit"]].to_string(index=False))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "pick"
    if mode in ("xall", "xpick", "xcopy"):
        return explicit_main(mode)
    dec = decisions()
    if mode == "pick":
        s = sample(dec)
        print(s[["prompt_id", "language", "action", "top1_doc"]]
              .rename(columns={"action": "expected", "top1_doc": "expected_doc"}).to_string())
        print("\nSAFE rows 9-10 are leaks the engine misses on Dev (false negatives).")
    elif mode == "copy":
        k = int(sys.argv[2])
        pid = sample(dec).loc[k, "prompt_id"]
        text = pd.read_csv(DEV).set_index("prompt_id").loc[pid, "prompt_text"]
        subprocess.run("clip", input=str(text).encode("utf-16le"), check=True)
        print(f"case {k} ({pid}) copied to the clipboard. Paste it in the app, then clear the clipboard.")
    elif mode == "all":
        from basma.engine import Basma
        cfg_path = "configs/final.yaml"
        eng = Basma(config.load_yaml(cfg_path), log=False)
        dev = pd.read_csv(DEV).set_index("prompt_id")
        rows = []
        for _, r in dec.iterrows():
            out = eng.check(str(dev.loc[r["prompt_id"], "prompt_text"]), user_ref="dev-check")
            rows.append({"prompt_id": r["prompt_id"], "expected": r["action"],
                         "semantic": out["semantic_action"], "final": out["action"],
                         "doc_ok": (out["source_doc_id"] or "") == (r["top1_doc"] if r["action"] != "SAFE" else ""),
                         "ms": out["latency_ms"]})
        res = pd.DataFrame(rows)
        same = res["semantic"] == res["expected"]
        print(f"prompts: {len(res)}")
        print(f"semantic action same as Dev decisions: {int(same.sum())}/{len(res)}")
        print(f"source doc same (WARN/BLOCK): {int(res.loc[res['expected'] != 'SAFE', 'doc_ok'].sum())}"
              f"/{int((res['expected'] != 'SAFE').sum())}")
        print(f"final action changed by explicit track: {int((res['final'] != res['semantic']).sum())}")
        print(f"latency p50 {res['ms'].median():.1f} ms, p95 {res['ms'].quantile(.95):.1f} ms")
        if (~same).any():
            print("\nmismatches (IDs only):")
            print(res.loc[~same, ["prompt_id", "expected", "semantic"]].to_string(index=False))
    else:
        sys.exit("usage: python scripts/dev_ui_check.py all|pick|copy N|xall|xpick|xcopy N")


if __name__ == "__main__":
    main()
