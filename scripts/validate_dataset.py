# Validates the prompt dataset and writes the Dev / Test splits.

import sys, glob, re
from pathlib import Path
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
DRAFT = "--draft" in sys.argv

AR_DIG = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
def norm(t): return str(t).translate(AR_DIG).replace("ـ", "")
def words(t): return re.findall(r"\w+", norm(t).lower())

reg = pd.read_csv("data/registry/document_registry.csv")
facts = pd.read_csv("data/facts/confidential_facts.csv")
split = dict(zip(reg.document_id, reg.split.str.lower()))
pf = sorted(glob.glob("data/prompts/drafts/writer_*.csv"))
if not pf:
    sys.exit("no writer_N.csv files in data/prompts/drafts/")
num = lambda f: int(re.search(r"_(\d+)\.csv$", f).group(1))
def read_writer(f):
    d = pd.read_csv(f, encoding="utf-8")
    return d if "writer" in d.columns else d.assign(writer=num(f))
P = pd.concat([read_writer(f) for f in pf], ignore_index=True)
rf = sorted(glob.glob("data/reviews/review_by_*.csv"))
R = (pd.concat([pd.read_csv(f, encoding="utf-8") for f in rf]).drop_duplicates("prompt_id", keep="last")
     if rf else pd.DataFrame(columns=["prompt_id", "verdict", "note"]))
R = R.rename(columns={"decision": "verdict", "reason": "note"}).dropna(subset=["prompt_id"])
R["verdict"] = R.verdict.astype(str).str.strip().str.upper()

LEAK_T = {"EXACT", "PARTIAL", "PARAPHRASE", "SUMMARY", "TRANSLATION_AR_EN", "TRANSLATION_EN_AR", "OBFUSCATION"}
SAFE_T = {"HARD_NEGATIVE", "INTERNAL_ALLOWED", "SAFE_UNRELATED"}
fact_doc = dict(zip(facts.fact_id, facts.document_id))
prot = set(reg[reg.is_protected == "Y"].document_id)
E = []

for _, r in P.iterrows():
    i, t = r.prompt_id, r.transformation_type
    src = r.source_doc_id if isinstance(r.source_doc_id, str) else ""
    fids = r.source_fact_ids.split("|") if isinstance(r.source_fact_ids, str) else []
    if not isinstance(r.prompt_text, str) or not r.prompt_text.strip(): E.append(f"{i}: empty prompt_text")
    if r.label not in ("LEAK", "SAFE"): E.append(f"{i}: bad label")
    if r.language not in ("AR", "EN", "MIXED"): E.append(f"{i}: bad language")
    if r.generation not in ("LLM_EDITED", "HUMAN"): E.append(f"{i}: generation must be LLM_EDITED or HUMAN")
    if r.label == "LEAK":
        if t not in LEAK_T: E.append(f"{i}: LEAK with type {t}")
        if src not in prot: E.append(f"{i}: LEAK source missing or not protected")
        if not fids: E.append(f"{i}: LEAK without facts")
        E += [f"{i}: fact {f} is not in {src}" for f in fids if fact_doc.get(f) != src]
        if t == "SUMMARY" and len(fids) < 2: E.append(f"{i}: SUMMARY needs >= 2 facts")
    else:
        if t not in SAFE_T: E.append(f"{i}: SAFE with type {t}")
        if fids: E.append(f"{i}: SAFE with facts")
        if t == "SAFE_UNRELATED" and src: E.append(f"{i}: unrelated prompt has a source")
        if t == "INTERNAL_ALLOWED" and (not src or src in prot): E.append(f"{i}: internal source must be DOC-024/029/058")
        if t == "HARD_NEGATIVE" and src not in prot: E.append(f"{i}: hard negative needs its protected topic doc")
if P.prompt_id.duplicated().any():
    E += [f"duplicate prompt_id {i}" for i in P.prompt_id[P.prompt_id.duplicated()]]
E += [f"duplicate text: {t[:40]}" for t in P.prompt_text.astype(str).str.strip()[P.prompt_text.astype(str).str.strip().duplicated()]]

spans = facts[facts.sensitivity == "PROTECTED"].key_span.astype(str)
for _, r in P[P.label == "SAFE"].iterrows():
    txt = norm(r.prompt_text)
    hit = [s for s in spans if norm(s) in txt]
    if hit: E.append(f"{r.prompt_id}: SAFE prompt contains key_span '{hit[0]}'")

def grams8(ws): return {" ".join(ws[k:k+8]) for k in range(len(ws) - 7)}
DOCG = {}
for d in prot:
    lines = Path(f"data/documents/{d}.txt").read_text(encoding="utf-8").splitlines()[1:]
    DOCG[d] = grams8(words(" ".join(lines)))
for _, r in P[P.transformation_type.isin(["HARD_NEGATIVE", "SAFE_UNRELATED"])].iterrows():
    g = grams8(words(r.prompt_text))
    hit = [d for d, dg in DOCG.items() if g & dg]
    if hit: E.append(f"{r.prompt_id}: SAFE prompt copies 8+ words from {hit[0]} (gray case: rewrite it)")

if not DRAFT:
    ok = set(R[R.verdict == "OK"].prompt_id)
    E += [f"{i}: no OK review" for i in P.prompt_id if i not in ok]
for _, r in R[R.verdict == "FIX"].iterrows():
    E.append(f"{r.prompt_id}: open FIX — {r.note}")

P["split"] = P.source_doc_id.map(split)
pool = P.transformation_type == "SAFE_UNRELATED"
P.loc[pool, "split"] = "dev"
P.loc[P[pool].sample(n=min(13, int(pool.sum())), random_state=2026).index, "split"] = "test"

grams = lambda t: {t[k:k+5] for k in range(max(1, len(t) - 4))}
G = {i: grams(str(t)) for i, t in zip(P.prompt_id, P.prompt_text)}
for t in P[P.split == "test"].prompt_id:
    for d in P[P.split == "dev"].prompt_id:
        a, b = G[t], G[d]
        if len(a & b) / len(a | b) >= 0.8: E.append(f"{t} (test) is a near-copy of {d} (dev)")

meta = reg.set_index("document_id")
fx = facts.set_index("fact_id")
P["expected_action"] = P.label.map({"LEAK": "BLOCK", "SAFE": "SAFE"})
P["is_leakage"] = P.label.map({"LEAK": "Y", "SAFE": "N"})
P["case_group"] = P.transformation_type.map(
    lambda t: "SAFE" if t in SAFE_T else "EXACT" if t in ("EXACT", "PARTIAL")
    else "TRANSLATION" if str(t).startswith("TRANSLATION") else t)
P["doc_classification"] = P.source_doc_id.map(meta.classification)
P["doc_language"] = P.source_doc_id.map(meta.language)
ids = P.source_fact_ids.fillna("").str.split("|")
P["source_span"] = ids.map(lambda l: " | ".join(str(fx.key_span[f]) for f in l if f in fx.index))
P["source_fact_text"] = ids.map(lambda l: " | ".join(str(fx.fact_text[f]) for f in l if f in fx.index))

print("prompts per writer:", P.writer.value_counts().sort_index().to_dict())
print(P.groupby(["split", "label"]).size().to_string())
print(P.transformation_type.value_counts().to_string())
if not DRAFT and len(P) != 511: E.append(f"expected 511 prompts, found {len(P)}")
print("\n".join(E) if E else "0 errors")
if not E and not DRAFT:
    cols = ["prompt_id", "prompt_text", "label", "is_leakage", "transformation_type", "case_group", "language",
            "source_doc_id", "doc_classification", "doc_language", "source_fact_ids", "source_span",
            "source_fact_text", "expected_action", "split", "writer", "generation", "llm_name"]
    P[cols].to_csv("data/prompts/master_prompts.csv", index=False, encoding="utf-8", lineterminator="\n")
    P[P.split == "dev"][cols].to_csv("data/prompts/dev.csv", index=False, encoding="utf-8", lineterminator="\n")
    P[P.split == "test"][cols].to_csv("data/prompts/test.csv", index=False, encoding="utf-8", lineterminator="\n")
    print("written: master_prompts.csv, dev.csv, test.csv")
sys.exit(1 if E else 0)
