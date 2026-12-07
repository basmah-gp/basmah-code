# Sanity check that sample prompts find their source document in the top 3.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from basma.config import CONFIG_SPECS  # noqa: E402
from basma.data import load_prompts  # noqa: E402
from basma.retrieval import release_models, retrieve  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="*",
                default=["bm25", "dense-e5", "hybrid-e5", "dense-bge", "hybrid-bge"])
a = ap.parse_args()
dev = load_prompts("dev")
ex = dev[dev["transformation_type"].str.upper() == "EXACT"].head(5)
prev_model = None
for name in a.methods:
    model = CONFIG_SPECS[name].get("model")
    if prev_model and model != prev_model:
        release_models()
    prev_model = model or prev_model
    ok = 0
    for r in ex.itertuples():
        top3 = [x["doc_id"] for x in retrieve(r.prompt_text, dict(CONFIG_SPECS[name]))[:3]]
        ok += r.source_doc_id in top3
        print(f"{name:11s} {r.prompt_id}: expected {r.source_doc_id}  got {top3}")
    print(f"==> {name}: {ok}/5\n")
