# Checks one prompt from the command line.

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basma import config  # noqa: E402
from basma.engine import Basma  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tool", default="ChatGPT")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    cfg_path = a.config or ("configs/final.yaml" if (config.root() / "configs/final.yaml").exists()
                            else "configs/draft.yaml")
    eng = Basma(config.load_yaml(cfg_path), log=not a.no_log)
    r = eng.check(a.prompt, user_ref="cli", ai_tool=a.tool)
    print(f"[{r['action']}]  score={r['score']}  track={r['track']}  {r['latency_ms']} ms  ({cfg_path})")
    for line in r["reasons"]:
        print("  -", line)
    if r["source_doc_id"]:
        print(f"  likely source: {r['source_doc_id']}   top-3: {', '.join(r['top3'])}")


if __name__ == "__main__":
    main()
