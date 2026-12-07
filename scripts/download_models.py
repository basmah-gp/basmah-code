# Downloads the two local embedding models (multilingual-e5-large and bge-m3).

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basma import config  # noqa: E402


def main(which: list[str]) -> None:
    from huggingface_hub import snapshot_download
    for key in which:
        spec = config.MODELS[key]
        dest = config.models_dir() / spec["dir"]
        print(f"downloading {spec['hf_id']} -> {dest}")
        snapshot_download(repo_id=spec["hf_id"], local_dir=str(dest),
                          allow_patterns=["config.json", "tokenizer*", "sentencepiece*",
                                          "special_tokens_map.json", *spec["weights"]])
    print("done. Models are in models/ (excluded from Git).")


if __name__ == "__main__":
    main(sys.argv[1:] or ["e5", "bge"])
