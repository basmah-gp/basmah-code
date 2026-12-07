# Paths, constants and shared helpers.

from __future__ import annotations

import os
import stat
from pathlib import Path

import yaml

_DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def root() -> Path:
    return Path(os.environ.get("BASMA_ROOT", _DEFAULT_ROOT))


def data_dir() -> Path:
    return root() / "data"


def index_dir() -> Path:
    return data_dir() / "index"


def results_dir() -> Path:
    return data_dir() / "results"


def docs_results_dir() -> Path:
    return root() / "docs" / "results"


def models_dir() -> Path:
    return root() / "models"


def expected_protected() -> int:
    return int(os.environ.get("BASMA_EXPECT_PROTECTED", "57"))


PROTECTED_LABELS = {"confidential", "restricted", "سري", "مقيد"}
INTERNAL_LABELS = {"internal", "داخلي"}

CONFIG_SPECS: dict[str, dict] = {
    "keyword":    {"retrieval": "keyword"},
    "bm25":       {"retrieval": "bm25"},
    "dense-e5":   {"retrieval": "dense", "model": "e5"},
    "dense-bge":  {"retrieval": "dense", "model": "bge"},
    "hybrid-e5":  {"retrieval": "hybrid", "model": "e5"},
    "hybrid-bge": {"retrieval": "hybrid", "model": "bge"},
}
SIMPLICITY_ORDER = ["keyword", "bm25", "dense-e5", "dense-bge", "hybrid-e5", "hybrid-bge"]

MODELS: dict[str, dict] = {
    "e5": {
        "hf_id": "intfloat/multilingual-e5-large",
        "dir": "multilingual-e5-large",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "max_len": 512,
        "pooling": "mean",
        "weights": ["model.safetensors"],
    },
    "bge": {
        "hf_id": "BAAI/bge-m3",
        "dir": "bge-m3",
        "query_prefix": "",
        "passage_prefix": "",
        "max_len": 512,
        "pooling": "cls",
        "weights": ["pytorch_model.bin"],
    },
}

TOP_K = 20
RRF_K = 60
SEVERITY = {"SAFE": 0, "WARN": 1, "BLOCK": 2}


def load_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = root() / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _windows_owner_only(path: Path, is_dir: bool) -> None:
    import getpass
    import subprocess
    grant = f"{getpass.getuser()}:(OI)(CI)F" if is_dir else f"{getpass.getuser()}:F"
    subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", grant],
                   capture_output=True, check=False)


def restrict(path: Path) -> None:
    if os.name == "nt":
        _windows_owner_only(path, path.is_dir())
    else:
        os.chmod(path, stat.S_IRWXU if path.is_dir() else 0o600)


def is_owner_only(path: Path) -> bool:
    if os.name != "nt":
        return stat.S_IMODE(os.stat(path).st_mode) == 0o600
    import getpass
    import subprocess
    out = subprocess.run(["icacls", str(path)], capture_output=True, text=True).stdout
    user = getpass.getuser().lower()
    entries = []
    for i, line in enumerate(out.splitlines()):
        line = line.replace(str(path), "", 1).strip() if i == 0 else line.strip()
        if ":(" in line:
            entries.append(line.split(":(")[0].strip().lower())
    return bool(entries) and all(e == user or e.endswith("\\" + user) for e in entries)


def secure_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        restrict(path.parent)
    except OSError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    restrict(path)
