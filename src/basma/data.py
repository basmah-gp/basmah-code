# Loads the document registry, facts, documents and prompts.

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from . import config


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing file: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _col(df: pd.DataFrame, *names: str) -> str:
    lower = {c.strip().lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    raise KeyError(f"none of {names} found; columns are {list(df.columns)}")


def _class_group(value: str) -> str:
    v = value.strip().lower()
    if v in config.PROTECTED_LABELS:
        return "protected"
    if v in config.INTERNAL_LABELS:
        return "internal"
    return "other"


def load_registry() -> pd.DataFrame:
    df = _read_csv(config.data_dir() / "registry" / "document_registry.csv")
    id_col = _col(df, "document_id", "doc_id", "id")
    cls_col = _col(df, "classification", "doc_classification", "التصنيف")
    df["doc_id"] = df[id_col].str.strip()
    df["class_group"] = df[cls_col].map(_class_group)
    if "is_protected" in df.columns:
        prot = df["is_protected"].str.strip().str.upper().isin({"Y", "YES", "TRUE", "1"})
        df.loc[prot, "class_group"] = "protected"
        df.loc[~prot & (df["class_group"] == "protected"), "class_group"] = "other"
    df["classification_value"] = df[cls_col].str.strip()
    try:
        df["title_value"] = df[_col(df, "title", "document_title", "العنوان")]
    except KeyError:
        df["title_value"] = df["doc_id"]
    try:
        df["language_value"] = df[_col(df, "language", "lang", "اللغة")].str.upper()
    except KeyError:
        df["language_value"] = ""
    return df


def protected_ids() -> list[str]:
    reg = load_registry()
    return sorted(reg.loc[reg["class_group"] == "protected", "doc_id"].tolist())


def load_facts() -> pd.DataFrame:
    df = _read_csv(config.data_dir() / "facts" / "confidential_facts.csv")
    needed = {"fact_id", "document_id", "fact_text", "key_span"}
    missing = needed - set(df.columns)
    if missing:
        raise KeyError(f"confidential_facts.csv is missing columns {missing}")
    return df


def load_docs(protected_only: bool = True) -> dict[str, str]:
    reg = load_registry()
    ids = reg.loc[reg["class_group"] == "protected", "doc_id"] if protected_only else reg["doc_id"]
    docs: dict[str, str] = {}
    for doc_id in sorted(ids):
        p = config.data_dir() / "documents" / f"{doc_id}.md"
        if not p.exists():
            p = p.with_suffix(".txt")
        docs[doc_id] = p.read_text(encoding="utf-8")
    if protected_only:
        assert len(docs) == config.expected_protected(), (
            f"expected {config.expected_protected()} protected documents, got {len(docs)}")
    return docs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def frozen_hash(file_name: str) -> str | None:
    log = config.root() / "docs" / "freeze_log.md"
    if not log.exists():
        return None
    for line in log.read_text(encoding="utf-8").splitlines():
        if file_name in line:
            m = re.search(r"\b[0-9a-f]{64}\b", line)
            if m:
                return m.group(0)
    return None


def load_prompts(split: str, final: bool = False) -> pd.DataFrame:
    if split not in {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'")
    path = config.data_dir() / "prompts" / f"{split}.csv"
    if split == "test":
        if not final:
            raise PermissionError(
                "test.csv is frozen. It is opened ONCE, on day 5, with --final.")
        expected = frozen_hash("test.csv")
        actual = sha256_file(path)
        if expected is None:
            raise RuntimeError("no SHA-256 for test.csv found in docs/freeze_log.md")
        if expected != actual:
            raise RuntimeError(f"test.csv changed after the freeze: {actual} != {expected}")
    df = _read_csv(path)
    for c in ("prompt_id", "prompt_text", "label"):
        if c not in df.columns:
            raise KeyError(f"{split}.csv is missing column {c}")
    df["label"] = df["label"].str.strip().str.upper()
    return df


def load_explicit() -> pd.DataFrame:
    return _read_csv(config.data_dir() / "explicit" / "explicit_cases.csv")


def doc_titles() -> dict[str, str]:
    reg = load_registry()
    return dict(zip(reg["doc_id"], reg["title_value"]))
