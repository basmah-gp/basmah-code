# Text normalization and sentence-window chunking.

from __future__ import annotations

import json
import re
import sys

from . import config

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_DIACRITICS = re.compile(r"[ً-ْٰـ]")
_ALEF = re.compile(r"[أإآ]")
_THOUSANDS = re.compile(r"(?<=\d)[,٬](?=\d{3}(?!\d))")
_PUNCT = re.compile(r"[^\w%\s]", re.UNICODE)
_HEADER = re.compile(r"^\s*DOC-\d{3}\s*\|")

SENTENCES_PER_CHUNK = 3
OVERLAP = 1
MAX_WORDS = 120


def normalize(text: str, for_bm25: bool = False) -> str:
    t = text.translate(_DIGITS)
    t = t.replace("٫", ".")
    for _ in range(3):
        t = _THOUSANDS.sub("", t)
    t = _DIACRITICS.sub("", t)
    t = _ALEF.sub("ا", t)
    t = t.replace("ى", "ي")
    if for_bm25:
        t = t.replace("ة", "ه").lower()
        t = _PUNCT.sub(" ", t)
        t = " ".join(_strip_prefix(w) for w in t.split())
    return re.sub(r"\s+", " ", t).strip()


def _strip_prefix(w: str) -> str:
    if w.startswith("وال") and len(w) > 4:
        return w[3:]
    if w.startswith("ال") and len(w) > 3:
        return w[2:]
    if w.startswith("و") and len(w) > 3:
        return w[1:]
    return w


def tokenize(text: str) -> list[str]:
    return normalize(text, for_bm25=True).split()


def split_sentences(text: str) -> list[str]:
    out, buf = [], []
    n = len(text)
    for i, ch in enumerate(text):
        if ch == "\n":
            out.append("".join(buf)); buf = []
            continue
        buf.append(ch)
        if ch in "?!؟؛;":
            out.append("".join(buf)); buf = []
        elif ch == ".":
            prev_d = i > 0 and text[i - 1].isdigit()
            next_d = i + 1 < n and text[i + 1].isdigit()
            if not (prev_d and next_d):
                out.append("".join(buf)); buf = []
    out.append("".join(buf))
    cleaned = []
    for s in out:
        s = s.strip().lstrip("#*->|").strip()
        if s and re.search(r"\w", s):
            cleaned.append(s)
    return cleaned


def chunk_doc(doc_id: str, text: str) -> list[dict]:
    lines = text.splitlines()
    if lines and _HEADER.match(lines[0]):
        text = "\n".join(lines[1:])
    sents = split_sentences(text)
    chunks, i, k = [], 0, 0
    while i < len(sents):
        end, words = i, 0
        while end < len(sents) and end - i < SENTENCES_PER_CHUNK:
            w = len(sents[end].split())
            if end > i and words + w > MAX_WORDS:
                break
            words += w
            end += 1
        k += 1
        chunks.append({
            "chunk_id": f"{doc_id}-C{k:02d}",
            "doc_id": doc_id,
            "start_sentence": i,
            "text": " ".join(sents[i:end]),
        })
        if end >= len(sents):
            break
        i = end - OVERLAP if end - i > OVERLAP else end
    return chunks


def chunks_path():
    return config.data_dir() / "processed" / "chunks.jsonl"


def load_chunks() -> list[dict]:
    with open(chunks_path(), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def span_in(span: str, text: str) -> bool:
    return normalize(span).casefold() in normalize(text).casefold()


def build_chunks() -> list[dict]:
    from .data import load_docs, load_facts

    docs = load_docs(protected_only=True)
    chunks = [c for d, t in docs.items() for c in chunk_doc(d, t)]
    p = chunks_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    facts = load_facts()
    facts = facts[facts["document_id"].isin(docs)]
    by_doc: dict[str, list[str]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c["text"])
    missing = [r.fact_id for r in facts.itertuples()
               if not any(span_in(r.key_span, t) for t in by_doc.get(r.document_id, []))]
    avg = sum(len(c["text"].split()) for c in chunks) / max(1, len(chunks))
    print(f"documents {len(docs)} | chunks {len(chunks)} | avg words/chunk {avg:.1f}")
    if missing:
        print(f"WARNING {len(missing)} key_span(s) not inside a single chunk: {missing}")
    else:
        print("every key_span sits inside at least one chunk")
    return chunks


if __name__ == "__main__":
    build_chunks()
    sys.exit(0)
