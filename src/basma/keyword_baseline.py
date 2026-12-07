# Keyword / exact-data-match baseline (classic DLP) for comparison.

from __future__ import annotations

import re

from . import config
from .text import load_chunks, normalize

_CACHE: dict = {}


def _norm(s: str) -> str:
    return normalize(s).casefold()


def _span_regex(span: str) -> re.Pattern:
    s = re.escape(_norm(span))
    left = r"(?<!\d)" if span[:1].isdigit() else ""
    right = r"(?!\d)" if span[-1:].isdigit() or span.endswith("%") else ""
    return re.compile(left + s + right)


def _split(v: str) -> list[str]:
    return [x.strip().strip('"«»') for x in re.split(r"\s*[|;]\s*", v or "") if x.strip()]


def _dictionary():
    if "dict" in _CACHE:
        return _CACHE["dict"]
    from .data import load_facts, load_registry
    reg = load_registry()
    prot = set(reg.loc[reg["class_group"] == "protected", "doc_id"])
    facts = load_facts()
    facts = facts[facts["document_id"].isin(prot)]
    spans = []
    for r in facts.itertuples():
        for s in [r.key_span] + _split(getattr(r, "key_variants", "")):
            if len(_norm(s)) >= 3:
                spans.append((_span_regex(s), r.document_id, s))

    aliases: dict[str, list[str]] = {}
    kw_file = config.root() / "configs" / "keywords.yaml"
    if kw_file.exists():
        aliases = {str(k).upper(): v or [] for k, v in
                   (config.load_yaml(kw_file).get("aliases") or {}).items()}
    groups = []
    if "project" in reg.columns:
        for proj, g in reg[reg["class_group"] == "protected"].groupby("project"):
            if not proj or proj.upper() == "CORP":
                continue
            names = [_norm(n) for n in [proj] + list(aliases.get(proj.upper(), [])) if n]
            groups.append((names, sorted(g["doc_id"])))
    chunks = load_chunks()
    _CACHE["dict"] = (spans, groups, chunks)
    return _CACHE["dict"]


def codename_hit(text: str) -> bool:
    _, groups, _ = _dictionary()
    t = _norm(text)
    return any(n in t for names, _ in groups for n in names)


def retrieve_keyword(query: str) -> list[dict]:
    spans, groups, chunks = _dictionary()
    q = _norm(query)
    hits: dict[str, dict] = {}
    for rx, doc, span in spans:
        if rx.search(q):
            h = hits.setdefault(doc, {"doc_id": doc, "rrf": 1.0, "n": 0, "span": span})
            h["n"] += 1
    for names, docs in groups:
        if any(n in q for n in names):
            for d in docs:
                hits.setdefault(d, {"doc_id": d, "rrf": 0.5, "n": 0, "span": None})
    ranked = sorted(hits.values(), key=lambda h: (-h["rrf"], -h["n"], h["doc_id"]))[:5]
    out = []
    for h in ranked:
        top_chunk = ""
        if h["span"]:
            for c in chunks:
                if c["doc_id"] == h["doc_id"] and _norm(h["span"]) in _norm(c["text"]):
                    top_chunk = c["chunk_id"]
                    break
        out.append({"doc_id": h["doc_id"], "rrf": h["rrf"], "cos": 0.0, "bm25": 0.0,
                    "top_chunk_id": top_chunk})
    return out


def clear_cache() -> None:
    _CACHE.clear()
