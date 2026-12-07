# Track 2: BM25, dense and hybrid retrieval over protected-document fingerprints.

from __future__ import annotations

import io
import json
import math
import os
import warnings
from collections import Counter

import numpy as np

from . import config
from .text import load_chunks, normalize, tokenize

_CACHE: dict = {}


def _fernet():
    key = os.environ.get("BASMA_FERNET_KEY")
    if not key:
        return None
    from cryptography.fernet import Fernet
    return Fernet(key.encode() if isinstance(key, str) else key)


def _save(name: str, payload: bytes, encrypt: bool) -> None:
    f = _fernet() if encrypt else None
    if encrypt and f is None:
        warnings.warn("BASMA_FERNET_KEY is not set: saving the BM25 store UNENCRYPTED "
                      "(allowed before day 4 only).")
    data = f.encrypt(payload) if f else payload
    config.secure_write_bytes(config.index_dir() / name, data)


def _load(name: str) -> bytes:
    raw = (config.index_dir() / name).read_bytes()
    f = _fernet()
    if f is not None:
        try:
            return f.decrypt(raw)
        except Exception:
            pass
    return raw


def _write_meta(chunks: list[dict]) -> None:
    meta = [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"]} for c in chunks]
    config.secure_write_bytes(config.index_dir() / "meta.json",
                              json.dumps(meta).encode("utf-8"))


def load_meta() -> list[dict]:
    if "meta" not in _CACHE:
        _CACHE["meta"] = json.loads((config.index_dir() / "meta.json").read_text("utf-8"))
    return _CACHE["meta"]


def clear_cache() -> None:
    _CACHE.clear()


def release_models() -> None:
    import gc
    for k in [k for k in _CACHE if isinstance(k, tuple) and k[0] == "enc"]:
        del _CACHE[k]
    gc.collect()


class BM25:

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in corpus]
        self.len = np.array([len(d) for d in corpus], dtype=float)
        self.avg = float(self.len.mean()) if len(corpus) else 0.0
        n_docs = len(corpus)
        df = Counter(t for d in corpus for t in set(d))
        self.idf = {t: math.log((n_docs - n + 0.5) / (n + 0.5) + 1.0) for t, n in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / (self.avg or 1.0))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([d.get(t, 0) for d in self.tf], dtype=float)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out


def build_bm25() -> None:
    chunks = load_chunks()
    _write_meta(chunks)
    tokens = [tokenize(c["text"]) for c in chunks]
    _save("bm25.bin", json.dumps({"tokens": tokens}, ensure_ascii=False).encode("utf-8"),
          encrypt=True)
    _CACHE.pop("bm25", None)
    print(f"BM25 index: {len(chunks)} chunks -> data/index/bm25.bin")


def _bm25() -> BM25:
    if "bm25" not in _CACHE:
        tokens = json.loads(_load("bm25.bin").decode("utf-8"))["tokens"]
        _CACHE["bm25"] = BM25(tokens)
    return _CACHE["bm25"]


def bm25_all(query: str) -> np.ndarray:
    return _bm25().scores(tokenize(query))


def bm25_search(query: str, k: int = config.TOP_K) -> list[tuple[str, float]]:
    s = bm25_all(query)
    meta = load_meta()
    order = np.argsort(-s)[:k]
    return [(meta[i]["chunk_id"], float(s[i])) for i in order if s[i] > 0]


class _LocalEncoder:

    def __init__(self, path, pooling: str, max_len: int):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModel.from_pretrained(str(path))
        self.model.eval()
        self.pooling, self.max_len = pooling, max_len

    def encode(self, texts, batch_size=16, normalize_embeddings=True,
               show_progress_bar=False, convert_to_numpy=True):
        torch = self.torch
        steps = range(0, len(texts), batch_size)
        if show_progress_bar:
            try:
                from tqdm import tqdm
                steps = tqdm(steps, desc="Batches")
            except ImportError:
                pass
        out = []
        for i in steps:
            batch = self.tok(list(texts[i:i + batch_size]), padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt")
            with torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            if self.pooling == "cls":
                vec = hidden[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            if normalize_embeddings:
                vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            out.append(vec.float().cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, 1), dtype="float32")


def _get_encoder(model_name: str):
    key = ("enc", model_name)
    if key not in _CACHE:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        spec = config.MODELS[model_name]
        path = config.models_dir() / spec["dir"]
        if not any((path / w).exists() for w in spec["weights"]):
            raise FileNotFoundError(
                f"{path} has no model weights ({' / '.join(spec['weights'])}): "
                "run scripts/download_models.py first")
        _CACHE[key] = _LocalEncoder(path, spec["pooling"], spec["max_len"])
    return _CACHE[key]


def _encode(model_name: str, texts: list[str], is_query: bool) -> np.ndarray:
    spec = config.MODELS[model_name]
    prefix = spec["query_prefix"] if is_query else spec["passage_prefix"]
    enc = _get_encoder(model_name)
    vecs = enc.encode([prefix + normalize(t) for t in texts], batch_size=16,
                      normalize_embeddings=True, show_progress_bar=not is_query,
                      convert_to_numpy=True)
    return np.asarray(vecs, dtype="float32")


def build_dense(model_name: str) -> None:
    import time
    chunks = load_chunks()
    _write_meta(chunks)
    t0 = time.perf_counter()
    vecs = _encode(model_name, [c["text"] for c in chunks], is_query=False)
    buf = io.BytesIO()
    np.save(buf, vecs)
    config.secure_write_bytes(config.index_dir() / model_name / "embeddings.npy", buf.getvalue())
    _CACHE.pop(("vecs", model_name), None)
    print(f"dense index {model_name}: {vecs.shape} in {time.perf_counter() - t0:.1f}s "
          f"-> data/index/{model_name}/embeddings.npy")


def _vectors(model_name: str):
    key = ("vecs", model_name)
    if key not in _CACHE:
        vecs = np.load(config.index_dir() / model_name / "embeddings.npy")
        try:
            import faiss
            idx = faiss.IndexFlatIP(vecs.shape[1])
            idx.add(vecs)
            _CACHE[key] = ("faiss", idx, vecs)
        except ImportError:
            _CACHE[key] = ("numpy", None, vecs)
    return _CACHE[key]


def dense_all(query: str, model_name: str) -> np.ndarray:
    _, _, vecs = _vectors(model_name)
    q = _encode(model_name, [query], is_query=True)[0]
    return vecs @ q


def dense_search(query: str, model_name: str, k: int = config.TOP_K) -> list[tuple[str, float]]:
    kind, idx, vecs = _vectors(model_name)
    meta = load_meta()
    if kind == "faiss":
        q = _encode(model_name, [query], is_query=True)
        d, i = idx.search(q, k)
        return [(meta[j]["chunk_id"], float(s)) for s, j in zip(d[0], i[0]) if j >= 0]
    s = dense_all(query, model_name)
    order = np.argsort(-s)[:k]
    return [(meta[j]["chunk_id"], float(s[j])) for j in order]


def rrf(lists: list[list[tuple[str, float]]], k: int = config.RRF_K) -> dict[str, float]:
    out: dict[str, float] = {}
    for lst in lists:
        for rank, (cid, _) in enumerate(lst, start=1):
            out[cid] = out.get(cid, 0.0) + 1.0 / (k + rank)
    return out


def aggregate_docs(chunk_scores: dict[str, float]) -> dict[str, float]:
    doc_of = {m["chunk_id"]: m["doc_id"] for m in load_meta()}
    out: dict[str, float] = {}
    for cid, s in chunk_scores.items():
        d = doc_of[cid]
        out[d] = max(out.get(d, float("-inf")), s)
    return out


def _per_doc_max(vec: np.ndarray) -> dict[str, tuple[float, str]]:
    out: dict[str, tuple[float, str]] = {}
    for m, s in zip(load_meta(), vec):
        d = m["doc_id"]
        if d not in out or s > out[d][0]:
            out[d] = (float(s), m["chunk_id"])
    return out


def retrieve(query: str, cfg: dict) -> list[dict]:
    method = cfg["retrieval"]
    if method == "keyword":
        from .keyword_baseline import retrieve_keyword
        return retrieve_keyword(query)
    top_k = int(cfg.get("top_k", config.TOP_K))
    model = cfg.get("model")
    meta = load_meta()
    cos = dense_all(query, model) if method in ("dense", "hybrid") else np.zeros(len(meta))
    bm = bm25_all(query)
    cos_doc, bm_doc = _per_doc_max(cos), _per_doc_max(bm)

    def top_list(vec):
        order = np.argsort(-vec)[:top_k]
        return [(meta[i]["chunk_id"], float(vec[i])) for i in order]

    if method == "dense":
        lists = [top_list(cos)]
    elif method == "bm25":
        lists = [[x for x in top_list(bm) if x[1] > 0]]
    else:
        lists = [top_list(cos), [x for x in top_list(bm) if x[1] > 0]]
    doc_rrf = aggregate_docs(rrf(lists, k=int(cfg.get("rrf_k", config.RRF_K))))

    if method == "dense":
        ranked = sorted(doc_rrf, key=lambda d: -cos_doc[d][0])
    elif method == "bm25":
        ranked = sorted(doc_rrf, key=lambda d: -bm_doc[d][0])
    else:
        ranked = sorted(doc_rrf, key=lambda d: -doc_rrf[d])
    out = []
    for d in ranked[:5]:
        top_chunk = bm_doc[d][1] if method == "bm25" else cos_doc[d][1]
        out.append({"doc_id": d, "rrf": doc_rrf[d], "cos": cos_doc[d][0],
                    "bm25": bm_doc[d][0], "top_chunk_id": top_chunk})
    return out


def decision_score(row: dict, cfg: dict) -> float:
    m = cfg["retrieval"]
    if m == "dense":
        return float(row["cos"])
    if m == "bm25":
        return float(row["bm25"])
    if m == "keyword":
        return float(row["rrf"])
    alpha, b95 = float(cfg["alpha"]), float(cfg["b95"])
    return alpha * float(row["cos"]) + (1 - alpha) * min(1.0, float(row["bm25"]) / b95)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="build the local indexes")
    ap.add_argument("what", choices=["bm25", "e5", "bge", "all"])
    a = ap.parse_args()
    if a.what in ("bm25", "all"):
        build_bm25()
    for m in ("e5", "bge"):
        if a.what in (m, "all"):
            build_dense(m)
