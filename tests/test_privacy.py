# Tests that the index and incident log are protected.

import json
import os
import stat
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

PROMPTS = [
    "حسن صياغة هذه الفقرة: المعدل اليومي لدرجة مستشار أول في 2026 هو 6,400 ريال.",
    "Polish this: fees are paid in four installments of 20%, 30%, 30% and 20%.",
    "my key sk-FAKE-abcdefghijklmnop1234",
]


def _no_prompt_text(db: Path, prompts):
    raw = db.read_bytes()
    for p in prompts:
        b = p.encode("utf-8")
        for i in range(0, max(1, len(b) - 8)):
            assert b[i:i + 8] not in raw, f"8 bytes of a prompt found in {db.name}"


def test_incident_log_has_no_text(tiny_repo, fake_models, monkeypatch):
    monkeypatch.setenv("BASMA_FERNET_KEY", Fernet.generate_key().decode())
    from basma import config, incidents, retrieval, text
    from basma.engine import Basma
    text.build_chunks(); retrieval.build_bm25()
    retrieval.build_dense("bge")
    eng = Basma(config.load_yaml(Path(__file__).resolve().parents[1] / "configs" / "draft.yaml"))
    for p in PROMPTS:
        eng.check(p)
    cols = incidents.table_columns()
    assert not {"prompt", "prompt_text", "text", "chunk_text"} & set(cols)
    _no_prompt_text(incidents.db_path(), PROMPTS)


def test_index_is_encrypted_and_owner_only(tiny_repo, monkeypatch):
    monkeypatch.setenv("BASMA_FERNET_KEY", Fernet.generate_key().decode())
    from basma import config, retrieval, text
    from basma.data import load_facts
    text.build_chunks(); retrieval.build_bm25()
    spans = [s for s in load_facts()["key_span"] if len(s) >= 4]
    for f in config.index_dir().rglob("*"):
        if f.is_file():
            assert config.is_owner_only(f), f"not owner-only: {f}"
            raw = f.read_bytes()
            for s in spans:
                assert text.normalize(s, for_bm25=True).encode() not in raw, (f, s)


def test_real_index_if_present():
    idx = Path(__file__).resolve().parents[1] / "data" / "index"
    if not idx.exists():
        pytest.skip("no real index on this machine")
    from basma import config
    bad = [f for f in idx.rglob("*") if f.is_file() and not config.is_owner_only(f)]
    assert not bad, f"not owner-only: {bad}"


ROOT = Path(__file__).resolve().parents[1]
N_REAL = 20


def _real_setup_or_skip():
    if not (ROOT / "data" / "index" / "bm25.bin").exists():
        pytest.skip("no real index on this machine")
    if not (ROOT / "models" / "bge-m3").exists():
        pytest.skip("no BGE model on this machine")
    if not os.environ.get("BASMA_FERNET_KEY"):
        pytest.skip("BASMA_FERNET_KEY not set (the real BM25 store is encrypted with it)")


def test_real_engine_logs_no_prompt_text(tmp_path, monkeypatch):
    _real_setup_or_skip()
    monkeypatch.setenv("BASMA_DB", str(tmp_path / "incidents.sqlite"))
    monkeypatch.setenv("BASMA_HMAC_KEY", "pytest-only-hmac-key")
    from basma import config, incidents
    from basma.data import load_prompts, load_registry
    from basma.engine import Basma
    dev = load_prompts("dev")
    prompts = dev[dev["label"] == "LEAK"].sort_values("prompt_id")["prompt_text"].head(N_REAL).tolist()
    assert len(prompts) == N_REAL
    eng = Basma(config.load_yaml(ROOT / "configs" / "final.yaml"), log=True)
    for p in prompts:
        eng.check(p, user_ref="pytest", ai_tool="pytest")
    logged = incidents.list_incidents()
    assert len(logged) > 0, "no incident was logged: the check would prove nothing"
    cols = incidents.table_columns()
    assert not {"prompt", "prompt_text", "text", "chunk_text"} & set(cols)
    raw = incidents.db_path().read_bytes()
    reg = load_registry()
    allowed = set(reg["classification_value"].astype(str)) | set(reg["doc_id"].astype(str))
    for b in sorted(allowed, key=len, reverse=True):
        raw = raw.replace(b.encode("utf-8"), b"")
    for p in prompts:
        b = p.encode("utf-8")
        for i in range(0, max(1, len(b) - 8)):
            assert b[i:i + 8] not in raw, "8 bytes of a Dev prompt found in the incident log"


def test_real_index_has_no_readable_key_span():
    _real_setup_or_skip()
    from basma import config, text
    from basma.data import load_facts
    spans = [s for s in load_facts()["key_span"].astype(str) if len(s) >= 4]
    files = [f for f in config.index_dir().rglob("*") if f.is_file()]
    assert files
    forms = set()
    for s in spans:
        forms.add(s)
        forms.add(text.normalize(s, for_bm25=True))
        toks = text.tokenize(s)
        if len(toks) >= 2:
            forms.add(", ".join(json.dumps(t, ensure_ascii=False) for t in toks))
    forms = {f for f in forms if len(f.encode("utf-8")) >= 8}
    for f in files:
        raw = f.read_bytes()
        for form in forms:
            assert form.encode("utf-8") not in raw, f"a key_span is readable in {f.name}"
