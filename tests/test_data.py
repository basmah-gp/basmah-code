# Tests for the data loading layer.

import pytest


def test_protected_docs_only(tiny_repo):
    from basma.data import load_docs
    docs = load_docs(protected_only=True)
    assert set(docs) == {"DOC-001", "DOC-002", "DOC-003"}


def test_test_split_is_locked(tiny_repo):
    from basma.data import load_prompts
    with pytest.raises(PermissionError):
        load_prompts("test")
    assert len(load_prompts("test", final=True)) == 6


def test_test_hash_checked(tiny_repo):
    from basma.data import load_prompts
    p = tiny_repo / "data" / "prompts" / "test.csv"
    p.write_text(p.read_text(encoding="utf-8") + "x\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after the freeze"):
        load_prompts("test", final=True)
