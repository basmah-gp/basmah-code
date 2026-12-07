# End-to-end test of the full pipeline on the tiny dataset.

import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline(tiny_repo, fake_models):
    from basma import config, retrieval, text
    text.build_chunks()
    retrieval.build_bm25()
    retrieval.build_dense("e5"); retrieval.build_dense("bge")

    q = "Polish this: fees are paid in four installments of 20%, 30%, 30% and 20%."
    for name, spec in config.CONFIG_SPECS.items():
        rows = retrieval.retrieve(q, dict(spec))
        assert rows and rows[0]["doc_id"] == "DOC-002", name

    import score, tune, report
    score.run("dev", False, list(config.CONFIG_SPECS))
    tune.main()
    prop = yaml.safe_load((tiny_repo / "configs" / "final_proposed.yaml").read_text("utf-8"))
    assert prop["selected"] in config.CONFIG_SPECS
    assert set(prop["configs"]) == set(config.CONFIG_SPECS)
    shutil.copy(tiny_repo / "configs" / "final_proposed.yaml", tiny_repo / "configs" / "final.yaml")
    report.main("dev", False)
    out = tiny_repo / "docs" / "results"
    for f in ["dev_main.md", "dev_by_type.md", "dev_by_language.md", "dev_attribution.md",
              "dev_latency_explicit.md", "dev_model_selection.md"]:
        assert (out / f).exists(), f
    assert "hybrid-bge" in (out / "dev_main.md").read_text("utf-8")

    from basma.engine import Basma
    eng = Basma(prop, log=False)
    r = eng.check("my key sk-FAKE-abcdefghijklmnop1234")
    assert r["action"] == "BLOCK" and r["explicit_action"] == "BLOCK"
