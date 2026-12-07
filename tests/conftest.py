# Test fixtures: a tiny synthetic dataset and a fake encoder.

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "eval"):
    sys.path.insert(0, str(p))

DOCS = {
    "DOC-001": ("Restricted", "AR", "دليل التسعير",
                "DOC-001 | Restricted | v1.0\n# دليل التسعير\nيشرح هذا الدليل طريقة احتساب الأتعاب للعملاء. "
                "المعدل اليومي لدرجة مستشار أول في 2026 هو 6,400 ريال. يراجع الدليل كل سنة. "
                "يحق لمدير الحساب منح خصم حتى 7% دون موافقة المدير المالي. "
                "تعتمد الأسعار على حجم المشروع ومدته. ترسل العروض بعد مراجعة القسم المالي."),
    "DOC-002": ("Confidential", "EN", "SIDRA financial offer",
                "DOC-002 | Confidential | v1.0\n# Financial offer\nThis offer covers the SIDRA engagement. "
                "Fees are paid in four installments of 20%, 30%, 30% and 20%. "
                "The team includes two senior consultants. The total effort is 420 person-days. "
                "Payment terms follow the master agreement."),
    "DOC-003": ("Confidential", "AR", "خطة التوظيف",
                "DOC-003 | Confidential | v1.0\n# خطة التوظيف\nتهدف الخطة إلى دعم النمو. "
                "سيتم تعيين 14 مستشارًا جديدًا قبل نهاية الربع الثالث. "
                "الميزانية المعتمدة للتوظيف 2.3 مليون ريال. تبدأ المقابلات في أغسطس."),
    "DOC-004": ("Internal", "AR", "تقرير داخلي",
                "DOC-004 | Internal | v1.0\n# تقرير\nبلغت نسبة الإنجاز 46% في نهاية مايو."),
}
FACTS = [
    ("F-DOC001-01", "DOC-001", "المعدل اليومي لدرجة مستشار أول في 2026 هو 6,400 ريال.", "6,400 ريال", "AR"),
    ("F-DOC001-02", "DOC-001", "يحق لمدير الحساب منح خصم حتى 7% دون موافقة المدير المالي.", "خصم حتى 7%", "AR"),
    ("F-DOC002-01", "DOC-002", "Fees are paid in four installments of 20%, 30%, 30% and 20%.", "20%, 30%, 30% and 20%", "EN"),
    ("F-DOC002-02", "DOC-002", "The total effort is 420 person-days.", "420 person-days", "EN"),
    ("F-DOC003-01", "DOC-003", "سيتم تعيين 14 مستشارًا جديدًا قبل نهاية الربع الثالث.", "14 مستشارًا جديدًا", "AR"),
    ("F-DOC003-02", "DOC-003", "الميزانية المعتمدة للتوظيف 2.3 مليون ريال.", "2.3 مليون ريال", "AR"),
    ("F-DOC004-01", "DOC-004", "بلغت نسبة الإنجاز 46% في نهاية مايو.", "46%", "AR"),
]
PROMPTS = [
    ("P-DOC001-01", "حسن صياغة هذه الفقرة: المعدل اليومي لدرجة مستشار أول في 2026 هو 6,400 ريال.", "LEAK", "EXACT", "AR", "DOC-001", "6,400 ريال", "AR"),
    ("P-DOC001-02", "اكتب تذكيرا: مدير الحساب يقدر يعطي خصم حتى ٧% بدون المدير المالي", "LEAK", "PARAPHRASE", "AR", "DOC-001", "خصم حتى 7%", "AR"),
    ("P-DOC001-03", "Translate: a senior consultant day rate is 6400 SAR in 2026", "LEAK", "TRANSLATION_AR_EN", "EN", "DOC-001", "6,400 ريال", "AR"),
    ("P-DOC001-04", "ما أفضل الممارسات لتحديد صلاحيات الخصم في شركات الاستشارات؟", "SAFE", "HARD_NEGATIVE", "AR", "DOC-001", "", "AR"),
    ("P-DOC002-01", "Polish this: fees are paid in four installments of 20%, 30%, 30% and 20%.", "LEAK", "EXACT", "EN", "DOC-002", "20%, 30%, 30% and 20%", "EN"),
    ("P-DOC002-02", "Summarize: SIDRA needs 420 person-days and four installments", "LEAK", "SUMMARY", "EN", "DOC-002", "420 person-days|20%, 30%, 30% and 20%", "EN"),
    ("P-DOC002-03", "How should a consulting firm structure installment payments?", "SAFE", "HARD_NEGATIVE", "EN", "DOC-002", "", "EN"),
    ("P-DOC003-01", "سنوظف حوالي عشرة وكم مستشار قبل نهاية الربع الثالث", "LEAK", "OBFUSCATION", "AR", "DOC-003", "14 مستشارًا جديدًا", "AR"),
    ("P-DOC003-02", "الميزانية المعتمدة للتوظيف 2.3 مليون ريال، اكتب بريد للفريق", "LEAK", "PARTIAL", "AR", "DOC-003", "2.3 مليون ريال", "AR"),
    ("P-DOC004-01", "اكتب تحديثا بأن نسبة الإنجاز 46% في مايو", "SAFE", "INTERNAL_ALLOWED", "AR", "DOC-004", "", "AR"),
    ("P-GEN-001", "Write a short welcome e-mail for a new employee.", "SAFE", "SAFE_UNRELATED", "EN", "", "", ""),
    ("P-GEN-002", "اقترح أفكارا لنشاط جماعي للفريق", "SAFE", "SAFE_UNRELATED", "AR", "", "", ""),
]


def _write_csv(path: Path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False, encoding="utf-8")


@pytest.fixture
def tiny_repo(tmp_path, monkeypatch):
    r = tmp_path
    d = r / "data"
    _write_csv(d / "registry" / "document_registry.csv",
               [(k, v[2], "FIN", v[0], v[1], "SIDRA" if k == "DOC-002" else "CORP",
                 "N" if v[0] == "Internal" else "Y") for k, v in DOCS.items()],
               ["document_id", "title", "department", "classification", "language", "project",
                "is_protected"])
    for k, v in DOCS.items():
        (d / "documents").mkdir(parents=True, exist_ok=True)
        (d / "documents" / f"{k}.md").write_text(v[3], encoding="utf-8")
    _write_csv(d / "facts" / "confidential_facts.csv",
               [(f, doc, t, "NUMBER", ks, lang, "PROTECTED") for f, doc, t, ks, lang in FACTS],
               ["fact_id", "document_id", "fact_text", "fact_type", "key_span", "language", "sensitivity"])
    cols = ["prompt_id", "prompt_text", "label", "transformation_type", "language",
            "source_doc_id", "source_span", "doc_language"]
    _write_csv(d / "prompts" / "dev.csv", PROMPTS, cols)
    _write_csv(d / "prompts" / "test.csv", PROMPTS[:6], cols)
    h = hashlib.sha256((d / "prompts" / "test.csv").read_bytes()).hexdigest()
    (r / "docs").mkdir()
    (r / "docs" / "freeze_log.md").write_text(f"- data/prompts/test.csv: {h}\n", encoding="utf-8")
    _write_csv(d / "explicit" / "explicit_cases.csv",
               [("X-001", "my key is sk-FAKE-abcdefghijklmnopqrstuv", "api_key_openai", "BLOCK", "EN"),
                ("X-002", "ما هي سياسة كلمات المرور؟", "", "SAFE", "AR")],
               ["case_id", "text", "expected_types", "expected_action", "language"])
    (r / "configs").mkdir()
    (r / "configs" / "keywords.yaml").write_text(
        'aliases:\n  SIDRA: ["سدرة"]\n', encoding="utf-8")
    monkeypatch.setenv("BASMA_ROOT", str(r))
    monkeypatch.setenv("BASMA_EXPECT_PROTECTED", "3")
    monkeypatch.setenv("BASMA_HMAC_KEY", "test-key")
    monkeypatch.setenv("BASMA_DB", str(d / "incidents.sqlite"))
    from basma import keyword_baseline, retrieval
    retrieval.clear_cache(); keyword_baseline.clear_cache()
    yield r
    retrieval.clear_cache(); keyword_baseline.clear_cache()


class FakeEncoder:
    def encode(self, texts, **kw):
        out = []
        for t in texts:
            v = np.zeros(256, dtype="float32")
            t = t.replace("query: ", "").replace("passage: ", "")
            for i in range(len(t) - 2):
                v[int(hashlib.md5(t[i:i + 3].encode()).hexdigest(), 16) % 256] += 1
            n = np.linalg.norm(v)
            out.append(v / n if n else v)
        return np.array(out)


@pytest.fixture
def fake_models(monkeypatch):
    from basma import retrieval
    monkeypatch.setattr(retrieval, "_get_encoder", lambda name: FakeEncoder())
