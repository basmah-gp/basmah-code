# Tests for normalization and chunking.

from basma.text import chunk_doc, normalize, split_sentences


def test_arabic_digits_and_thousands():
    assert normalize("٦٤٠٠") == "6400"
    assert normalize("6,400 ريال") == "6400 ريال"
    assert normalize("1,234,567") == "1234567"
    assert normalize("20%, 30%") == "20%, 30%"


def test_alef_ya_diacritics():
    assert normalize("إأآ") == "ااا"
    assert normalize("مستشفى") == "مستشفي"
    assert normalize("مُستَشار") == "مستشار"
    assert normalize("مـــدير") == "مدير"


def test_bm25_normalization():
    assert normalize("والشركة الكبيرة", for_bm25=True) == "شركه كبيره"


def test_no_split_inside_decimal():
    s = split_sentences("النسبة 6.5 في المئة. الجملة الثانية؟ ثالثة")
    assert s == ["النسبة 6.5 في المئة.", "الجملة الثانية؟", "ثالثة"]


def test_chunks_skip_header_and_overlap():
    text = "DOC-001 | Restricted | v1.0\n" + " ".join(f"جملة رقم {i}." for i in range(1, 8))
    ch = chunk_doc("DOC-001", text)
    assert all("DOC-001 |" not in c["text"] for c in ch)
    assert ch[0]["start_sentence"] == 0 and ch[1]["start_sentence"] == 2
    assert ch[-1]["text"].endswith("7.")
    assert all(len(c["text"].split()) <= 120 for c in ch)


def test_build_chunks_cover_key_spans(tiny_repo, capsys):
    from basma.text import build_chunks
    chunks = build_chunks()
    assert {c["doc_id"] for c in chunks} == {"DOC-001", "DOC-002", "DOC-003"}
    assert "every key_span sits inside" in capsys.readouterr().out
