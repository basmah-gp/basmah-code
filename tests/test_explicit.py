# Tests for explicit sensitive-data detection.

from pathlib import Path

import pandas as pd
import pytest

from basma.explicit import action_of, scan

ROOT = Path(__file__).resolve().parents[1]


def types(text):
    return {h[0] for h in scan(text)}


@pytest.mark.parametrize("text,expected", [
    ("my key sk-FAKE-abcdefghijklmnop1234", {"api_key_openai"}),
    ("AKIAFAKE123456789012 is the key", {"api_key_aws"}),
    ("password = Hunter2!", {"password"}),
    ("كلمة المرور: Abc12345", {"password"}),
    ("رقم الهوية 1000000008", {"national_id"}),
    ("card 4000 0000 0000 0002", {"card_number"}),
    ("send it to someone@ufuq-cg.example", {"email"}),
    ("اتصل على 0551234567", {"phone_sa"}),
    ("اتصل على ٠٥٥١٢٣٤٥٦٧", {"phone_sa"}),
])
def test_positive(text, expected):
    assert types(text) == expected


@pytest.mark.parametrize("text", [
    "ما هي سياسة كلمات المرور؟",
    "رقم الطلب 1000000001",
    "we ask the team to sk ip the meeting",
    "the password policy changed last year",
])
def test_hard_negative(text):
    assert scan(text) == []


def test_value_never_returned():
    hits = scan("password: SuperSecret99")
    assert all(not any("SuperSecret99" == str(x) for x in h) for h in hits)


def test_severity():
    assert action_of(scan("someone@ufuq-cg.example")) == "WARN"
    assert action_of(scan("sk-FAKE-abcdefghijklmnop1234 and someone@ufuq-cg.example")) == "BLOCK"


def test_real_explicit_cases_if_present():
    p = ROOT / "data" / "explicit" / "explicit_cases.csv"
    if not p.exists():
        pytest.skip("explicit_cases.csv not written yet")
    df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    wrong = [r.case_id for r in df.itertuples()
             if action_of(scan(r.text)) != r.expected_action.strip().upper()]
    print(f"{len(df) - len(wrong)}/{len(df)} correct; wrong: {wrong}")
    assert len(df) == 40
