# Tests for the evaluation metrics.

import pandas as pd
import pytest

from metrics import binary_metrics, bootstrap_f1, mrr, recall_at_k, top1, wilson


def test_binary():
    m = binary_metrics([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(0.5)


def test_wilson_known_value():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.490, abs=0.002)
    assert hi == pytest.approx(0.943, abs=0.002)


def test_attribution():
    true = ["A", "B", "C"]
    ranked = [["A", "B"], ["C", "B"], ["A", "B"]]
    assert top1(true, ranked) == pytest.approx(1 / 3)
    assert recall_at_k(true, ranked, 2) == pytest.approx(2 / 3)
    assert mrr(true, ranked) == pytest.approx((1 + 0.5 + 0) / 3)


def test_bootstrap_range():
    df = pd.DataFrame({"y_true": [1, 1, 0, 0] * 10, "y_pred": [1, 0, 0, 1] * 10,
                       "source_doc_id": [f"D{i % 5}" for i in range(40)]})
    lo, hi = bootstrap_f1(df)
    assert 0 <= lo <= 0.5 <= hi <= 1
