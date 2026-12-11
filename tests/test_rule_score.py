"""Rule score, plain grade bands and the 3-point grade hysteresis.

Score formula and grade bands are the old ``panel_rule_score`` rules,
unchanged: trend 35 / position 20 / volume 15 / momentum 20 /
stability 10; >=60 偏强, 40-59 观望, <40 偏弱; a grade only moves when
the score clears the boundary by at least 3 points.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from panel.engine import compute_rule_score, grade_for_score, plain_grade


def _bars(start, end, n=100):
    """Smooth straight-line closes from ``start`` to ``end``."""
    closes = [start + (end - start) * i / (n - 1) for i in range(n)]
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2026-08-03", periods=n),
            "open": closes,
            "high": [c + 0.05 for c in closes],
            "low": [c - 0.05 for c in closes],
            "close": closes,
            "volume": [1_000_000] * n,
        }
    )


def test_rule_score_shape_and_range():
    result = compute_rule_score(_bars(10.0, 20.0))
    assert result is not None
    assert set(result) >= {"score", "grade", "components", "inputs"}
    assert 0 <= result["score"] <= 100
    assert result["grade"] == plain_grade(result["score"])
    assert set(result["components"]) == {
        "trend",
        "position",
        "volume",
        "momentum",
        "stability",
    }


def test_uptrend_scores_much_higher_than_downtrend():
    up = compute_rule_score(_bars(10.0, 20.0))
    down = compute_rule_score(_bars(20.0, 10.0))
    assert up is not None and down is not None
    assert up["score"] >= 80
    assert up["grade"] == "偏强"
    assert down["score"] <= 30
    assert down["grade"] == "偏弱"
    assert up["score"] > down["score"]


def test_too_few_bars_returns_none():
    assert compute_rule_score(_bars(10.0, 20.0, n=60)) is None
    assert compute_rule_score(_bars(10.0, 20.0, n=61)) is not None


@pytest.mark.parametrize(
    "score,expected",
    [(100, "偏强"), (60, "偏强"), (59, "观望"), (40, "观望"), (39, "偏弱"), (0, "偏弱")],
)
def test_plain_grade_boundaries(score, expected):
    assert plain_grade(score) == expected


def test_grade_without_previous_grade_is_plain_band():
    assert grade_for_score(42) == ("观望", False)
    assert grade_for_score(59) == ("观望", False)
    assert grade_for_score(61) == ("偏强", False)


def test_hysteresis_weak_to_watch_needs_43():
    # Boundary is 40; the grade only moves once the score is 3 past it.
    assert grade_for_score(42, "偏弱", 30) == ("偏弱", False)
    assert grade_for_score(43, "偏弱", 30) == ("观望", True)


def test_hysteresis_strong_to_watch_needs_57():
    # Boundary is 60; moving down also needs 3 points of clearance.
    assert grade_for_score(58, "偏强", 70) == ("偏强", False)
    assert grade_for_score(57, "偏强", 70) == ("观望", True)


def test_real_sequence_002265_grades():
    """Regression: 002265 went 40 -> 33 -> 24, grades 观望 -> 偏弱 -> 偏弱."""
    grade, changed = grade_for_score(40)
    assert (grade, changed) == ("观望", False)
    grade, changed = grade_for_score(33, grade, 40)
    assert (grade, changed) == ("偏弱", True)
    grade, changed = grade_for_score(24, grade, 33)
    assert (grade, changed) == ("偏弱", False)


def test_seed_rule_history_sequence():
    """The same 40 -> 33 -> 24 sequence as stored in out/rule_history.jsonl."""
    path = Path(__file__).resolve().parents[1] / "out" / "rule_history.jsonl"
    if not path.exists():
        pytest.skip("seed rule_history.jsonl not present")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seq = [(r["score"], r["grade"]) for r in rows if r.get("code") == "002265"]
    assert seq == [(40, "观望"), (33, "偏弱"), (24, "偏弱")]
