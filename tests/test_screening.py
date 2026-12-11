"""Hard filter boundaries and diversified selection (``engine``).

Hard filter boundaries follow the old screening rules: PE 0-80,
price 3-220, ST names out, Beijing board (codes starting 43/92) out.
The snapshot uses the engine's own column names: ``pe`` / ``pb`` /
``turnover`` (yuan) / ``mktcap`` (yuan) / ``change_pct``.
Selection keeps one pick per Shenwan Level-1 industry and drops the
lower-scored of any pair whose 60-day return correlation is above 0.8,
backfilling from further down the ranked list.

``select_picks`` takes a list of candidate dicts, pre-sorted by score
desc. Candidates carry their 60+ bar close series in a ``closes``
field (one ``pd.Series`` per candidate, date-indexed), which is what
``returns_correlation`` compares.
"""

import numpy as np
import pandas as pd

from panel.engine import hard_filter, returns_correlation, select_picks

INDUSTRY_MAP = {
    "600000": "银行",
    "600001": "银行",
    "600002": "医药",
    "600003": "食品饮料",
    "600004": "电子",
}


# ---------------------------------------------------------------------------
# Hard filter
# ---------------------------------------------------------------------------


def _row(code="600000", name="浦发银行", price=10.0, pe=15.0, pb=2.0,
         turnover=2e8, mktcap=1e10, change_pct=1.0, industry="银行"):
    """One snapshot row that passes every hard filter by a wide margin."""
    return {
        "code": code,
        "name": name,
        "price": price,
        "pe": pe,
        "pb": pb,
        "turnover": turnover,
        "mktcap": mktcap,
        "change_pct": change_pct,
        "industry": industry,
    }


def _codes(frame):
    return [str(c).zfill(6) for c in frame["code"]]


def test_hard_filter_keeps_baseline():
    result = hard_filter(pd.DataFrame([_row()]))
    assert _codes(result) == ["600000"]


def test_hard_filter_boundaries():
    base = _row()
    cases = [
        ("PE 80 passes", _row(code="600001", pe=80.0), True),
        ("PE 81 rejected", _row(code="600002", pe=81.0), False),
        ("price 2.99 rejected", _row(code="600003", price=2.99), False),
        ("price 3.00 passes", _row(code="600004", price=3.00), True),
        ("Beijing 43 rejected", _row(code="430001", name="北交测试"), False),
        ("ST name rejected", _row(code="600005", name="ST康美"), False),
    ]
    for label, variant, kept in cases:
        result = hard_filter(pd.DataFrame([base, variant]))
        assert "600000" in _codes(result), label  # baseline always survives
        assert (variant["code"] in _codes(result)) == kept, label


def test_hard_filter_empty_snapshot():
    result = hard_filter(pd.DataFrame([_row()]).iloc[0:0])
    assert len(result) == 0


# ---------------------------------------------------------------------------
# Correlation helper
# ---------------------------------------------------------------------------


def _closes(seed, n=61, start=10.0):
    """Deterministic close series with varying daily returns."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.001, 0.01, size=n - 1)
    closes = [start]
    for r in rets:
        closes.append(closes[-1] * (1 + r))
    return pd.Series(closes, index=pd.bdate_range("2026-09-01", periods=n))


def test_returns_correlation_identical_returns_is_one():
    series = _closes(21)
    assert returns_correlation(series, series * 1.5) == 1.0


def test_returns_correlation_independent_series_is_low():
    assert returns_correlation(_closes(21), _closes(22)) < 0.8


def test_returns_correlation_too_short_returns_none():
    series = _closes(31, n=10)
    assert returns_correlation(series, series) is None


# ---------------------------------------------------------------------------
# Diversified selection
# ---------------------------------------------------------------------------


def _candidates(rows):
    """Candidates are a list of dicts, pre-sorted by score desc."""
    return sorted(rows, key=lambda r: r["score"], reverse=True)


def _candidate(code, name, industry, score, closes):
    return {
        "code": code,
        "name": name,
        "industry": industry,
        "score": score,
        "closes": closes,
    }


def _pick_codes(picks):
    if isinstance(picks, pd.DataFrame):
        return [str(c).zfill(6) for c in picks["code"]]
    return [str(p["code"]).zfill(6) for p in picks]


def test_same_industry_keeps_higher_score():
    candidates = _candidates(
        [
            _candidate("600000", "浦发银行", "银行", 90, _closes(1)),
            _candidate("600001", "工商银行", "银行", 80, _closes(2)),
            _candidate("600003", "伊利股份", "食品饮料", 70, _closes(3)),
        ]
    )
    codes = _pick_codes(select_picks(candidates, INDUSTRY_MAP, top_n=3))
    assert "600000" in codes  # higher-scored bank kept
    assert "600001" not in codes  # same industry, lower score
    assert "600003" in codes


def test_correlated_pair_keeps_higher_score():
    synced = _closes(11)
    candidates = _candidates(
        [
            _candidate("600000", "浦发银行", "银行", 90, synced),
            # Same daily returns as 600000 (scaled price), corr = 1.0.
            _candidate("600002", "恒瑞医药", "医药", 85, synced * 1.5),
            _candidate("600003", "伊利股份", "食品饮料", 70, _closes(12)),
        ]
    )
    codes = _pick_codes(select_picks(candidates, INDUSTRY_MAP, top_n=3))
    assert "600000" in codes
    assert "600002" not in codes  # correlated with the higher-scored pick
    assert "600003" in codes


def test_backfill_when_slots_unfilled():
    synced = _closes(41)
    candidates = _candidates(
        [
            _candidate("600000", "浦发银行", "银行", 90, synced),
            _candidate("600001", "工商银行", "银行", 80, _closes(42)),
            _candidate("600002", "恒瑞医药", "医药", 85, synced * 1.5),
            _candidate("600003", "伊利股份", "食品饮料", 70, _closes(43)),
            _candidate("600004", "立讯精密", "电子", 60, _closes(44)),
        ]
    )
    codes = set(_pick_codes(select_picks(candidates, INDUSTRY_MAP, top_n=3)))
    # 600001 drops on industry, 600002 drops on correlation, 600004 backfills.
    assert codes == {"600000", "600003", "600004"}
