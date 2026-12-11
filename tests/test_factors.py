"""Five-factor screening scores: ``engine.score_screening_candidates``.

The five factors are value (PE/PB), liquidity (amount), momentum
(20/60-day gains), activity (volume ratio / turnover) and stability
(return volatility). Every factor score and the total score must stay
in [0, 100], and a candidate with clearly stronger momentum must score
higher when everything else is equal.
"""

import pandas as pd

from panel.engine import score_screening_candidates

FACTOR_COLS = [
    "factor_value",
    "factor_liquidity",
    "factor_momentum",
    "factor_activity",
    "factor_stability",
]


def _bars(closes):
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2026-09-01", periods=len(closes)),
            "open": closes,
            "high": [c * 1.005 for c in closes],
            "low": [c * 0.995 for c in closes],
            "close": closes,
            "volume": [1_000_000] * len(closes),
        }
    )


def _snapshot_row(code, name):
    """Identical snapshot inputs for both candidates.

    Momentum comes from the close histories, not from snapshot columns,
    so the two rows are the same here; only the histories differ.
    """
    return {
        "code": code,
        "name": name,
        "price": 10.0,
        "pe": 15.0,
        "pb": 2.0,
        "turnover": 2e8,
        "turnover_rate": 2.0,
    }


def _histories():
    # A: smooth steady rise, +12% in 20 days and +40% in 60 days.
    strong = [10.0 * (1.0067 ** i) for i in range(61)]
    # B: flat price, no momentum at all.
    flat = [10.0] * 61
    return {
        "600000": _bars(strong),
        "600001": _bars(flat),
    }


def test_factor_scores_in_range():
    frame = pd.DataFrame(
        [
            _snapshot_row("600000", "浦发银行"),
            _snapshot_row("600001", "工商银行"),
        ]
    )
    scored = score_screening_candidates(frame, _histories())
    assert len(scored) == 2
    for col in FACTOR_COLS + ["score"]:
        assert col in scored.columns, f"missing column {col}"
        assert scored[col].between(0, 100).all(), f"{col} out of [0, 100]"


def test_stronger_momentum_scores_higher():
    frame = pd.DataFrame(
        [
            _snapshot_row("600000", "浦发银行"),
            _snapshot_row("600001", "工商银行"),
        ]
    )
    scored = score_screening_candidates(frame, _histories())
    by_code = {str(c).zfill(6): row for c, row in zip(scored["code"], scored.to_dict("records"))}
    assert by_code["600000"]["factor_momentum"] > by_code["600001"]["factor_momentum"]
    assert by_code["600000"]["score"] > by_code["600001"]["score"]
