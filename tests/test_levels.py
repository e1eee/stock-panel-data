"""Level formulas: ``engine.compute_levels``.

Bars are a DataFrame with ``date``/``open``/``high``/``low``/``close``/
``volume`` columns, oldest first (the same shape the old screening
runner used). Levels are checked against values recomputed from the
input frame itself, plus pinned numbers for the synthetic series.
"""

import pandas as pd
import pytest

from panel.engine import compute_levels


def make_bars(n=100):
    """100 bars: close rises steadily, then goes flat.

    closes: 10.0, 10.1, ..., 15.9 (60 bars), then 16.0 flat (40 bars).
    high = close + 0.5, low = close - 0.5, volume constant.
    """
    closes = [10.0 + 0.1 * i if i < 60 else 16.0 for i in range(n)]
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2026-08-03", periods=n),
            "open": closes,
            "high": [c + 0.5 for c in closes],
            "low": [c - 0.5 for c in closes],
            "close": closes,
            "volume": [1_000_000] * n,
        }
    )


def test_levels_from_rise_then_flat():
    bars = make_bars(100)
    levels = compute_levels(bars)
    assert levels is not None

    highs = bars["high"].astype(float)
    lows = bars["low"].astype(float)
    closes = bars["close"].astype(float)
    support = float(lows.iloc[-20:].min())
    resistance = float(highs.iloc[-60:].max())
    breakout = float(highs.iloc[-21:-1].max())

    # Pinned numbers for this synthetic series.
    assert levels["support"] == 15.5
    assert levels["resistance"] == 16.5
    assert levels["buy_point_breakout"] == 16.5
    assert levels["prev_high_20d"] == 16.5
    assert levels["target"] == 17.82
    assert levels["stop_loss"] == round(15.5 * 0.97, 2)

    # Same values recomputed from the input frame.
    assert levels["support"] == pytest.approx(support)
    assert levels["resistance"] == pytest.approx(resistance)
    assert levels["buy_point_breakout"] == pytest.approx(breakout)
    assert levels["prev_high_20d"] == pytest.approx(breakout)
    assert levels["target"] == pytest.approx(max(resistance, round(breakout * 1.08, 2)))
    assert levels["stop_loss"] == pytest.approx(round(support * 0.97, 2))
    assert levels["ma5"] == pytest.approx(float(closes.iloc[-5:].mean()))
    assert levels["ma20"] == pytest.approx(float(closes.iloc[-20:].mean()))
    assert levels["ma60"] == pytest.approx(float(closes.iloc[-60:].mean()))

    # Pullback buy point is the support level, shown merged on the card.
    assert levels["buy_point_pullback"] == pytest.approx(support)
    assert levels["buy_point_pullback"] == levels["support"]


@pytest.mark.parametrize("n", [0, 1, 60])
def test_too_few_bars_returns_none(n):
    assert compute_levels(make_bars(n)) is None


def test_61_bars_is_enough():
    assert compute_levels(make_bars(61)) is not None
