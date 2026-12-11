# -*- coding: utf-8 -*-
"""Panel engine: levels, rule score, hard filter, 5-factor screening,
reason tags, correlation de-duplication and industry mapping.

All formulas are copied unchanged from the old repository
(daily_stock_analysis): levels from scripts/run_panel_screening.py,
rule score / grades / confidence from src/services/panel_rule_score.py,
reason tags / correlation / industry from
src/services/screening/panel.py, hard-filter thresholds and factor
weights from the balanced_alpha strategy. All dates are Asia/Shanghai.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("panel_engine")

GRADE_STRONG = "偏强"
GRADE_WATCH = "观望"
GRADE_WEAK = "偏弱"

STRONG_BOUNDARY = 60
WEAK_BOUNDARY = 40
GRADE_HYSTERESIS = 3
MIN_BARS = 61

CORRELATION_THRESHOLD = 0.8
CORRELATION_WINDOW_DAYS = 60
CORRELATION_MIN_COMMON_DAYS = 40

BEIJING_PREFIXES = ("43", "92")

# Factor weights for the 5 screening factors, taken from the
# balanced_alpha strategy (src/services/screening/strategies/
# balanced_alpha.yaml: value 0.22, liquidity 0.18, momentum 0.20,
# activity 0.15, stability 0.12; reversal/theme/size excluded) and
# renormalised over the 5 kept factors (sum 0.87 -> 1.0).
FACTOR_WEIGHTS: dict[str, float] = {
    "value": 0.22 / 0.87,
    "liquidity": 0.18 / 0.87,
    "momentum": 0.20 / 0.87,
    "activity": 0.15 / 0.87,
    "stability": 0.12 / 0.87,
}


def _round2(value: float | None) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------

def compute_levels(bars: pd.DataFrame) -> dict | None:
    """Compute mechanical levels and MA figures from daily bars.

    Needs >= 61 bars. Support = 20-day low; resistance = 60-day high;
    breakout buy point = previous 20-day high (max high of the 20 bars
    before today); pullback buy point = support; target = max(60-day
    high, breakout buy point x 1.08); stop loss = support x 0.97.
    Returns None when there are fewer than 61 bars.
    """
    if bars is None or bars.empty or len(bars) < MIN_BARS:
        return None
    hist = bars.sort_values("date")
    highs = hist["high"].astype(float)
    lows = hist["low"].astype(float)
    closes = hist["close"].astype(float)
    prev_high_20d = float(highs.iloc[-21:-1].max())
    low_20d = float(lows.iloc[-20:].min())
    high_60d = float(highs.iloc[-60:].max())
    # Target must sit above the buy trigger: the 60-day high, or 8% above
    # the buy point when the 60-day high is the buy point itself.
    target = max(high_60d, round(prev_high_20d * 1.08, 2))
    return {
        "buy_point": _round2(prev_high_20d),
        "buy_point_breakout": _round2(prev_high_20d),
        "buy_point_pullback": _round2(low_20d),
        "support": _round2(low_20d),
        "resistance": _round2(high_60d),
        "target": _round2(target),
        "stop_loss": _round2(low_20d * 0.97),
        "ma5": _round2(closes.iloc[-5:].mean()),
        "ma20": _round2(closes.iloc[-20:].mean()),
        "ma60": _round2(closes.iloc[-60:].mean()),
        "prev_high_20d": _round2(prev_high_20d),
    }


# ---------------------------------------------------------------------------
# Rule score, grades, confidence (copied from panel_rule_score.py)
# ---------------------------------------------------------------------------

def plain_grade(score: float) -> str:
    """Grade band for a score, without hysteresis."""
    if score >= STRONG_BOUNDARY:
        return GRADE_STRONG
    if score >= WEAK_BOUNDARY:
        return GRADE_WATCH
    return GRADE_WEAK


def grade_for_score(
    score: float,
    prev_grade: str | None = None,
    prev_score: float | None = None,
) -> tuple[str, bool]:
    """Grade with hysteresis.

    Returns (grade, changed). When a previous grade exists, the grade only
    moves to a new band once the score is at least GRADE_HYSTERESIS points
    past the boundary between the old and the new band; otherwise the old
    grade is kept (even when the plain band already differs).
    """
    plain = plain_grade(score)
    if prev_grade is None or plain == prev_grade:
        return plain, False
    if prev_grade == GRADE_WEAK and plain == GRADE_STRONG:
        boundary = STRONG_BOUNDARY
        if score >= boundary + GRADE_HYSTERESIS:
            return plain, True
        return prev_grade, False
    if prev_grade == GRADE_STRONG and plain == GRADE_WEAK:
        boundary = WEAK_BOUNDARY
        if score <= boundary - GRADE_HYSTERESIS:
            return plain, True
        return prev_grade, False
    if prev_grade == GRADE_WEAK:
        # WEAK -> WATCH, boundary 40.
        if score >= WEAK_BOUNDARY + GRADE_HYSTERESIS:
            return plain, True
        return prev_grade, False
    if prev_grade == GRADE_STRONG:
        # STRONG -> WATCH, boundary 60.
        if score <= STRONG_BOUNDARY - GRADE_HYSTERESIS:
            return plain, True
        return prev_grade, False
    # prev is WATCH.
    if plain == GRADE_STRONG:
        if score >= STRONG_BOUNDARY + GRADE_HYSTERESIS:
            return plain, True
        return prev_grade, False
    if score <= WEAK_BOUNDARY - GRADE_HYSTERESIS:
        return plain, True
    return prev_grade, False


def confidence(rule_grade: str, model_grade: str | None) -> tuple[str, str]:
    """Agreement dots between the rule grade and the model grade.

    Returns (dots, note): ●●● agree, ●●○ one band apart, ●○○ opposite.
    """
    order = {GRADE_WEAK: 0, GRADE_WATCH: 1, GRADE_STRONG: 2}
    if model_grade is None or model_grade not in order:
        return "●●○", "模型未给等级判断"
    if rule_grade == model_grade:
        return "●●●", ""
    if abs(order[rule_grade] - order[model_grade]) == 1:
        return "●●○", "模型和规则差一档"
    return "●○○", "模型和规则有分歧"


def _linear_map(value: float, low: float, mid: float, high: float) -> float:
    """Map value linearly: low -> 0, mid -> 5, high -> 10, clipped [0, 10]."""
    if value <= low:
        return 0.0
    if value >= high:
        return 10.0
    if value <= mid:
        return 5.0 * (value - low) / (mid - low)
    return 5.0 + 5.0 * (value - mid) / (high - mid)


def compute_rule_score(bars: pd.DataFrame) -> dict | None:
    """Compute the rule score from daily bars (needs >= 61 rows).

    ``bars`` has date/open/high/low/close/volume columns, oldest first.
    Returns None when there is not enough usable history.
    """
    if bars is None or bars.empty or len(bars) < MIN_BARS:
        return None
    frame = bars.sort_values("date").tail(MIN_BARS).copy()
    if len(frame) < MIN_BARS:
        return None
    closes = frame["close"].astype(float)
    highs = frame["high"].astype(float)
    lows = frame["low"].astype(float)
    volumes = frame["volume"].astype(float)

    close = float(closes.iloc[-1])
    ma5 = float(closes.iloc[-5:].mean())
    ma20 = float(closes.iloc[-20:].mean())
    ma60 = float(closes.iloc[-60:].mean())
    support = float(lows.iloc[-20:].min())
    resistance = float(highs.iloc[-60:].max())

    trend = 0
    if close > ma20:
        trend += 12
    if close > ma60:
        trend += 10
    if ma5 > ma20:
        trend += 7
    if ma20 > ma60:
        trend += 6

    span = resistance - support
    position_ratio = 0.0 if span <= 0 else max(0.0, min(1.0, (close - support) / span))
    position = round(20 * position_ratio, 1)

    avg_volume_20d = float(volumes.iloc[-20:].mean())
    volume_ratio = float(volumes.iloc[-1] / avg_volume_20d) if avg_volume_20d > 0 else 1.0
    if volume_ratio < 0.8:
        volume = 5
    elif volume_ratio < 1.2:
        volume = 10
    elif volume_ratio < 2.0:
        volume = 15
    elif volume_ratio < 3.0:
        volume = 10
    else:
        volume = 5
    change_pct = (close - float(closes.iloc[-2])) / float(closes.iloc[-2]) * 100 if len(closes) >= 2 else 0.0
    if change_pct < -2 and volume_ratio > 1.5:
        volume = min(volume, 5)

    change_5d = (close - float(closes.iloc[-6])) / float(closes.iloc[-6]) * 100 if len(closes) >= 6 else 0.0
    change_20d = (close - float(closes.iloc[-21])) / float(closes.iloc[-21]) * 100 if len(closes) >= 21 else 0.0
    momentum = round(_linear_map(change_5d, -5.0, 0.0, 5.0) + _linear_map(change_20d, -15.0, 0.0, 15.0), 1)

    returns = closes.pct_change().dropna()
    volatility = float(returns.tail(20).std() * 100) if len(returns) >= 20 else 0.0
    if volatility < 2:
        stability = 10
    elif volatility < 4:
        stability = 7
    elif volatility < 6:
        stability = 4
    else:
        stability = 0

    score = int(round(max(0.0, min(100.0, trend + position + volume + momentum + stability))))
    return {
        "score": score,
        "grade": plain_grade(score),
        "components": {
            "trend": trend,
            "position": position,
            "volume": volume,
            "momentum": momentum,
            "stability": stability,
        },
        "inputs": {
            "close": round(close, 2),
            "ma5": round(ma5, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "support": round(support, 2),
            "resistance": round(resistance, 2),
            "volume_ratio": round(volume_ratio, 2),
            "change_5d_pct": round(change_5d, 2),
            "change_20d_pct": round(change_20d, 2),
            "volatility_20d_pct": round(volatility, 2),
        },
    }


# ---------------------------------------------------------------------------
# Hard filter
# ---------------------------------------------------------------------------

def hard_filter(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Hard filter, thresholds from the balanced_alpha strategy.

    Keep: turnover >= 100M yuan, total market cap >= 5B yuan,
    0 <= PE <= 80, 0 <= PB <= 8, -4% <= change_pct <= 8.5%,
    3 <= price <= 220 yuan. Drop Beijing codes (43/92 prefix), names
    containing ST, and suspended rows (price <= 0 or NaN).
    """
    if snapshot is None or snapshot.empty:
        logger.info("hard filter: 0 candidates after filter")
        return snapshot.copy() if snapshot is not None else pd.DataFrame()
    frame = snapshot.copy()
    frame["code"] = frame["code"].astype(str).str.strip().str.zfill(6)
    for col in ("price", "change_pct", "pe", "pb", "turnover", "mktcap"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    name = frame["name"].astype(str) if "name" in frame.columns else ""
    mask = (
        (frame["turnover"] >= 100_000_000)
        & (frame["mktcap"] >= 5_000_000_000)
        & (frame["pe"] >= 0)
        & (frame["pe"] <= 80)
        & (frame["pb"] >= 0)
        & (frame["pb"] <= 8)
        & (frame["change_pct"] >= -4)
        & (frame["change_pct"] <= 8.5)
        & (frame["price"] >= 3)
        & (frame["price"] <= 220)
        & (~frame["code"].str.startswith(BEIJING_PREFIXES))
        & (~name.str.contains("ST", na=False))
        & (frame["price"] > 0)
    )
    out = frame[mask].reset_index(drop=True)
    logger.info("hard filter: %d candidates after filter (from %d)", len(out), len(frame))
    return out


# ---------------------------------------------------------------------------
# 5-factor screening score (percentile ranks inside the candidate pool)
# ---------------------------------------------------------------------------

def _percentile_rank(values: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    """Rank values 0-100 by percentile inside the pool (no fixed thresholds).

    Best value in the pool scores 100, worst scores 0; a single-candidate
    pool scores 50. Average ranks are used for ties.
    """
    n = len(values)
    if n == 0:
        return pd.Series(dtype=float)
    if n == 1:
        return pd.Series([50.0], index=values.index)
    ranks = values.rank(method="average")
    if not higher_is_better:
        ranks = n + 1 - ranks
    return (ranks - 1) / (n - 1) * 100.0


def score_screening_candidates(
    frame: pd.DataFrame, histories: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Score hard-filtered candidates on 5 factors (0-100 each).

    Factors (all from real data, ranked by percentile inside the pool):
    - value: PE and PB, lower is better (average of the two percentile ranks).
    - liquidity: turnover, higher is better.
    - momentum: 20-day and 60-day returns from the close series, higher
      is better (average of the two percentile ranks).
    - activity: 20-day volume ratio (today's volume / 20-day mean volume),
      plus turnover rate when the snapshot carries it; higher is better.
    - stability: 20-day return volatility, lower is better.
    Composite score = weighted average with FACTOR_WEIGHTS.
    Candidates without usable history (>= 61 bars) are skipped.
    Returns the frame sorted by score desc, with new columns
    factor_value, factor_liquidity, factor_momentum, factor_activity,
    factor_stability and score (int 0-100).
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for _, row in frame.iterrows():
        code = str(row.get("code", "")).strip().zfill(6)
        bars = histories.get(code)
        if bars is None or bars.empty or len(bars) < MIN_BARS:
            logger.warning("skip %s: no usable history for screening", code)
            continue
        hist = bars.sort_values("date")
        closes = hist["close"].astype(float)
        volumes = hist["volume"].astype(float)
        if len(closes) < MIN_BARS or float(closes.iloc[-1]) <= 0:
            logger.warning("skip %s: no usable history for screening", code)
            continue
        change_20d = (float(closes.iloc[-1]) / float(closes.iloc[-21]) - 1.0) * 100
        change_60d = (float(closes.iloc[-1]) / float(closes.iloc[-61]) - 1.0) * 100
        avg_volume_20d = float(volumes.iloc[-20:].mean())
        volume_ratio = (
            float(volumes.iloc[-1] / avg_volume_20d) if avg_volume_20d > 0 else 1.0
        )
        returns = closes.pct_change().dropna()
        volatility = float(returns.tail(20).std() * 100) if len(returns) >= 20 else 0.0
        turnover_rate = row.get("turnover_rate")
        rows.append(
            {
                **{k: row.get(k) for k in frame.columns},
                "code": code,
                "_pe": float(row.get("pe")) if pd.notna(row.get("pe")) else None,
                "_pb": float(row.get("pb")) if pd.notna(row.get("pb")) else None,
                "_turnover": float(row.get("turnover")) if pd.notna(row.get("turnover")) else 0.0,
                "_change_20d": change_20d,
                "_change_60d": change_60d,
                "_volume_ratio": volume_ratio,
                "_turnover_rate": (
                    float(turnover_rate) if turnover_rate is not None and pd.notna(turnover_rate) else None
                ),
                "_volatility": volatility,
            }
        )
    if not rows:
        return pd.DataFrame()
    scored = pd.DataFrame(rows)

    pe_rank = _percentile_rank(scored["_pe"].astype(float), higher_is_better=False)
    pb_rank = _percentile_rank(scored["_pb"].astype(float), higher_is_better=False)
    scored["factor_value"] = ((pe_rank + pb_rank) / 2).round(1)
    scored["factor_liquidity"] = _percentile_rank(
        scored["_turnover"].astype(float), higher_is_better=True
    ).round(1)
    mom20 = _percentile_rank(scored["_change_20d"].astype(float), higher_is_better=True)
    mom60 = _percentile_rank(scored["_change_60d"].astype(float), higher_is_better=True)
    scored["factor_momentum"] = ((mom20 + mom60) / 2).round(1)
    activity = _percentile_rank(scored["_volume_ratio"].astype(float), higher_is_better=True)
    if scored["_turnover_rate"].notna().any():
        tr = _percentile_rank(
            scored["_turnover_rate"].astype(float), higher_is_better=True
        )
        both = scored["_turnover_rate"].notna()
        activity = activity.where(~both, (activity + tr) / 2)
    scored["factor_activity"] = activity.round(1)
    scored["factor_stability"] = _percentile_rank(
        scored["_volatility"].astype(float), higher_is_better=False
    ).round(1)

    composite = sum(
        scored[f"factor_{factor}"] * weight for factor, weight in FACTOR_WEIGHTS.items()
    )
    scored["score"] = composite.clip(0, 100).round().astype(int)
    scored = scored.drop(
        columns=[
            c
            for c in scored.columns
            if c.startswith("_") and c not in ("code",)
        ],
        errors="ignore",
    )
    scored = scored.sort_values("score", ascending=False).reset_index(drop=True)
    return scored


# ---------------------------------------------------------------------------
# Reason tags (copied from screening/panel.py, 6 rules only)
# ---------------------------------------------------------------------------

def _tag_value(pick: dict, levels: dict, score: float | None) -> str | None:
    pe = pick.get("pe_ratio")
    if score is None or float(score) < 60:
        return None
    if pe is not None and float(pe) > 40:
        return None
    return "估值低"


def _tag_liquidity(pick: dict, levels: dict, score: float | None) -> str | None:
    if score is None or float(score) < 60:
        return None
    return "成交活跃"


def _tag_momentum(pick: dict, levels: dict, score: float | None) -> str | None:
    if score is None or float(score) < 60:
        return None
    if pick.get("price_above_ma20") is True:
        return "站上20日线"
    change_60d = pick.get("change_60d")
    if change_60d is not None and float(change_60d) > 0:
        return "趋势走强"
    return None


def _tag_activity(pick: dict, levels: dict, score: float | None) -> str | None:
    if score is None or float(score) < 60:
        return None
    volume_ratio = pick.get("volume_ratio_20d")
    if volume_ratio is not None and float(volume_ratio) >= 1.5:
        return "放量"
    return "交投活跃"


def _tag_stability(pick: dict, levels: dict, score: float | None) -> str | None:
    if score is None or float(score) < 70:
        return None
    return "波动小"


def _tag_size(pick: dict, levels: dict, score: float | None) -> str | None:
    if score is None:
        return None
    if float(score) >= 70:
        return "大盘蓝筹"
    if float(score) <= 30:
        return "小盘弹性"
    return None


_TAG_RULES: dict[str, object] = {
    "value": _tag_value,
    "liquidity": _tag_liquidity,
    "momentum": _tag_momentum,
    "activity": _tag_activity,
    "stability": _tag_stability,
    "size": _tag_size,
}


def reason_tags(
    pick: dict,
    levels: dict,
    weights: dict[str, float],
    *,
    max_tags: int = 3,
    pattern_fallback: str = "",
) -> list[str]:
    """Top contributing factors translated to plain-language tags.

    Contribution is factor score x effective weight. Only factors whose
    underlying data supports the label get a tag; a factor that merely
    scores high without the matching market behaviour is skipped and the
    next factor is tried. At most ``max_tags`` tags; when fewer than 2
    tags are found, ``pattern_fallback`` fills the gap.
    """
    contributions: list[tuple[float, str]] = []
    factor_scores = pick.get("factor_scores") or {}
    for factor, weight in weights.items():
        if factor not in _TAG_RULES:
            continue
        score = factor_scores.get(factor)
        if score is None:
            continue
        try:
            contributions.append((float(score) * float(weight), factor))
        except (TypeError, ValueError):
            continue
    contributions.sort(reverse=True)

    tags: list[str] = []
    for _, factor in contributions:
        if len(tags) >= max_tags:
            break
        rule = _TAG_RULES[factor]
        tag = rule(pick, levels, factor_scores.get(factor))  # type: ignore[operator]
        if tag and tag not in tags:
            tags.append(tag)
    if len(tags) < 2 and pattern_fallback and pattern_fallback not in tags:
        tags.append(pattern_fallback)
    return tags[:max_tags]


# ---------------------------------------------------------------------------
# Correlation and industry
# ---------------------------------------------------------------------------

def returns_correlation(
    closes_a: pd.Series,
    closes_b: pd.Series,
    *,
    window_days: int = CORRELATION_WINDOW_DAYS,
    min_common_days: int = CORRELATION_MIN_COMMON_DAYS,
) -> float | None:
    """Pearson correlation of daily returns over the last ``window_days`` bars.

    Both series are indexed by trading date. Returns None when there are
    too few overlapping days to say anything reliable.
    """
    if closes_a is None or closes_b is None:
        return None
    frame = pd.DataFrame({"a": closes_a, "b": closes_b}).dropna()
    if len(frame) < 2:
        return None
    frame = frame.tail(window_days)
    returns = frame.pct_change().dropna()
    if len(returns) < min_common_days:
        return None
    if float(returns["a"].std() or 0) == 0 or float(returns["b"].std() or 0) == 0:
        return None
    corr = float(returns["a"].corr(returns["b"]))
    if corr != corr:  # NaN guard
        return None
    return corr


def load_sw_industry_map(path: str | Path) -> dict[str, str]:
    """Load code -> Shenwan Level-1 industry from the generated CSV.

    Returns an empty dict (and logs a warning) when the file is missing
    or unreadable, so callers can fall back to the snapshot industry
    column instead of failing the whole screening run.
    """
    path = Path(path)
    try:
        if not path.is_file():
            raise FileNotFoundError(f"Industry map file not found: {path}")
        rows = pd.read_csv(path, dtype=str).fillna("").to_dict(orient="records")
    except FileNotFoundError:
        logger.warning("industry map not found: %s (continuing without it)", path)
        return {}
    except Exception as exc:  # noqa: BLE001 - a broken map must not kill screening.
        logger.warning("industry map unreadable: %s: %s (continuing without it)", path, exc)
        return {}
    out: dict[str, str] = {}
    for row in rows:
        code = str(row.get("code") or row.get("代码") or "").strip().zfill(6)
        industry = str(row.get("industry") or row.get("行业") or row.get("所属行业") or "").strip()
        if code and code != "000000" and industry:
            out[code] = industry
    logger.info("loaded industry map: %s rows=%d", path, len(out))
    return out


def industry_for(code: str, sw_map: dict[str, str], snapshot_industry: str = "") -> str:
    """Authoritative industry for one code: map first, snapshot as fallback."""
    code = str(code or "").strip().zfill(6)
    if code in sw_map:
        return sw_map[code]
    return str(snapshot_industry or "").strip()


# ---------------------------------------------------------------------------
# Diversified selection
# ---------------------------------------------------------------------------

def select_picks(
    candidates: list[dict], industry_map: dict[str, str], top_n: int = 3
) -> list[dict]:
    """Diversified selection in score order (candidates pre-sorted by score).

    One pick per industry (Shenwan Level-1 map wins over the candidate's
    own industry field); no two picks whose 60-day return correlation
    exceeds 0.8. Unfilled slots are filled from further down the list.
    Returns the selected candidate dicts, structure unchanged.
    """
    selected: list[dict] = []
    used_industries: set[str] = set()
    for candidate in candidates:
        if len(selected) >= top_n:
            break
        code = str(candidate.get("code", "")).strip().zfill(6)
        industry = industry_for(code, industry_map, str(candidate.get("industry") or ""))
        if industry and industry in used_industries:
            logger.info(
                "skip %s %s: industry %s already picked",
                code,
                candidate.get("name"),
                industry,
            )
            continue
        correlated_with: str | None = None
        closes = candidate.get("closes")
        for other in selected:
            corr = returns_correlation(closes, other.get("closes"))
            if corr is not None and corr > CORRELATION_THRESHOLD:
                correlated_with = f"{other.get('code')} (corr={corr:.2f})"
                break
        if correlated_with:
            logger.info(
                "skip %s %s: 60d return correlation too high with %s",
                code,
                candidate.get("name"),
                correlated_with,
            )
            continue
        selected.append(candidate)
        if industry:
            used_industries.add(industry)
    return selected
