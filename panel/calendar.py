"""Trading calendar for the panel data layer.

Reads ``data/trading_calendar.csv`` (``date,is_trading_day``; 2026 from
exchange-calendars XSHG, 2027 from the State Council holiday notice,
including make-up working days) and answers trading-day questions in
Asia/Shanghai. Dates the CSV does not cover fall back to Mon-Fri.
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_PATH = Path("data/trading_calendar.csv")

_TRADING: set[date] | None = None
_KNOWN: set[date] | None = None


def load_calendar(path: str | Path = "data/trading_calendar.csv") -> set[date]:
    """Load the trading-day CSV; return the set of trading days.

    Also records every date the file covers, so :func:`is_trading_day`
    can tell "listed as a holiday" apart from "not in the file at all".
    """
    global _TRADING, _KNOWN
    trading: set[date] = set()
    known: set[date] = set()
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                day = date.fromisoformat(str(row["date"]).strip())
            except (KeyError, TypeError, ValueError):
                continue
            known.add(day)
            if str(row.get("is_trading_day", "")).strip() in ("1", "true", "True"):
                trading.add(day)
    _TRADING, _KNOWN = trading, known
    return set(trading)


def _ensure_loaded() -> None:
    global _TRADING, _KNOWN
    if _TRADING is None:
        try:
            load_calendar(DEFAULT_PATH)
        except OSError:
            # No calendar file: every date falls back to the weekday rule.
            _TRADING, _KNOWN = set(), set()


def is_trading_day(day: date) -> bool:
    """True if ``day`` is a trading day.

    Dates the CSV covers follow the CSV; dates it does not cover are
    treated as trading days when they fall on Mon-Fri (fail-open).
    """
    _ensure_loaded()
    assert _KNOWN is not None and _TRADING is not None
    if day in _KNOWN:
        return day in _TRADING
    return day.weekday() < 5


def trading_days_after(start: date, n: int, end: date) -> list[date]:
    """First ``n`` trading days after ``start`` (exclusive), up to ``end`` inclusive."""
    days: list[date] = []
    current = start + timedelta(days=1)
    while current <= end and len(days) < n:
        if is_trading_day(current):
            days.append(current)
        current += timedelta(days=1)
    return days


def today() -> date:
    """Today in Asia/Shanghai."""
    return datetime.now(TZ).date()
