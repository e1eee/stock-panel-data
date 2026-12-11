"""Trading calendar: ``panel.calendar`` against data/trading_calendar.csv.

2026 has 242 trading days and 2027 has 249. Spot checks below pin a
normal Friday, a Saturday, a Sunday makeup working day (2027-01-31)
and a Spring Festival holiday (2027-02-08).
"""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from panel.calendar import is_trading_day, today, trading_days_after


@pytest.mark.parametrize(
    "day,expected",
    [
        (date(2026, 12, 11), True),  # Friday
        (date(2026, 12, 12), False),  # Saturday
        (date(2027, 1, 31), True),  # Sunday, makeup working day
        (date(2027, 2, 8), False),  # Spring Festival holiday
    ],
)
def test_is_trading_day(day, expected):
    assert is_trading_day(day) == expected


def test_trading_days_after_excludes_start_day():
    result = trading_days_after(date(2026, 12, 11), 3, date(2027, 12, 31))
    assert [str(d) for d in result] == ["2026-12-14", "2026-12-15", "2026-12-16"]


def test_trading_days_after_skips_weekend():
    # 2026-12-11 is Friday; the next trading day is Monday 12-14.
    result = trading_days_after(date(2026, 12, 11), 1, date(2027, 12, 31))
    assert [str(d) for d in result] == ["2026-12-14"]


def test_today_is_shanghai_date():
    assert today() == datetime.now(ZoneInfo("Asia/Shanghai")).date()
