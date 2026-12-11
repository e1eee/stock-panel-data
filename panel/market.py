# -*- coding: utf-8 -*-
"""Market data fetching for the stock panel (free, keyless sources only).

Sources: Sina (primary) and Tencent (backup). No akshare, no futu, no
tushare, no paid source, no API key anywhere in this module.
All dates are Asia/Shanghai.
"""

from __future__ import annotations

import logging
from zoneinfo import ZoneInfo

import pandas as pd
import requests

logger = logging.getLogger("panel_market")

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

_SINA_SNAPSHOT_URL = (
    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "Market_Center.getHQNodeData"
)
_SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://vip.stock.finance.sina.com.cn/mkt/",
}
_TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
_SINA_KLINE_URL = (
    "https://quotes.sina.cn/cn/api/openapi.php/CN_MarketDataService.getKLineData"
)
_HS300_KLINE_URL = (
    "https://quotes.sina.cn/cn/api/json_v2.php/"
    "CN_MarketData.getKLineData?symbol=sh000300&scale=240&ma=no&datalen=260"
)
_INDEX_QUOTE_URL = "https://hq.sinajs.cn/list=sh000001,sz399001,sz399006,sh000300"

_SNAPSHOT_COLUMNS = (
    "code",
    "name",
    "price",
    "change_pct",
    "pe",
    "pb",
    "turnover",
    "volume",
    "mktcap",
    "circ_mktcap",
    "industry",
)
_INDEX_CODES = ("sh000001", "sz399001", "sz399006", "sh000300")


def _to_tencent_code(code: str) -> str:
    """Prefix a 6-digit code with the market prefix Tencent/Sina expect."""
    raw = str(code).strip().zfill(6)
    if raw.startswith(("4", "8", "920")):
        return f"bj{raw}"
    if raw.startswith(("6", "9", "5")):
        return f"sh{raw}"
    return f"sz{raw}"


def _normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw K-line frame to date/open/high/low/close/volume.

    Oldest bar first; date is a datetime.
    """
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    for col in ("open", "high", "low", "close", "volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["date", "close"])
    frame = frame.sort_values("date").reset_index(drop=True)
    return frame[["date", "open", "high", "low", "close", "volume"]]


def fetch_snapshot() -> pd.DataFrame:
    """Fetch the full A-share snapshot from Sina.

    Returns a DataFrame with columns: code (6-digit string), name, price,
    change_pct, pe, pb, turnover (yuan), volume (shares), mktcap (yuan),
    circ_mktcap (yuan), industry (empty string: Sina carries no industry).
    Sina reports market caps in ten-thousand yuan; they are scaled to yuan.
    Retries 3 times; raises RuntimeError on failure.
    """
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            return _fetch_sina_snapshot_once()
        except Exception as exc:  # noqa: BLE001 - retry, then raise.
            last_error = exc
            logger.warning("sina snapshot attempt %d failed: %s", attempt, exc)
    raise RuntimeError(f"sina snapshot failed after 3 attempts: {last_error}")


def _fetch_sina_snapshot_once() -> pd.DataFrame:
    page = 1
    page_size = 100
    all_items: list[dict] = []
    while True:
        resp = requests.get(
            _SINA_SNAPSHOT_URL,
            params={
                "page": page,
                "num": page_size,
                "sort": "symbol",
                "asc": 1,
                "node": "hs_a",
                "symbol": "",
                "_s_r_a": "page",
            },
            headers=_SINA_HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list):
            raise RuntimeError("sina snapshot returned malformed data")
        if not items:
            break
        all_items.extend(items)
        if len(items) < page_size:
            break
        page += 1
    if not all_items:
        raise RuntimeError("sina returned empty data")
    df = pd.DataFrame(all_items)
    for col in ("mktcap", "nmc"):
        if col in df.columns:
            # Sina exposes market caps in ten-thousand yuan; normalize to yuan.
            df[col] = pd.to_numeric(df[col], errors="coerce") * 10000
    return _normalize_snapshot(df)


def _normalize_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Map Sina snapshot fields onto the panel snapshot schema."""
    rename_map = {
        "code": "code",
        "name": "name",
        "trade": "price",
        "changepercent": "change_pct",
        "amount": "turnover",
        "volume": "volume",
        "mktcap": "mktcap",
        "nmc": "circ_mktcap",
        "per": "pe",
        "pb": "pb",
    }
    frame = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}).copy()
    for col in ("price", "change_pct", "pe", "pb", "turnover", "volume", "mktcap", "circ_mktcap"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "code" in frame.columns:
        frame["code"] = frame["code"].astype(str).str.strip().str.zfill(6)
    for col in _SNAPSHOT_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA if col != "industry" else ""
    frame["industry"] = ""
    frame = frame.dropna(subset=["price"])
    frame = frame[frame["price"] > 0]
    return frame[list(_SNAPSHOT_COLUMNS)].reset_index(drop=True)


def _fetch_daily_tencent(code: str, *, lookback_days: int) -> pd.DataFrame:
    """Fetch forward-adjusted daily history from Tencent (primary)."""
    symbol = _to_tencent_code(code)
    count = max(int(lookback_days), 30)
    response = requests.get(
        _TENCENT_KLINE_URL,
        params={"param": f"{symbol},day,,,{count},qfq"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("code") not in (0, "0", None):
        message = payload.get("msg") if isinstance(payload, dict) else payload
        raise RuntimeError(f"tencent daily API error for {code}: {message}")
    data = payload.get("data") if isinstance(payload, dict) else None
    stock_data = data.get(symbol) if isinstance(data, dict) else None
    if not isinstance(stock_data, dict):
        raise RuntimeError(f"tencent daily history missing payload for {code}")
    rows = stock_data.get("qfqday") or stock_data.get("day") or []
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"tencent daily history empty for {code}")

    normalized_rows: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) < 6:
            continue
        # Tencent row order: date, open, close, high, low, volume, amount?
        normalized_rows.append(
            {
                "date": row[0],
                "open": row[1],
                "close": row[2],
                "high": row[3],
                "low": row[4],
                "volume": row[5],
            }
        )
    if not normalized_rows:
        raise RuntimeError(f"tencent daily history malformed for {code}")
    df = pd.DataFrame(
        normalized_rows,
        columns=["date", "open", "close", "high", "low", "volume"],
    )
    return _normalize_bars(df.tail(count).copy())


def _fetch_daily_sina(code: str, *, lookback_days: int) -> pd.DataFrame:
    """Fetch unadjusted daily history from Sina K-line API (backup)."""
    symbol = _to_tencent_code(code)
    count = max(int(lookback_days), 30)
    response = requests.get(
        _SINA_KLINE_URL,
        params={"symbol": symbol, "scale": 240, "ma": "no", "datalen": count},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("result", {}).get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"sina daily history empty for {code}")

    rows: list[dict[str, object]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "date": row.get("day") or row.get("date"),
                "open": row.get("open"),
                "close": row.get("close"),
                "high": row.get("high"),
                "low": row.get("low"),
                "volume": row.get("volume"),
            }
        )
    if not rows:
        raise RuntimeError(f"sina daily history malformed for {code}")
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    df = df.sort_values("date")
    return _normalize_bars(df.tail(count).copy())


def fetch_history(code: str, lookback_days: int = 120) -> pd.DataFrame | None:
    """Fetch daily bars for one code, oldest first.

    Tencent first, Sina K-line as backup. Returns None (with a warning
    log) when both sources fail or fewer than 30 bars come back.
    """
    for fetcher, source in ((_fetch_daily_tencent, "tencent"), (_fetch_daily_sina, "sina")):
        try:
            frame = fetcher(str(code).strip().zfill(6), lookback_days=lookback_days)
        except Exception as exc:  # noqa: BLE001 - try the next source.
            logger.warning("history fetch failed for %s via %s: %s", code, source, exc)
            continue
        if frame is None or frame.empty or len(frame) < 30:
            logger.warning(
                "history too short for %s via %s (%s rows)",
                code,
                source,
                0 if frame is None else len(frame),
            )
            continue
        return frame
    logger.warning("history unavailable for %s from all sources", code)
    return None


def _fetch_sina_kline(symbol: str, count: int) -> pd.DataFrame:
    """Fetch daily bars from the Sina K-line API for one prefixed symbol."""
    response = requests.get(
        _SINA_KLINE_URL,
        params={"symbol": symbol, "scale": 240, "ma": "no", "datalen": count},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("result", {}).get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"sina kline empty for {symbol}")
    rows: list[dict[str, object]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "date": row.get("day") or row.get("date"),
                "open": row.get("open"),
                "close": row.get("close"),
                "high": row.get("high"),
                "low": row.get("low"),
                "volume": row.get("volume"),
            }
        )
    if not rows:
        raise RuntimeError(f"sina kline malformed for {symbol}")
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    df = df.sort_values("date")
    return _normalize_bars(df.tail(count).copy())


def fetch_index_bars(code: str, lookback_days: int = 60) -> pd.DataFrame | None:
    """Fetch daily bars for an index (sh000001/sz399001/sz399006/sh000300).

    sh000300 (HS300) uses its dedicated Sina endpoint; the other indices
    use the generic Sina K-line API. Returns None on failure or <30 bars.
    """
    code = str(code).strip().lower()
    count = max(int(lookback_days), 30)
    try:
        if code == "sh000300":
            response = requests.get(
                _HS300_KLINE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
            )
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list) or not rows:
                raise RuntimeError("sina HS300 kline returned empty data")
            frame = pd.DataFrame(rows)
            if frame.empty or "day" not in frame.columns or "close" not in frame.columns:
                raise RuntimeError("sina HS300 kline malformed")
            frame = frame.rename(columns={"day": "date"})
            frame = _normalize_bars(frame.tail(max(count, 60)).copy())
        else:
            frame = _fetch_sina_kline(code, count)
    except Exception as exc:  # noqa: BLE001 - index bars are best-effort.
        logger.warning("index bars fetch failed for %s: %s", code, exc)
        return None
    if frame is None or frame.empty or len(frame) < 30:
        logger.warning(
            "index bars too short for %s (%s rows)", code, 0 if frame is None else len(frame)
        )
        return None
    return frame


def fetch_index_quotes() -> dict:
    """Fetch latest price and change_pct for the four main indices.

    Returns {code: {"price": float, "change_pct": float}}. Returns {}
    on failure; callers fall back to the latest close of the index bars.
    """
    try:
        response = requests.get(
            _INDEX_QUOTE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
        )
        response.raise_for_status()
        out: dict[str, dict[str, float]] = {}
        for line in response.text.splitlines():
            line = line.strip()
            if not line or "=" not in line:
                continue
            left, right = line.split("=", 1)
            code = left.strip().removeprefix("var hq_str_").strip()
            if code not in _INDEX_CODES:
                continue
            fields = right.strip().strip('";').split(",")
            if len(fields) < 4:
                continue
            try:
                price = float(fields[3])
                prev_close = float(fields[2])
            except (TypeError, ValueError):
                continue
            change_pct = (price - prev_close) / prev_close * 100 if prev_close else 0.0
            out[code] = {"price": price, "change_pct": round(change_pct, 2)}
        return out
    except Exception as exc:  # noqa: BLE001 - index quotes are best-effort.
        logger.warning("index quotes fetch failed: %s", exc)
        return {}


def market_breadth(snapshot: pd.DataFrame) -> dict:
    """Count up/down/flat/limit-up/limit-down stocks and total turnover.

    Returns {upCount, downCount, flatCount, limitUp, limitDown, turnoverYi}
    where turnoverYi is total turnover in hundred-million yuan, rounded.
    """
    if snapshot is None or snapshot.empty:
        return {
            "upCount": 0,
            "downCount": 0,
            "flatCount": 0,
            "limitUp": 0,
            "limitDown": 0,
            "turnoverYi": 0,
        }
    change = pd.to_numeric(snapshot["change_pct"], errors="coerce")
    turnover = pd.to_numeric(snapshot["turnover"], errors="coerce").fillna(0).sum()
    return {
        "upCount": int((change > 0).sum()),
        "downCount": int((change < 0).sum()),
        "flatCount": int((change == 0).sum()),
        "limitUp": int((change >= 9.9).sum()),
        "limitDown": int((change <= -9.9).sum()),
        "turnoverYi": int(round(float(turnover) / 1e8)),
    }
