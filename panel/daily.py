"""Daily panel job: watchlist + recommendations + market -> today.json.

Run: ``python -m panel.daily [--date YYYY-MM-DD] [--data-dir data]
[--out-dir out] [--no-llm]``

Order (spec 3.1): trading-day check -> market snapshot -> hard filter
-> 120-day bars for the whole filtered pool (concurrent fetch) ->
5-factor score top 20 -> levels -> pick 3 -> watchlist rule
scores/levels -> one LLM call -> confidence -> today.json -> append
history.jsonl -> backtest scorecard -> save grade state / rule history.

Only a step-2 data failure exits 1; an LLM failure degrades gracefully
and still exits 0. Never writes stale data as today's data.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import calendar as trading_calendar
from . import llm as llm_client

logger = logging.getLogger("panel_daily")

TZ = ZoneInfo("Asia/Shanghai")
GRADES = ("偏强", "观望", "偏弱")
WATCHLIST_LOOKBACK = 100
PICK_LOOKBACK = 120
SCORECARD_LOOKBACK = 250
HS300_LOOKBACK = 260
TRIGGER_WINDOW_DAYS = 20
OUTCOME_WINDOW_DAYS = 20
RETURN_WINDOWS = (5, 10, 20)
MIN_SAMPLE_FOR_VERDICT = 20
# History-fetch pool for screening: the whole hard-filtered pool is
# fetched concurrently (10 workers); serial fetching would take too
# long at ~1-3s per stock, and a snapshot-only pre-rank would silently
# drop momentum leaders the 5-factor score is meant to find.
SCREEN_FETCH_WORKERS = 10
SCREEN_TOP_N = 20


# ---------------------------------------------------------------- helpers

def _round2(value) -> float | None:
    if value is None:
        return None
    try:
        result = round(float(value), 2)
    except (TypeError, ValueError):
        return None
    return result if result == result else None  # drop NaN


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_json(path: Path, payload: dict) -> None:
    _atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _append_dedup_jsonl(path: Path, rows: list[dict], key_fields: tuple[str, ...]) -> None:
    """Append rows to a jsonl file, dropping existing rows with the same key."""
    existing = _read_jsonl(path)
    keys = {tuple(str(r.get(f)) for f in key_fields) for r in existing}
    kept = [
        r for r in existing
        if tuple(str(r.get(f)) for f in key_fields)
        not in {tuple(str(n.get(f)) for f in key_fields) for n in rows}
    ]
    kept.extend(rows)
    _atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))


def _try_calls(func, attempts, label: str):
    """Try calling ``func`` with each (args, kwargs) until one works.

    Lets daily.py stay compatible if a colleague's signature differs
    slightly from the spec. A TypeError inside the function is treated
    the same way (logged), since the fallback keeps the run going.
    """
    last_exc: Exception | None = None
    for index, (args, kwargs) in enumerate(attempts):
        try:
            return func(*args, **kwargs)
        except TypeError as exc:
            last_exc = exc
            if index < len(attempts) - 1:
                logger.warning("%s signature differs, retrying with fewer args", label)
    assert last_exc is not None
    raise last_exc


def _normalise_bars(bars: pd.DataFrame | None) -> pd.DataFrame | None:
    if bars is None or bars.empty:
        return None
    frame = bars.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


def _pick_grade(score: float) -> str:
    """Grade word for a recommendation score (spec 3.2 shows 63 -> 较好)."""
    if score >= 70:
        return "优秀"
    if score >= 60:
        return "较好"
    if score >= 50:
        return "一般"
    return "偏弱"


# ---------------------------------------------------------------- scorecard
# Logic copied from the old repo scripts/backtest_recommendations.py
# (_evaluate_pick / build_summary), re-pointed at panel.calendar and
# panel.market instead of the old repo's calendar/history fetchers.

def _close_on(bars: pd.DataFrame, day: date) -> float | None:
    row = bars[bars["date"] == pd.Timestamp(day)]
    if row.empty:
        return None
    value = row.iloc[0]["close"]
    return float(value) if pd.notna(value) else None


def _evaluate_pick(record: dict, bars: pd.DataFrame, hs300_bars: pd.DataFrame | None, today: date) -> dict:
    rec_date = date.fromisoformat(str(record["date"]))
    pullback = record.get("buy_point_pullback")
    breakout = record.get("buy_point_breakout")
    target = record.get("target")
    stop_loss = record.get("stop_loss")
    result: dict = {
        "date": record["date"],
        "code": record.get("code"),
        "name": record.get("name"),
        "industry": record.get("industry"),
        "score": record.get("score"),
        "ref_price": record.get("ref_price"),
        "buy_point_pullback": pullback,
        "buy_point_breakout": breakout,
        "target": target,
        "stop_loss": stop_loss,
        "status": "open",
        "trigger": None,
        "trigger_type": None,
        "trigger_date": None,
        "trigger_price": None,
        "ret_5d": None,
        "ret_10d": None,
        "ret_20d": None,
        "hs300_ret_5d": None,
        "hs300_ret_10d": None,
        "hs300_ret_20d": None,
        "first_hit": None,
        "first_hit_date": None,
        "evaluated_as_of": today.isoformat(),
    }
    window_days = trading_calendar.trading_days_after(rec_date, TRIGGER_WINDOW_DAYS, today)
    if not window_days:
        result["status"] = "data_gap"
        return result
    bars = bars[bars["date"] >= pd.Timestamp(window_days[0])]
    if bars.empty:
        result["status"] = "data_gap"
        return result

    trigger_date: date | None = None
    trigger_type: str | None = None
    trigger_price: float | None = None
    for _, bar in bars.iterrows():
        bar_date = pd.Timestamp(bar["date"]).date()
        if bar_date not in window_days:
            continue
        low = float(bar["low"])
        close = float(bar["close"])
        pullback_hit = pullback is not None and low <= float(pullback) * 1.01
        breakout_hit = breakout is not None and close >= float(breakout)
        if pullback_hit and breakout_hit:
            if abs(close - float(pullback)) <= abs(close - float(breakout)):
                trigger_type, trigger_price = "pullback", float(pullback)
            else:
                trigger_type, trigger_price = "breakout", float(breakout)
            trigger_date = bar_date
            break
        if pullback_hit:
            trigger_type, trigger_price = "pullback", float(pullback)
            trigger_date = bar_date
            break
        if breakout_hit:
            trigger_type, trigger_price = "breakout", float(breakout)
            trigger_date = bar_date
            break

    if trigger_date is None:
        result["trigger"] = False
        if len(window_days) >= TRIGGER_WINDOW_DAYS:
            result["status"] = "resolved"
        return result

    result["trigger"] = True
    result["trigger_type"] = trigger_type
    result["trigger_date"] = trigger_date.isoformat()
    result["trigger_price"] = trigger_price

    trigger_close = _close_on(bars, trigger_date)
    after_trigger = trading_calendar.trading_days_after(trigger_date, OUTCOME_WINDOW_DAYS, today)
    post = bars[bars["date"] > pd.Timestamp(trigger_date)]
    first_hit: str | None = None
    first_hit_date: str | None = None
    for _, bar in post.iterrows():
        bar_date = pd.Timestamp(bar["date"]).date()
        if bar_date not in after_trigger:
            continue
        hit_target = target is not None and float(bar["high"]) >= float(target)
        hit_stop = stop_loss is not None and float(bar["low"]) <= float(stop_loss)
        if hit_target and hit_stop:
            first_hit, first_hit_date = "both_same_day", bar_date.isoformat()
            break
        if hit_target:
            first_hit, first_hit_date = "target", bar_date.isoformat()
            break
        if hit_stop:
            first_hit, first_hit_date = "stop", bar_date.isoformat()
            break
    result["first_hit"] = first_hit
    result["first_hit_date"] = first_hit_date

    if trigger_close:
        for window in RETURN_WINDOWS:
            if len(after_trigger) >= window:
                close_later = _close_on(bars, after_trigger[window - 1])
                if close_later is not None:
                    result[f"ret_{window}d"] = round(
                        (close_later - trigger_close) / trigger_close * 100, 2
                    )
                if hs300_bars is not None:
                    hs_close = _close_on(hs300_bars, trigger_date)
                    hs_later = _close_on(hs300_bars, after_trigger[window - 1])
                    if hs_close and hs_later:
                        result[f"hs300_ret_{window}d"] = round(
                            (hs_later - hs_close) / hs_close * 100, 2
                        )
    if len(after_trigger) >= OUTCOME_WINDOW_DAYS:
        result["status"] = "resolved"
    return result


def _mean(values: list) -> float | None:
    usable = [v for v in values if v is not None]
    if not usable:
        return None
    return round(sum(usable) / len(usable), 2)


def _build_summary(details: list[dict], today: date) -> dict:
    resolved = [d for d in details if d.get("status") == "resolved"]
    triggered = [d for d in resolved if d.get("trigger") is True]
    summary: dict = {
        "as_of": today.isoformat(),
        "total_picks": len(details),
        "resolved_picks": len(resolved),
        "open_picks": len(details) - len(resolved),
        "triggered": len(triggered),
        "not_triggered": len([d for d in resolved if d.get("trigger") is False]),
        "target_first": len([d for d in triggered if d.get("first_hit") == "target"]),
        "stop_first": len([d for d in triggered if d.get("first_hit") == "stop"]),
        "neither_in_20d": len([d for d in triggered if d.get("first_hit") is None]),
        "avg_ret_5d": _mean([d.get("ret_5d") for d in triggered]),
        "avg_ret_10d": _mean([d.get("ret_10d") for d in triggered]),
        "avg_ret_20d": _mean([d.get("ret_20d") for d in triggered]),
        "hs300_avg_ret_5d": _mean([d.get("hs300_ret_5d") for d in triggered]),
        "hs300_avg_ret_10d": _mean([d.get("hs300_ret_10d") for d in triggered]),
        "hs300_avg_ret_20d": _mean([d.get("hs300_ret_20d") for d in triggered]),
        "by_score_band": {},
    }
    for label, low, high in (("60-69", 60, 69), ("70-79", 70, 79), ("80+", 80, 100)):
        band = [d for d in triggered if isinstance(d.get("score"), (int, float)) and low <= d["score"] <= high]
        wins = [d for d in band if d.get("ret_20d") is not None and d["ret_20d"] > 0]
        measured = [d for d in band if d.get("ret_20d") is not None]
        summary["by_score_band"][label] = {
            "triggered": len(band),
            "measured_20d": len(measured),
            "win_rate_20d": round(len(wins) / len(measured) * 100, 1) if measured else None,
        }
    if summary["avg_ret_20d"] is not None and summary["hs300_avg_ret_20d"] is not None:
        summary["excess_ret_20d"] = round(summary["avg_ret_20d"] - summary["hs300_avg_ret_20d"], 2)
    else:
        summary["excess_ret_20d"] = None
    resolved_20d = [d for d in resolved if d.get("trigger") is True and d.get("ret_20d") is not None]
    summary["sample_sufficient"] = len(resolved_20d) >= MIN_SAMPLE_FOR_VERDICT
    summary["sample_note"] = None if summary["sample_sufficient"] else "样本还少，先别下结论"
    return summary


def _build_scorecard(market, engine, history_rows: list[dict], detail_path: Path, run_date: date) -> dict:
    """Incremental scorecard; returns the panel-format scorecard dict."""
    existing = {
        (str(d.get("date")), str(d.get("code"))): d for d in _read_jsonl(detail_path)
    }
    try:
        hs300_bars = _normalise_bars(market.fetch_index_bars("sh000300", HS300_LOOKBACK))
    except Exception as exc:  # noqa: BLE001 - benchmark is best-effort.
        logger.warning("HS300 history unavailable: %s", exc)
        hs300_bars = None
    if hs300_bars is None:
        logger.warning("HS300 history unavailable, benchmark columns will be empty")

    history_cache: dict[str, pd.DataFrame | None] = {}

    def history_for(code: str) -> pd.DataFrame | None:
        if code not in history_cache:
            try:
                history_cache[code] = _normalise_bars(market.fetch_history(code, SCORECARD_LOOKBACK))
            except Exception as exc:  # noqa: BLE001 - one bad fetch must not kill the job.
                logger.warning("history fetch failed for %s: %s", code, exc)
                history_cache[code] = None
        return history_cache[code]

    details: list[dict] = []
    for record in sorted(history_rows, key=lambda r: (str(r.get("date")), str(r.get("code")))):
        key = (str(record.get("date")), str(record.get("code")))
        previous = existing.get(key)
        if previous and previous.get("status") == "resolved":
            details.append(previous)
            continue
        bars = history_for(str(record.get("code")))
        if bars is None:
            logger.warning("no history for %s, keeping previous row", key)
            if previous:
                details.append(previous)
            continue
        details.append(_evaluate_pick(record, bars, hs300_bars, run_date))

    details.sort(key=lambda d: (str(d.get("date")), str(d.get("code"))))
    _atomic_write(
        detail_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in details),
    )
    summary = _build_summary(details, run_date)
    sample_days = len({str(d.get("date")) for d in details})
    return {
        "total": summary["total_picks"],
        "sampleDays": sample_days,
        "triggered": summary["triggered"],
        "targetFirst": summary["target_first"],
        "stopFirst": summary["stop_first"],
        "return20Count": len(
            [d for d in details if d.get("trigger") is True and d.get("ret_20d") is not None]
        ),
        "avgReturn20": summary["avg_ret_20d"],
        "avgHs300Return20": summary["hs300_avg_ret_20d"],
        "sampleNote": summary["sample_note"],
    }


# ---------------------------------------------------------------- main

def _load_grade_state(path: Path) -> dict:
    try:
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
    except Exception as exc:  # noqa: BLE001 - stale state must never break the run.
        logger.warning("grade state unreadable: %s", exc)
    return {}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Daily panel job.")
    parser.add_argument("--date", default=None, help="YYYY-MM-DD, default today (Asia/Shanghai)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="out")
    parser.add_argument("--no-llm", action="store_true", help="skip the model call")
    args = parser.parse_args(argv)

    try:
        run_date = date.fromisoformat(args.date) if args.date else trading_calendar.today()
    except ValueError:
        logger.error("invalid --date %s, expected YYYY-MM-DD", args.date)
        return 1
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        trading_calendar.load_calendar(data_dir / "trading_calendar.csv")
    except OSError as exc:
        logger.warning("trading calendar unreadable, weekday fallback: %s", exc)

    # 1. Non-trading day: write the skipped marker and stop.
    if not trading_calendar.is_trading_day(run_date):
        _write_json(
            out_dir / "today.json",
            {"dataDate": run_date.isoformat(), "skipped": True, "reason": "not a trading day"},
        )
        logger.info("date=%s skipped: not a trading day", run_date.isoformat())
        return 0

    # market/engine are a colleague's modules; import lazily so the
    # skipped branch above works even before they land.
    try:
        from . import engine, market
    except ImportError as exc:
        logger.error("panel.market/engine import failed: %s", exc)
        return 1

    date_str = run_date.isoformat()

    # 2. Snapshot -> hard filter -> pre-rank pool -> 120-day bars ->
    #    5-factor score top 20 -> levels -> select 3 -> reason tags.
    #    Any data failure here exits 1.
    try:
        snapshot = market.fetch_snapshot()
    except Exception as exc:  # noqa: BLE001 - snapshot failure is fatal.
        logger.error("snapshot fetch failed: %s", exc)
        return 1
    if snapshot is None or getattr(snapshot, "empty", True):
        logger.error("snapshot fetch failed: empty snapshot")
        return 1
    try:
        breadth = market.market_breadth(snapshot) or {}
    except Exception as exc:  # noqa: BLE001 - breadth is best-effort.
        logger.warning("market breadth failed: %s", exc)
        breadth = {}
    try:
        index_quotes = market.fetch_index_quotes() or {}
    except Exception as exc:  # noqa: BLE001 - index quotes are best-effort.
        logger.warning("index quotes failed: %s", exc)
        index_quotes = {}

    try:
        filtered = engine.hard_filter(snapshot)
    except Exception as exc:  # noqa: BLE001 - screening failure is fatal.
        logger.error("screening failed: %s", exc)
        return 1
    if filtered is None or getattr(filtered, "empty", True):
        logger.error("screening failed: no candidates after hard filter")
        return 1
    pool = filtered
    logger.info("screening pool: %d candidates after hard filter", len(pool))
    codes = [str(c).zfill(6) for c in pool["code"]]

    def _fetch_one(code: str):
        try:
            bars = _normalise_bars(market.fetch_history(code, PICK_LOOKBACK))
        except Exception as exc:  # noqa: BLE001 - one bad history must not kill the run.
            logger.warning("history fetch failed for %s: %s", code, exc)
            return code, None
        if bars is None or len(bars) < 61:
            return code, None
        return code, bars

    histories: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=SCREEN_FETCH_WORKERS) as pool_ex:
        for code, bars in pool_ex.map(_fetch_one, codes):
            if bars is not None:
                histories[code] = bars
    logger.info("histories fetched: %d/%d", len(histories), len(codes))
    if not histories:
        logger.error("screening failed: no usable histories in pool")
        return 1
    try:
        scored = engine.score_screening_candidates(pool, histories)
    except Exception as exc:  # noqa: BLE001 - screening failure is fatal.
        logger.error("screening failed: %s", exc)
        return 1
    if scored is None or getattr(scored, "empty", True):
        logger.error("screening failed: no candidates after scoring")
        return 1
    ranked = scored.sort_values("score", ascending=False).head(SCREEN_TOP_N)
    snapshot_by_code = {
        str(row["code"]).zfill(6): row
        for _, row in snapshot.iterrows()
        if "code" in snapshot.columns
    }

    try:
        industry_map = _try_calls(
            engine.load_sw_industry_map,
            [((data_dir / "industry_sw.csv",), {}), ((str(data_dir / "industry_sw.csv"),), {})],
            "load_sw_industry_map",
        ) or {}
    except Exception as exc:  # noqa: BLE001 - industry map is best-effort.
        logger.warning("industry map load failed: %s", exc)
        industry_map = {}

    enriched: list[dict] = []
    for _, row in ranked.iterrows():
        code = str(row["code"]).zfill(6)
        bars = histories.get(code)
        if bars is None or len(bars) < 61:
            logger.warning("insufficient history for %s, skipping", code)
            continue
        try:
            levels = engine.compute_levels(bars)
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not kill the run.
            logger.warning("levels failed for %s: %s", code, exc)
            continue
        if not levels:
            continue
        snap_industry = ""
        snap_row = snapshot_by_code.get(code)
        if snap_row is not None and "industry" in snapshot.columns:
            snap_industry = str(snap_row.get("industry") or "")
        try:
            industry = _try_calls(
                engine.industry_for,
                [((code, industry_map, snap_industry), {}), ((code, industry_map), {})],
                "industry_for",
            ) or snap_industry
        except Exception as exc:  # noqa: BLE001 - industry lookup is best-effort.
            logger.warning("industry lookup failed for %s: %s", code, exc)
            industry = snap_industry
        candidate = {
            "code": code,
            "name": str(row.get("name") or (snap_row.get("name") if snap_row is not None else "") or ""),
            "industry": str(industry or ""),
            "score": float(row["score"]),
            "ref_price": _round2(row.get("price") if "price" in row else None)
            or _round2(bars["close"].iloc[-1]),
            "factor_scores": {
                factor: _round2(row.get(f"factor_{factor}"))
                for factor in ("value", "liquidity", "momentum", "activity", "stability")
                if row.get(f"factor_{factor}") is not None
            },
            # Close series indexed by date, for the correlation de-dup.
            "closes": bars.set_index("date")["close"].astype(float),
        }
        for column in row.index:
            if str(column).startswith("factor_"):
                candidate[str(column)] = row[column]
        candidate["levels"] = levels
        enriched.append(candidate)

    if not enriched:
        logger.error("no candidates with usable history")
        return 1
    try:
        selected = _try_calls(
            engine.select_picks,
            [
                ((enriched, industry_map), {"top_n": 3}),
                ((enriched, industry_map), {}),
            ],
            "select_picks",
        )
    except Exception as exc:  # noqa: BLE001 - fall back to local top-3 by score.
        logger.warning("select_picks failed, falling back to local selection: %s", exc)
        selected = None
    selected_rows: list[dict] = [dict(r) for r in selected] if selected is not None else []
    if len(selected_rows) < 3:
        # Local fallback: top 3 by score, one per industry.
        logger.warning("select_picks returned %d picks, filling locally", len(selected_rows))
        picked_codes = {str(r.get("code")).zfill(6) for r in selected_rows}
        used_industries = {str(r.get("industry") or "") for r in selected_rows if r.get("industry")}
        for cand in sorted(enriched, key=lambda c: c["score"], reverse=True):
            if len(selected_rows) >= 3:
                break
            if cand["code"] in picked_codes:
                continue
            if cand["industry"] and cand["industry"] in used_industries:
                continue
            selected_rows.append({"code": cand["code"]})
            picked_codes.add(cand["code"])
            if cand["industry"]:
                used_industries.add(cand["industry"])
    enriched_by_code = {c["code"]: c for c in enriched}
    selected_rows = [
        r for r in selected_rows if str(r.get("code")).zfill(6) in enriched_by_code
    ][:3]
    if len(selected_rows) < 3:
        logger.error("only %d picks after selection, need 3", len(selected_rows))
        return 1

    picks: list[dict] = []
    factor_weights = getattr(engine, "FACTOR_WEIGHTS", {}) or {}
    for row in selected_rows:
        cand = enriched_by_code[str(row["code"]).zfill(6)]
        levels = cand["levels"]
        pick_view = dict(cand)
        pick_view.pop("levels", None)
        pick_view.pop("closes", None)
        support = _round2(levels.get("support"))
        breakout = _round2(levels.get("buy_point_breakout"))
        ref_price = cand["ref_price"]
        pattern = "突破前高" if ref_price and breakout and ref_price >= breakout else "多因子优选"
        try:
            tags = _try_calls(
                engine.reason_tags,
                [
                    ((pick_view, levels, factor_weights), {"pattern_fallback": pattern}),
                    ((pick_view, levels, factor_weights), {}),
                    ((pick_view, levels), {}),
                ],
                "reason_tags",
            ) or []
        except Exception as exc:  # noqa: BLE001 - tags are best-effort.
            logger.warning("reason_tags failed for %s: %s", cand["code"], exc)
            tags = []
        picks.append(
            {
                "code": cand["code"],
                "name": cand["name"],
                "industry": cand["industry"],
                "score": int(round(cand["score"])),
                "grade": _pick_grade(cand["score"]),
                "reasonTags": [str(t) for t in tags],
                "pattern": pattern,
                "refPrice": ref_price,
                "support": support,
                "breakoutBuy": breakout,
                "target": _round2(levels.get("target")),
                "stopLoss": _round2(levels.get("stop_loss")),
            }
        )

    # 3. Watchlist: rule score + levels per stock.
    watchlist_path = data_dir / "watchlist.txt"
    watchlist: list[str] = []
    try:
        for line in watchlist_path.read_text(encoding="utf-8").splitlines():
            code = line.strip()
            if len(code) == 6 and code.isdigit():
                watchlist.append(code)
    except OSError as exc:
        logger.warning("watchlist unreadable: %s", exc)
    grade_state = _load_grade_state(data_dir / "grade_state.json")
    rule_history_rows = _read_jsonl(out_dir / "rule_history.jsonl")
    history_by_code: dict[str, list[dict]] = {}
    for row in rule_history_rows:
        history_by_code.setdefault(str(row.get("code")), []).append(row)

    stocks: list[dict] = []
    new_grade_state: dict[str, dict] = {}
    for code in watchlist:
        try:
            bars = market.fetch_history(code, WATCHLIST_LOOKBACK)
        except Exception as exc:  # noqa: BLE001 - one bad stock must not kill the run.
            logger.warning("history fetch failed for watchlist %s: %s", code, exc)
            continue
        bars = _normalise_bars(bars)
        if bars is None or len(bars) < 61:
            logger.warning("insufficient history for watchlist %s, skipping", code)
            continue
        try:
            scored_stock = engine.compute_rule_score(bars)
            levels = engine.compute_levels(bars)
        except Exception as exc:  # noqa: BLE001 - one bad stock must not kill the run.
            logger.warning("rule score failed for watchlist %s: %s", code, exc)
            continue
        if not scored_stock or not levels:
            logger.warning("no rule score/levels for watchlist %s, skipping", code)
            continue
        score = int(round(float(scored_stock["score"])))
        prev_entry = grade_state.get(code) or {}
        prev_grade = prev_entry.get("grade") if prev_entry.get("grade") in GRADES else None
        try:
            prev_score = float(prev_entry["score"]) if prev_entry.get("score") is not None else None
        except (TypeError, ValueError):
            prev_score = None
        try:
            grade, _changed = _try_calls(
                engine.grade_for_score,
                [((score, prev_grade, prev_score), {}), ((score, prev_grade), {})],
                "grade_for_score",
            )
        except Exception as exc:  # noqa: BLE001 - grade fallback is plain band.
            logger.warning("grade_for_score failed for %s: %s", code, exc)
            grade = engine.plain_grade(score)
        closes = bars["close"].astype(float)
        if len(closes) >= 2 and float(closes.iloc[-2]):
            change_pct = round((float(closes.iloc[-1]) - float(closes.iloc[-2])) / float(closes.iloc[-2]) * 100, 2)
        else:
            change_pct = None
        snap_row = snapshot_by_code.get(code)
        name = ""
        if snap_row is not None and "name" in snapshot.columns:
            name = str(snap_row.get("name") or "")
        if not name:
            name = code
        if snap_row is not None and "change_pct" in snapshot.columns:
            try:
                change_pct = round(float(snap_row.get("change_pct")), 2)
            except (TypeError, ValueError):
                pass
        today_rule_row = {"date": date_str, "code": code, "score": score, "grade": grade}
        # Drop any row already dated today (e.g. the seed history for the
        # first run) so one date never appears twice in the displayed list.
        rule_history = [
            {"date": str(r.get("date")), "code": str(r.get("code")), "score": r.get("score"), "grade": r.get("grade")}
            for r in history_by_code.get(code, [])
            if str(r.get("date")) != date_str
        ][-10:]
        rule_history.append(today_rule_row)
        stocks.append(
            {
                "code": code,
                "name": name,
                "source": "watchlist",
                "ruleScore": score,
                "ruleLevel": grade,
                "ruleHistory": rule_history,
                "modelLevel": None,
                "confidence": None,
                "summary": None,
                "support": _round2(levels.get("support")),
                "resistance": _round2(levels.get("resistance")),
                "breakoutBuy": _round2(levels.get("buy_point_breakout")),
                "target": _round2(levels.get("target")),
                "stopLoss": _round2(levels.get("stop_loss")),
                "_change_pct": change_pct,
            }
        )
        new_grade_state[code] = {"score": score, "grade": grade, "date": date_str}

    # 4. One LLM call (unless --no-llm); degrade gracefully on failure.
    llm_available = False
    llm_note: str | None = None
    model_by_code: dict[str, dict] = {}
    market_stance: str | None = None
    market_note: str | None = None
    if not args.no_llm:
        market_payload = {
            "date": date_str,
            "indices": index_quotes,
            "breadth": {
                "upCount": breadth.get("upCount"),
                "downCount": breadth.get("downCount"),
                "flatCount": breadth.get("flatCount"),
                "limitUp": breadth.get("limitUp"),
                "limitDown": breadth.get("limitDown"),
                "turnoverYi": breadth.get("turnoverYi"),
            },
        }
        llm_stocks = [
            {
                "code": s["code"],
                "name": s["name"],
                "ruleScore": s["ruleScore"],
                "ruleLevel": s["ruleLevel"],
                "support": s["support"],
                "resistance": s["resistance"],
                "breakoutBuy": s["breakoutBuy"],
                "target": s["target"],
                "stopLoss": s["stopLoss"],
                "changePct": s.pop("_change_pct"),
            }
            for s in stocks
        ]
        llm_picks = [
            {
                "code": p["code"],
                "name": p["name"],
                "score": p["score"],
                "grade": p["grade"],
                "support": p["support"],
                "breakoutBuy": p["breakoutBuy"],
                "target": p["target"],
                "stopLoss": p["stopLoss"],
                "refPrice": p["refPrice"],
            }
            for p in picks
        ]
        llm_result = llm_client.call_llm(market_payload, llm_stocks, llm_picks)
        if llm_result is not None:
            llm_available = True
            market_stance = llm_result["market"]["stance"]
            market_note = llm_result["market"]["note"]
            model_by_code = {entry["code"]: entry for entry in llm_result["stocks"]}
        else:
            llm_available = False
            if os.environ.get("LLM_CUSTOM_API_KEY"):
                llm_note = "LLM call failed; rule-based fields only"
            else:
                llm_note = "LLM key not configured; rule-based fields only"
    else:
        llm_note = "LLM skipped by --no-llm; rule-based fields only"
    for stock in stocks:
        stock.pop("_change_pct", None)

    up_count = int(breadth.get("upCount") or 0)
    down_count = int(breadth.get("downCount") or 0)
    if market_stance is None:
        total_votes = up_count + down_count
        ratio = (up_count / total_votes) if total_votes else 0.5
        market_stance = "偏强" if ratio >= 0.6 else ("偏弱" if ratio <= 0.4 else "观望")
        market_note = f"上涨 {up_count} 只、下跌 {down_count} 只，规则判断市场{market_stance}。"
    for stock in stocks:
        model_entry = model_by_code.get(stock["code"])
        if model_entry is not None:
            stock["modelLevel"] = model_entry["modelLevel"]
            stock["summary"] = model_entry["summary"]
            try:
                dots, _note = engine.confidence(stock["ruleLevel"], model_entry["modelLevel"])
                stock["confidence"] = str(dots).count("●") or None
            except Exception as exc:  # noqa: BLE001 - confidence is best-effort.
                logger.warning("confidence failed for %s: %s", stock["code"], exc)
                stock["confidence"] = None
        else:
            stock["modelLevel"] = None
            stock["confidence"] = None
            stock["summary"] = None

    # 5. Alert levels. {price} stays a placeholder; the panel fills the
    #    live price when the alert fires.
    alert_levels: list[dict] = []
    for pick in picks:
        name = pick["name"]
        alert_levels.append(
            {
                "code": pick["code"],
                "type": "pullback",
                "price": pick["support"],
                "direction": "down",
                "text": f"↓ {name} {{price}}，回到回踩买点 {pick['support']:.2f} 附近。",
            }
        )
        alert_levels.append(
            {
                "code": pick["code"],
                "type": "breakout",
                "price": pick["breakoutBuy"],
                "direction": "up",
                "text": f"↑ {name} {{price}}，涨过突破买点 {pick['breakoutBuy']:.2f}，开始走强。",
            }
        )
    for stock in stocks:
        name = stock["name"]
        alert_levels.append(
            {
                "code": stock["code"],
                "type": "support",
                "price": stock["support"],
                "direction": "down",
                "text": f"⚠ {name} {{price}}，跌破支撑 {stock['support']:.2f}。",
            }
        )
        alert_levels.append(
            {
                "code": stock["code"],
                "type": "stopLoss",
                "price": stock["stopLoss"],
                "direction": "down",
                "text": f"⚠ {name} {{price}}，跌破止损 {stock['stopLoss']:.2f}。",
            }
        )
        alert_levels.append(
            {
                "code": stock["code"],
                "type": "target",
                "price": stock["target"],
                "direction": "up",
                "text": f"↑ {name} {{price}}，到达目标 {stock['target']:.2f}。",
            }
        )

    # 6. today.json (atomic write).
    market_block = {
        "stance": market_stance,
        "note": market_note,
        "upCount": up_count,
        "downCount": down_count,
        "limitUp": int(breadth.get("limitUp") or 0),
        "limitDown": int(breadth.get("limitDown") or 0),
        "turnoverYi": _round2(breadth.get("turnoverYi")),
        "marketSource": "llm" if llm_available else "rules",
    }

    # 7 + 8. Append history, then rebuild the scorecard from it.
    history_path = out_dir / "history.jsonl"
    history_rows = [
        {
            "date": date_str,
            "code": p["code"],
            "name": p["name"],
            "industry": p["industry"],
            "score": p["score"],
            "ref_price": p["refPrice"],
            "buy_point_pullback": p["support"],
            "buy_point_breakout": p["breakoutBuy"],
            "target": p["target"],
            "stop_loss": p["stopLoss"],
        }
        for p in picks
    ]
    _append_dedup_jsonl(history_path, history_rows, ("date", "code"))
    all_history = _read_jsonl(history_path)
    try:
        scorecard = _build_scorecard(
            market, engine, all_history, out_dir / "scorecard_detail.jsonl", run_date
        )
    except Exception as exc:  # noqa: BLE001 - scorecard must not kill the run.
        logger.warning("scorecard build failed, writing minimal scorecard: %s", exc)
        scorecard = {
            "total": len(all_history),
            "sampleDays": len({str(r.get("date")) for r in all_history}),
            "triggered": 0,
            "targetFirst": 0,
            "stopFirst": 0,
            "return20Count": 0,
            "avgReturn20": None,
            "avgHs300Return20": None,
            "sampleNote": "样本还少，先别下结论",
        }
    _write_json(out_dir / "scorecard.json", scorecard)

    today_payload: dict = {
        "dataDate": date_str,
        "generatedAt": datetime.now(TZ).isoformat(timespec="seconds"),
        "market": market_block,
        "stocks": stocks,
        "picks": picks,
        "alertLevels": alert_levels,
        "scorecard": scorecard,
        "llmAvailable": llm_available,
    }
    if not llm_available and llm_note:
        today_payload["llmNote"] = llm_note
    _write_json(out_dir / "today.json", today_payload)

    # 9. Save grade state and append today's rule-history rows.
    merged_state = dict(grade_state)
    merged_state.update(new_grade_state)
    try:
        _write_json(data_dir / "grade_state.json", merged_state)
    except OSError as exc:
        logger.warning("grade state save failed: %s", exc)
    try:
        _append_dedup_jsonl(
            out_dir / "rule_history.jsonl",
            [
                {"date": date_str, "code": s["code"], "score": s["ruleScore"], "grade": s["ruleLevel"]}
                for s in stocks
            ],
            ("date", "code"),
        )
    except OSError as exc:
        logger.warning("rule history append failed: %s", exc)

    # 10. One-line summary.
    logger.info(
        "daily done date=%s picks=%s llm_available=%s",
        date_str,
        ",".join(p["code"] for p in picks),
        llm_available,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
