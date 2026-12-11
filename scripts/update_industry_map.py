#!/usr/bin/env python3
"""Generate the Shenwan Level-1 stock -> industry map for panel screening.

Source: akshare ``sw_index_first_info`` (31 Level-1 industries) plus
``sw_index_third_cons`` per industry code. The map is the authoritative
industry taxonomy for the panel recommendation diversification pass:
one pick per industry, so the runner never has to trust the (often
unavailable) industry column of the live snapshot.

Usage:
    python scripts/update_industry_map.py [--out data/industry_sw.csv]

The write is atomic (temp file + os.replace) and validated before it
replaces the old file. On any failure the script exits non-zero and the
existing map is left untouched, so a failed monthly refresh can never
break the next screening run.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("industry_map")

DEFAULT_OUT = PROJECT_ROOT / "data" / "industry_sw.csv"
MIN_ROWS = 4000
MIN_INDUSTRIES = 25
FETCH_RETRIES = 3
FETCH_RETRY_DELAY_SECONDS = 5.0

# Sanity pins: (code, expected Shenwan Level-1 industry). If any of these
# disagree the source data looks wrong and the update must not land.
SPOT_CHECKS = {
    "601398": "银行",  # 工商银行
    "601668": "建筑装饰",  # 中国建筑
    "002265": "汽车",  # 建设工业（主营汽车零部件，申万归汽车而非国防军工）
    "600570": "计算机",  # 恒生电子
    "600519": "食品饮料",  # 贵州茅台
}


def _normalize_code(raw: object) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) == 6:
        return digits
    return ""


def fetch_industry_map() -> pd.DataFrame:
    """Fetch the full Shenwan Level-1 map via akshare (no token needed)."""
    import akshare as ak

    first = ak.sw_index_first_info()
    if first is None or first.empty:
        raise RuntimeError("sw_index_first_info returned no rows")
    industries = first[["行业代码", "行业名称"]].drop_duplicates()
    logger.info("fetched %d Shenwan Level-1 industries", len(industries))

    frames: list[pd.DataFrame] = []
    for _, row in industries.iterrows():
        industry_code = str(row["行业代码"]).strip()
        industry_name = str(row["行业名称"]).strip()
        if not industry_code or not industry_name:
            continue
        cons = None
        last_error: Exception | None = None
        for attempt in range(1, FETCH_RETRIES + 1):
            try:
                cons = ak.sw_index_third_cons(symbol=industry_code)
                break
            except Exception as exc:  # noqa: BLE001 - Eastmoney pages fail transiently.
                last_error = exc
                logger.warning(
                    "fetch failed for industry %s (%s), attempt %d/%d: %s",
                    industry_name,
                    industry_code,
                    attempt,
                    FETCH_RETRIES,
                    exc,
                )
                time.sleep(FETCH_RETRY_DELAY_SECONDS * attempt)
        if cons is None or cons.empty:
            raise RuntimeError(
                f"no constituents for industry {industry_name} ({industry_code})"
                + (f": {last_error}" if last_error else "")
            )
        keep = pd.DataFrame(
            {
                "code": cons["股票代码"].map(_normalize_code),
                "name": cons["股票简称"].astype(str).str.strip(),
                "industry": industry_name,
                "industry_code": industry_code,
            }
        )
        keep = keep[keep["code"] != ""]
        logger.info("industry %s (%s): %d constituents", industry_name, industry_code, len(keep))
        frames.append(keep)

    if not frames:
        raise RuntimeError("no industry constituents fetched")
    merged = pd.concat(frames, ignore_index=True)
    return merged


def validate(frame: pd.DataFrame) -> list[str]:
    """Return a list of validation problems (empty means the map is good)."""
    problems: list[str] = []
    if len(frame) < MIN_ROWS:
        problems.append(f"only {len(frame)} rows, expected at least {MIN_ROWS}")
    industries = sorted(set(frame["industry"].dropna().astype(str)))
    if len(industries) < MIN_INDUSTRIES:
        problems.append(f"only {len(industries)} industries, expected at least {MIN_INDUSTRIES}")
    dupes = frame["code"][frame["code"].duplicated()].unique().tolist()
    if dupes:
        problems.append(f"{len(dupes)} codes in more than one industry, e.g. {dupes[:5]}")
    by_code = dict(zip(frame["code"], frame["industry"]))
    for code, expected in SPOT_CHECKS.items():
        actual = by_code.get(code)
        if actual != expected:
            problems.append(f"spot check failed: {code} mapped to {actual!r}, expected {expected!r}")
    return problems


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Regenerate the Shenwan Level-1 industry map.")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    out_path = Path(args.out)
    try:
        frame = fetch_industry_map()
    except Exception as exc:  # noqa: BLE001 - update must fail loudly, old file stays.
        logger.error("failed to fetch industry map: %s", exc)
        return 1

    # One code, one industry: keep the first occurrence and report the rest.
    before = len(frame)
    frame = frame.drop_duplicates(subset=["code"], keep="first").sort_values("code")
    if len(frame) != before:
        logger.warning("dropped %d duplicate code rows", before - len(frame))

    problems = validate(frame)
    if problems:
        for problem in problems:
            logger.error("validation failed: %s", problem)
        return 1

    frame["updated_at"] = date.today().isoformat()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=out_path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False)
        os.replace(tmp_name, out_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    logger.info(
        "wrote %s: %d rows, %d industries",
        out_path,
        len(frame),
        frame["industry"].nunique(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
