"""One OpenAI-compatible LLM call for the panel daily job.

Sends only market numbers and per-stock rule scores, levels and recent
moves. The API key, model name and base URL come from environment
variables only; any failure degrades to None (never raises, never logs
the key or the prompt).
"""

from __future__ import annotations

import json
import logging
import os

import requests

logger = logging.getLogger("panel_llm")

GRADES = ("偏强", "观望", "偏弱")
DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_BASE_URL = "https://api.happykai.cn/v1"
MAX_NOTE_LEN = 60


def _truncate(text: str) -> str:
    return text[:MAX_NOTE_LEN] if len(text) > MAX_NOTE_LEN else text


def _valid_stock_entry(entry: dict) -> dict | None:
    if not isinstance(entry, dict):
        return None
    code = str(entry.get("code", "")).strip()
    level = entry.get("modelLevel")
    summary = entry.get("summary")
    if not code or level not in GRADES or not isinstance(summary, str) or not summary.strip():
        return None
    return {"code": code, "modelLevel": level, "summary": _truncate(summary.strip())}


def call_llm(market: dict, stocks: list[dict], picks: list[dict]) -> dict | None:
    """Call the LLM once; return parsed market/stock judgements or None.

    ``market`` carries index prices/changes and breadth numbers;
    ``stocks`` and ``picks`` carry per-stock rule scores, levels and
    recent moves. Returns::

        {"market": {"stance": ..., "note": ...},
         "stocks": [{"code": ..., "modelLevel": ..., "summary": ...}, ...]}

    or None on any failure (missing key, timeout, HTTP error, bad JSON,
    invalid fields).
    """
    api_key = os.environ.get("LLM_CUSTOM_API_KEY", "")
    if not api_key:
        logger.warning("LLM key not configured, skipping model call")
        return None
    model = os.environ.get("LLM_CUSTOM_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
    base_url = os.environ.get("LLM_CUSTOM_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 800,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "You are a concise stock analyst. Reply with JSON only.",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "instruction": (
                            "Given the market numbers and the stocks below "
                            "(ruleScore 0-100, support/resistance/breakoutBuy/"
                            "target/stopLoss are prices, changePct is the "
                            "recent move in percent), return JSON: "
                            '{"market": {"stance": "偏强/观望/偏弱", '
                            '"note": "one sentence, max 60 chars"}, '
                            '"stocks": [{"code": ..., "modelLevel": '
                            '"偏强/观望/偏弱", "summary": "one sentence, '
                            'max 60 chars"}]}. One entry per stock, same '
                            "order and codes as given."
                        ),
                        "market": market,
                        "stocks": stocks,
                        "picks": picks,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    try:
        response = requests.post(
            url,
            headers={
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content) if isinstance(content, str) else content
    except Exception as exc:  # noqa: BLE001 - any failure degrades to None.
        logger.warning("LLM call failed: %s", exc)
        return None
    try:
        market_out = parsed["market"]
        stance = market_out["stance"]
        note = market_out["note"]
        if stance not in GRADES or not isinstance(note, str) or not note.strip():
            logger.warning("LLM response has invalid market fields")
            return None
        stock_entries = [
            valid for raw in parsed.get("stocks", []) if (valid := _valid_stock_entry(raw)) is not None
        ]
        return {
            "market": {"stance": stance, "note": _truncate(note.strip())},
            "stocks": stock_entries,
        }
    except (KeyError, TypeError, AttributeError) as exc:
        logger.warning("LLM response parse failed: %s", exc)
        return None
