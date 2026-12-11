"""today.json structure (spec section 3.2).

The fixture below follows the spec's example shape exactly. The same
validator is also run against the real ``out/today.json`` when it
exists, so the daily job's output is checked by the same rules.
"""

import json
import re
from pathlib import Path

import pytest

GRADES = {"偏强", "观望", "偏弱"}
ALERT_TYPES = {"pullback", "breakout", "support"}
DIRECTIONS = {"up", "down"}


def sample_payload():
    return {
        "dataDate": "2026-12-14",
        "generatedAt": "2026-12-14T15:52:10+08:00",
        "market": {
            "stance": "偏弱",
            "note": "全市场下跌家数明显多于上涨家数，量能一般。",
            "upCount": 1012,
            "downCount": 4394,
            "limitUp": 55,
            "limitDown": 12,
            "turnoverYi": 13952,
        },
        "stocks": [
            {
                "code": "002265",
                "name": "建设工业",
                "source": "watchlist",
                "ruleScore": 24,
                "ruleLevel": "偏弱",
                "ruleHistory": [
                    {"date": "2026-12-09", "score": 40, "grade": "观望"},
                    {"date": "2026-12-10", "score": 33, "grade": "偏弱"},
                    {"date": "2026-12-11", "score": 24, "grade": "偏弱"},
                ],
                "modelLevel": "观望",
                "confidence": 2,
                "summary": "短线偏弱，等待企稳信号。",
                "support": 19.30,
                "resistance": 20.14,
                "breakoutBuy": 21.23,
                "target": 23.91,
                "stopLoss": 18.72,
            }
        ],
        "picks": [
            {
                "code": "601668",
                "name": "中国建筑",
                "industry": "建筑",
                "score": 63,
                "grade": "较好",
                "reasonTags": ["走势稳", "放量活跃", "趋势强"],
                "pattern": "多因子优选",
                "refPrice": 4.69,
                "support": 4.50,
                "breakoutBuy": 4.76,
                "target": 5.14,
                "stopLoss": 4.37,
            }
        ],
        "alertLevels": [
            {
                "code": "601668",
                "type": "pullback",
                "price": 4.50,
                "direction": "down",
                "text": "↓ 中国建筑 {price}，回到回踩买点 4.50 附近。",
            },
            {
                "code": "601668",
                "type": "breakout",
                "price": 4.76,
                "direction": "up",
                "text": "↑ 中国建筑 {price}，涨过突破买点 4.76，开始走强。",
            },
            {
                "code": "002265",
                "type": "support",
                "price": 19.30,
                "direction": "down",
                "text": "⚠ 建设工业 {price}，跌破支撑 19.30。",
            },
        ],
        "scorecard": {
            "total": 9,
            "sampleDays": 3,
            "triggered": 0,
            "targetFirst": 0,
            "stopFirst": 0,
            "avgReturn20": None,
            "avgHs300Return20": None,
        },
    }


def validate_today_payload(payload):
    assert isinstance(payload, dict)
    assert set(payload) >= {
        "dataDate",
        "generatedAt",
        "market",
        "stocks",
        "picks",
        "alertLevels",
        "scorecard",
    }
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", payload["dataDate"])
    assert "T" in payload["generatedAt"]
    assert payload["generatedAt"].endswith("+08:00")

    market = payload["market"]
    assert set(market) >= {
        "stance",
        "note",
        "upCount",
        "downCount",
        "limitUp",
        "limitDown",
        "turnoverYi",
    }
    assert market["stance"] in GRADES
    assert isinstance(market["note"], str) and market["note"]

    stocks = payload["stocks"]
    assert isinstance(stocks, list) and stocks
    for stock in stocks:
        assert set(stock) >= {
            "code",
            "name",
            "ruleScore",
            "ruleLevel",
            "support",
            "resistance",
            "breakoutBuy",
            "target",
            "stopLoss",
        }
        assert 0 <= stock["ruleScore"] <= 100
        assert stock["ruleLevel"] in GRADES
        for key in ("support", "resistance", "breakoutBuy", "target", "stopLoss"):
            assert isinstance(stock[key], (int, float)) and stock[key] > 0
        assert stock["stopLoss"] < stock["support"]
        assert stock["target"] > stock["breakoutBuy"]

    picks = payload["picks"]
    assert isinstance(picks, list) and picks
    scores = []
    for pick in picks:
        assert set(pick) >= {
            "code",
            "name",
            "industry",
            "score",
            "reasonTags",
            "support",
            "breakoutBuy",
        }
        assert 0 <= pick["score"] <= 100
        scores.append(pick["score"])
        assert isinstance(pick["reasonTags"], list) and pick["reasonTags"]
        assert all(isinstance(tag, str) and tag for tag in pick["reasonTags"])
        assert pick["support"] > 0 and pick["breakoutBuy"] > 0
    assert scores == sorted(scores, reverse=True)  # ranked best first

    alerts = payload["alertLevels"]
    assert isinstance(alerts, list) and alerts
    known_codes = {s["code"] for s in stocks} | {p["code"] for p in picks}
    for alert in alerts:
        assert set(alert) >= {"code", "type", "price", "direction", "text"}
        assert alert["code"] in known_codes
        assert alert["type"] in ALERT_TYPES
        assert alert["direction"] in DIRECTIONS
        assert isinstance(alert["price"], (int, float)) and alert["price"] > 0
        assert isinstance(alert["text"], str) and alert["text"]

    scorecard = payload["scorecard"]
    assert set(scorecard) >= {
        "total",
        "sampleDays",
        "triggered",
        "targetFirst",
        "stopFirst",
        "avgReturn20",
        "avgHs300Return20",
    }
    assert scorecard["total"] >= 0


def test_sample_payload_shape():
    validate_today_payload(sample_payload())


def test_real_today_json_if_present():
    path = Path(__file__).resolve().parents[1] / "out" / "today.json"
    if not path.exists():
        pytest.skip("out/today.json not generated yet")
    validate_today_payload(json.loads(path.read_text(encoding="utf-8")))
