from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
TESTDATA_DIR = BASE_DIR / "tests" / "testdata"


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def get_campaign_sample() -> dict[str, Any]:
    return _read_json(TESTDATA_DIR / "campaign_performance_sample.json")


@lru_cache(maxsize=1)
def get_crm_pipeline_sample() -> dict[str, Any]:
    return _read_json(TESTDATA_DIR / "crm_pipeline_sample.json")


@lru_cache(maxsize=1)
def get_leads_sample() -> list[dict[str, Any]]:
    return _read_json(TESTDATA_DIR / "leads_sample.json")


@lru_cache(maxsize=1)
def get_geo_performance_sample() -> list[dict[str, Any]]:
    payload = _read_json(TESTDATA_DIR / "geo_performance_sample.json")
    return payload.get("rows", [])


@lru_cache(maxsize=1)
def get_seller_list_preview_sample() -> list[dict[str, Any]]:
    payload = _read_json(TESTDATA_DIR / "seller_list_preview_sample.json")
    return payload.get("preview", [])


@lru_cache(maxsize=1)
def get_demo_campaign_state() -> dict[str, dict[str, Any]]:
    campaign_sample = get_campaign_sample()
    state: dict[str, dict[str, Any]] = {}
    platforms = campaign_sample.get("platforms", {})
    for platform_name, campaigns in platforms.items():
        for campaign in campaigns:
            campaign_id = campaign.get("campaign_id")
            if not campaign_id:
                continue
            state[campaign_id] = {
                "campaign_id": campaign_id,
                "platform": platform_name,
                "name": campaign.get("name", campaign_id),
                "status": campaign.get("status", "ACTIVE"),
                "daily_budget": float(campaign.get("daily_budget_usd", 100.0)),
            }
    return state

