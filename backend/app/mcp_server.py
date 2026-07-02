from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from app.config import get_settings
from app.demo_data import (
    get_campaign_sample,
    get_crm_pipeline_sample,
    get_demo_campaign_state,
    get_geo_performance_sample,
    get_leads_sample,
    get_seller_list_preview_sample,
)

mcp = FastMCP("marco-basic-tools")
settings = get_settings()

_DEMO_CAMPAIGNS: dict[str, dict] = get_demo_campaign_state()
_DEMO_MEMORIES: list[dict] = []


def _demo_mode_enabled() -> bool:
    return settings.marco_demo_mode


def _marketing_unavailable_error(next_step: str) -> dict:
    return {
        "ok": False,
        "is_live_data": False,
        "error": "No live integration connected for this prototype instance.",
        "next_step": next_step,
    }


@mcp.tool(description="Get ad campaign performance summary by platform for marketing analysis.")
def get_campaign_performance(platform: str = "google", date_range: str = "last_7_days") -> dict:
    if not _demo_mode_enabled():
        return {
            "ok": False,
            "is_live_data": False,
            "error": "No live ad integration connected for this prototype instance.",
            "next_step": "Enable MARCO_DEMO_MODE=true for sample data, or connect real ad platform integration.",
            "platform": platform,
            "date_range": date_range,
        }

    payload = get_campaign_sample()
    platform_samples = payload.get("platforms", {})

    def _normalize_campaign(item: dict) -> dict:
        return {
            "campaign_id": item.get("campaign_id"),
            "name": item.get("name"),
            "spend": float(item.get("spend_usd", 0.0)),
            "leads": int(item.get("leads", 0)),
            "cpl": float(item.get("cpl_usd", 0.0)),
        }

    google_rows = [_normalize_campaign(item) for item in platform_samples.get("google", [])]
    meta_rows = [_normalize_campaign(item) for item in platform_samples.get("meta", [])]
    sample = {"google": google_rows, "meta": meta_rows}
    selected = sample["google"] + sample["meta"] if platform == "all" else sample.get(platform, sample["google"])
    total_spend = round(sum(c["spend"] for c in selected), 2)
    total_leads = sum(c["leads"] for c in selected)
    blended_cpl = round(total_spend / total_leads, 2) if total_leads else None
    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "platform": platform,
        "date_range": date_range,
        "totals": {"spend": total_spend, "leads": total_leads, "blended_cpl": blended_cpl},
        "campaigns": selected,
    }


@mcp.tool(description="Get CRM pipeline stage counts and estimated value.")
def get_pipeline_summary(crm: str = "resimpli") -> dict:
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for sample CRM data, or connect a live CRM integration."
            ),
            "crm": crm,
        }

    pipeline_payload = get_crm_pipeline_sample()
    stages = [
        {
            "stage": stage.get("stage"),
            "count": int(stage.get("count", 0)),
            "estimated_value": float(stage.get("estimated_value_usd", 0.0)),
        }
        for stage in pipeline_payload.get("stages", [])
    ]
    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "crm": crm,
        "total_leads": sum(s["count"] for s in stages),
        "total_estimated_value": sum(s["estimated_value"] for s in stages),
        "stages": stages,
    }


@mcp.tool(description="Pause an active ad campaign in Google or Meta.")
def pause_campaign(campaign_id: str, platform: str = "google", reason: str = "") -> dict:
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for simulated write actions, or connect live ad integrations."
            ),
            "campaign_id": campaign_id,
            "platform": platform,
        }
    campaign = _DEMO_CAMPAIGNS.get(campaign_id)
    if not campaign:
        return {"ok": False, "error": f"Campaign not found: {campaign_id}", "campaign_id": campaign_id}
    campaign["status"] = "PAUSED"
    return {"ok": True, "campaign_id": campaign_id, "platform": campaign["platform"], "status": "PAUSED", "reason": reason}


@mcp.tool(description="Resume (enable) a paused ad campaign in Google or Meta.")
def resume_campaign(campaign_id: str, platform: str = "google") -> dict:
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for simulated write actions, or connect live ad integrations."
            ),
            "campaign_id": campaign_id,
            "platform": platform,
        }
    campaign = _DEMO_CAMPAIGNS.get(campaign_id)
    if not campaign:
        return {"ok": False, "error": f"Campaign not found: {campaign_id}", "campaign_id": campaign_id}
    campaign["status"] = "ACTIVE"
    return {"ok": True, "campaign_id": campaign_id, "platform": campaign["platform"], "status": "ACTIVE"}


@mcp.tool(description="Adjust daily budget for an ad campaign.")
def adjust_campaign_budget(campaign_id: str, new_daily_budget_usd: float, platform: str = "google") -> dict:
    if new_daily_budget_usd <= 0:
        raise ValueError("new_daily_budget_usd must be > 0")
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for simulated write actions, or connect live ad integrations."
            ),
            "campaign_id": campaign_id,
            "platform": platform,
        }
    campaign = _DEMO_CAMPAIGNS.get(campaign_id)
    if not campaign:
        return {"ok": False, "error": f"Campaign not found: {campaign_id}", "campaign_id": campaign_id}
    old_budget = campaign["daily_budget"]
    campaign["daily_budget"] = round(float(new_daily_budget_usd), 2)
    return {
        "ok": True,
        "campaign_id": campaign_id,
        "platform": campaign["platform"],
        "old_daily_budget_usd": old_budget,
        "new_daily_budget_usd": campaign["daily_budget"],
    }


@mcp.tool(description="Get city/zip/region performance breakdown for ads.")
def get_geo_performance(platform: str = "all", date_range: str = "last_30_days", granularity: str = "city") -> dict:
    if granularity not in {"city", "zip", "region"}:
        raise ValueError("granularity must be one of: city, zip, region")
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for sample geo data, or connect live ad integrations."
            ),
            "platform": platform,
            "date_range": date_range,
        }
    rows = get_geo_performance_sample()
    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "platform": platform,
        "date_range": date_range,
        "granularity": granularity,
        "rows": rows,
    }


@mcp.tool(description="Get lead details from connected CRM.")
def get_lead_detail(lead_id: str, crm: str = "resimpli") -> dict:
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for sample lead data, or connect live CRM integration."
            ),
            "lead_id": lead_id,
            "crm": crm,
        }
    leads = get_leads_sample()
    lead = next((item for item in leads if item.get("lead_id") == lead_id), None)
    if lead is None and leads:
        lead = leads[0]
    if lead is None:
        return {
            "ok": False,
            "is_live_data": False,
            "data_source": "demo_sample",
            "crm": crm,
            "error": "No demo leads found. Populate backend/tests/testdata/leads_sample.json.",
        }

    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "crm": crm,
        "lead": {
            "id": lead.get("lead_id", lead_id),
            "first_name": lead.get("first_name", ""),
            "last_name": lead.get("last_name", ""),
            "phone": lead.get("phone", ""),
            "email": lead.get("email", ""),
            "city": lead.get("city", ""),
            "state": lead.get("state", ""),
            "status": lead.get("status", ""),
            "estimated_value": float(lead.get("estimated_value_usd", 0.0)),
        },
    }


@mcp.tool(description="Push a lead record to CRM (create/update).")
def push_lead_to_crm(first_name: str, last_name: str, crm: str = "resimpli", phone: str = "", email: str = "") -> dict:
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for simulated lead pushes, or connect live CRM integration."
            ),
            "crm": crm,
        }
    lead_id = f"lead-{uuid4().hex[:8]}"
    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "crm": crm,
        "lead_id": lead_id,
        "lead": {"first_name": first_name, "last_name": last_name, "phone": phone, "email": email},
    }


@mcp.tool(description="Generate a motivated seller list based on market filters.")
def generate_seller_list(cities: list[str], state: str = "AZ", max_records: int = 100) -> dict:
    if not cities:
        raise ValueError("cities must contain at least one city")
    safe_max = max(10, min(max_records, 1000))
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for sample seller list generation, or connect live data provider."
            ),
            "cities": cities,
            "state": state,
        }
    sample_preview = get_seller_list_preview_sample()
    sample_count = min(safe_max, 24)
    preview = []
    for row in sample_preview:
        preview.append(
            {
                "owner_name": row.get("owner_name", ""),
                "city": row.get("city", cities[0]),
                "estimated_equity_pct": int(row.get("estimated_equity_pct", 0)),
            }
        )
    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "criteria": {"cities": cities, "state": state, "max_records": safe_max},
        "record_count": sample_count,
        "preview": preview,
    }


@mcp.tool(description="Create an SMS broadcast job for lead list outreach.")
def send_sms_broadcast(list_id: str, message_template: str, schedule_at: str = "") -> dict:
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for simulated SMS jobs, or connect live Twilio integration."
            ),
            "list_id": list_id,
        }
    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "job_id": f"sms-{uuid4().hex[:8]}",
        "status": "scheduled" if schedule_at else "queued",
        "list_id": list_id,
        "message_template": message_template,
        "schedule_at": schedule_at or None,
    }


@mcp.tool(description="Create an email broadcast job for lead list outreach.")
def send_email_broadcast(list_id: str, subject: str, html_body: str, schedule_at: str = "") -> dict:
    if not _demo_mode_enabled():
        return {
            **_marketing_unavailable_error(
                "Enable MARCO_DEMO_MODE=true for simulated email jobs, or connect live SendGrid integration."
            ),
            "list_id": list_id,
        }
    return {
        "ok": True,
        "is_live_data": False,
        "data_source": "demo_sample",
        "job_id": f"email-{uuid4().hex[:8]}",
        "status": "scheduled" if schedule_at else "queued",
        "list_id": list_id,
        "subject": subject,
        "schedule_at": schedule_at or None,
    }


@mcp.tool(description="Store a persistent memory note for agent context.")
def store_memory(content: str, category: str = "context") -> dict:
    entry = {
        "id": f"mem-{uuid4().hex[:8]}",
        "content": content.strip(),
        "category": category,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _DEMO_MEMORIES.append(entry)
    return {"ok": True, "memory": entry, "total_memories": len(_DEMO_MEMORIES)}


@mcp.tool(description="Search stored memory notes by keyword.")
def search_memories(query: str, limit: int = 5) -> dict:
    safe_limit = max(1, min(limit, 20))
    q = query.strip().lower()
    matches = [entry for entry in _DEMO_MEMORIES if q in entry["content"].lower()][:safe_limit]
    return {"ok": True, "query": query, "matches": matches, "count": len(matches)}


@mcp.tool(description="Create an outreach message draft aligned with channel and objective.")
def create_outreach_draft(
    channel: str,
    objective: str,
    audience: str,
    tone: str = "professional",
) -> dict:
    if channel not in {"sms", "email"}:
        raise ValueError("channel must be one of: sms, email")
    objective_clean = objective.strip().rstrip(".")
    audience_clean = audience.strip().rstrip(".")
    subject = f"{objective_clean[:1].upper() + objective_clean[1:]} - quick note for {audience_clean}"

    contains_audience = audience_clean.lower() in objective_clean.lower()
    context_line = objective_clean if contains_audience else f"{objective_clean} for {audience_clean}"

    greeting = "Hi" if tone != "friendly" else "Hey"
    next_step_phrase = "simple next step" if tone == "friendly" else "no-pressure next step"

    body = (
        f"{greeting} {{first_name}},\n\n"
        f"We are reaching out about {context_line}. "
        f"If this is relevant for you, we can share a {next_step_phrase}.\n\n"
        "Reply YES and we will follow up.\n"
    )

    return {
        "channel": channel,
        "tone": tone,
        "subject": subject,
        "message": body,
        "recommended_merge_fields": ["first_name", "address", "city"],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
