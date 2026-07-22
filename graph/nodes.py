from datetime import datetime, timezone
import json
import os
import re
from openai import OpenAI
from pydantic import BaseModel
from schemas.output_schema import (
    DailyMetrics,
    WeeklySummary,
    RiskFlag,
    EvidenceItem,
    ClientIntelligenceReport,
    DataPoint,
)
from graph.prompts import (
    FACT_EXTRACTOR_SYSTEM_PROMPT,
    INFERENCE_ENGINE_SYSTEM_PROMPT,
    RISK_FLAGGER_SYSTEM_PROMPT,
)
from graph.state import GraphState, ParsedDay
from risk.keywords import HIGH_RISK_KEYWORDS, MEDIUM_RISK_KEYWORDS

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

CATEGORIES = ["sleep_hours", "steps", "water_litres", "exercise", "nutrition_notes", "symptoms"]

class RiskFlagList(BaseModel):
    risk_flags: list[RiskFlag]

def parse_conversation(state: GraphState) -> dict:
    text = state["raw_conversation"]
    pattern = r"(Day\s+\d+)"
    parts = re.split(pattern, text)
    parsed_days: list[ParsedDay] = []
    for i in range(1, len(parts), 2):
        day_label = parts[i].strip()
        day_text = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if day_text:
            parsed_days.append({"day": day_label, "raw_text": day_text})
    return {"parsed_days": parsed_days}

def _is_malformed(parsed: DailyMetrics) -> bool:
    for field_name in ["sleep_hours", "steps", "water_litres", "exercise", "nutrition_notes", "symptoms"]:
        dp = getattr(parsed, field_name)
        if isinstance(dp.value, str) and dp.value.strip().lower() in VALID_CONFIDENCE_LABELS:
            return True
    return False


def _call_extractor(day, retry_hint: str = "") -> DailyMetrics | None:
    user_prompt = (
        f"Day label: {day['day']}\n\n"
        f"Transcript for this day:\n{day['raw_text']}\n\n"
        "Extract the six categories as instructed. Use the exact day label given "
        "above in every evidence item's 'day' field."
        + retry_hint
    )
    completion = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0.1,
        messages=[
            {"role": "system", "content": FACT_EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=DailyMetrics,
    )
    return completion.choices[0].message.parsed


def extract_daily_facts(state: GraphState) -> dict:
    parsed_days = state["parsed_days"]
    results = []
    for day in parsed_days:
        parsed = _call_extractor(day)
        if parsed is None:
            print(f"WARNING: extraction returned nothing for {day['day']}, skipping.")
            continue
        if _is_malformed(parsed):
            print(f"WARNING: malformed extraction detected for {day['day']}, retrying once.")
            retry_hint = (
                "\n\nIMPORTANT: In your previous attempt, one or more 'value' fields "
                "incorrectly contained a confidence label (like 'confirmed_fact') "
                "instead of the actual extracted text or number. Re-extract carefully: "
                "'value' must be the real data point itself (a quote, number, or short "
                "phrase from the transcript), never the word confirmed_fact, "
                "client_reported, ai_inference, or missing."
            )
            retried = _call_extractor(day, retry_hint=retry_hint)
            if retried is not None:
                parsed = retried
        results.append(parsed)
    return {"daily_metrics": results}


def compute_coverage(state: GraphState) -> dict:
    daily_metrics = state["daily_metrics"]
    coverage = {}
    for category in CATEGORIES:
        available_days = []
        missing_days = []
        for day_metric in daily_metrics:
            data_point = getattr(day_metric, category)
            if data_point.confidence == "missing":
                missing_days.append(day_metric.day)
            else:
                available_days.append(day_metric.day)
        coverage[category] = {
            "available_days": available_days,
            "missing_days": missing_days,
            "coverage_ratio": round(len(available_days) / len(daily_metrics), 2) if daily_metrics else 0.0,
        }
    return {"coverage_summary": coverage}

def infer_weekly_summary(state: GraphState) -> dict:
    daily_metrics = state["daily_metrics"]
    coverage_summary = state["coverage_summary"]

    daily_metrics_json = json.dumps(
        [dm.model_dump() for dm in daily_metrics], indent=2
    )
    coverage_json = json.dumps(coverage_summary, indent=2)

    user_prompt = (
        "Structured daily metrics (already extracted and verified — this is the ONLY "
        "source of truth you may use):\n\n"
        f"{daily_metrics_json}\n\n"
        "Coverage summary (which days have data for which category):\n\n"
        f"{coverage_json}\n\n"
        "Produce the weekly-level judgments as instructed."
    )

    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.3,
        messages=[
            {"role": "system", "content": INFERENCE_ENGINE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=WeeklySummary,
    )
    parsed: WeeklySummary = completion.choices[0].message.parsed
    return {"weekly_summary": parsed}

def _line_containing(raw_text: str, char_idx: int) -> str:
    """Return the full line (trimmed) from raw_text that contains char_idx."""
    cursor = 0
    for line in raw_text.splitlines():
        line_end = cursor + len(line) + 1  # +1 for the newline character
        if cursor <= char_idx < line_end:
            return line.strip()
        cursor = line_end
    # Fallback: return last line if index overshoots (shouldn't happen)
    return raw_text.splitlines()[-1].strip() if raw_text.splitlines() else ""

def _keyword_scan(parsed_days) -> list[RiskFlag]:
    flags = []
    for day in parsed_days:
        text_lower = day["raw_text"].lower()
        for kw in HIGH_RISK_KEYWORDS:
            if kw in text_lower:
                idx = text_lower.find(kw)
                snippet = _line_containing(day["raw_text"], idx)
                flags.append(RiskFlag(
                    day=day["day"],
                    severity="high",
                    description=f"High-risk phrase detected: '{kw}'",
                    trigger_type="keyword_match",
                    evidence=[EvidenceItem(day=day["day"], quote=snippet)],
                ))
        for kw in MEDIUM_RISK_KEYWORDS:
            if kw in text_lower:
                idx = text_lower.find(kw)
                snippet = _line_containing(day["raw_text"], idx)
                flags.append(RiskFlag(
                    day=day["day"],
                    severity="medium",
                    description=f"Medium-risk phrase detected: '{kw}'",
                    trigger_type="keyword_match",
                    evidence=[EvidenceItem(day=day["day"], quote=snippet)],
                ))
    return flags

def flag_risks(state: GraphState) -> dict:
    parsed_days = state["parsed_days"]
    daily_metrics = state["daily_metrics"]
    weekly_summary = state["weekly_summary"]

    keyword_flags = _keyword_scan(parsed_days)

    raw_text_combined = "\n\n".join(f"{d['day']}:\n{d['raw_text']}" for d in parsed_days)
    daily_metrics_json = json.dumps([dm.model_dump() for dm in daily_metrics], indent=2)
    weekly_summary_json = json.dumps(weekly_summary.model_dump(), indent=2)
    keyword_flags_json = json.dumps([f.model_dump() for f in keyword_flags], indent=2)

    user_prompt = (
        f"Raw daily transcripts:\n\n{raw_text_combined}\n\n"
        f"Already-extracted structured daily metrics:\n\n{daily_metrics_json}\n\n"
        f"Weekly summary already produced:\n\n{weekly_summary_json}\n\n"
        f"Risk flags already caught by the keyword scanner (do not repeat these):\n\n{keyword_flags_json}\n\n"
        "Identify any ADDITIONAL risk flags not already caught above."
    )

    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        temperature=0.2,
        messages=[
            {"role": "system", "content": RISK_FLAGGER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=RiskFlagList,
    )
    llm_flags = completion.choices[0].message.parsed.risk_flags

    return {"risk_flags": keyword_flags + llm_flags}

def _enforce_evidence(dp: DataPoint) -> DataPoint:
    if dp.confidence in ("confirmed_fact", "client_reported", "ai_inference") and not dp.evidence:
        return DataPoint(
            value=None,
            confidence="missing",
            evidence=[],
            notes=f"Downgraded to missing: no evidence was provided for this claim (original value: {dp.value!r}).",
        )
    return dp

VALID_CONFIDENCE_LABELS = {"confirmed_fact", "client_reported", "ai_inference", "missing"}

def _sanitize_value(dp: DataPoint) -> DataPoint:
    if isinstance(dp.value, str) and dp.value.strip().lower() in VALID_CONFIDENCE_LABELS:
        return DataPoint(
            value=None,
            confidence="missing",
            evidence=[],
            notes=(
                f"Downgraded to missing: extraction returned a malformed value "
                f"('{dp.value}') that matches a confidence label instead of real "
                f"data. Treated as an extraction failure."
            ),
        )
    return dp

def build_final_report(state: GraphState) -> dict:
    daily_metrics = state["daily_metrics"]
    weekly_summary = state["weekly_summary"]
    risk_flags = state["risk_flags"]

    for dm in daily_metrics:
        for field_name in ["sleep_hours", "steps", "water_litres", "exercise", "nutrition_notes", "symptoms"]:
            setattr(dm, field_name, _enforce_evidence(_sanitize_value(getattr(dm, field_name))))

    for field_name in ["overview", "nutrition_adherence", "exercise_steps_summary",
                        "sleep_summary", "water_intake_summary", "symptoms_stress_summary",
                        "engagement_level", "recommended_next_action"]:
        setattr(weekly_summary, field_name, _enforce_evidence(_sanitize_value(getattr(weekly_summary, field_name))))
    weekly_summary.key_barriers = [_enforce_evidence(_sanitize_value(b)) for b in weekly_summary.key_barriers]
    weekly_summary.pending_actions = [_enforce_evidence(_sanitize_value(a)) for a in weekly_summary.pending_actions]

    report = ClientIntelligenceReport(
        period_label=f"{daily_metrics[0].day} to {daily_metrics[-1].day}" if daily_metrics else "Unknown period",
        daily_metrics=daily_metrics,
        weekly_summary=weekly_summary,
        risk_flags=risk_flags,
        review_status="pending_review",
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
    return {"final_report": report}
