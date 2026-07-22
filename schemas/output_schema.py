from typing import List, Optional, Literal, Union
# pyrefly: ignore [missing-import]
from pydantic import BaseModel, Field

ConfidenceType = Literal["confirmed_fact", "client_reported", "ai_inference", "missing"]

class EvidenceItem(BaseModel):
    day: str
    quote: str

class DataPoint(BaseModel):
    value: Optional[Union[str, int, float]] = None
    confidence: ConfidenceType
    evidence: List[EvidenceItem] = Field(default_factory=list)
    notes: Optional[str] = None

class DailyMetrics(BaseModel):
    day: str
    sleep_hours: DataPoint
    steps: DataPoint
    water_litres: DataPoint
    exercise: DataPoint
    nutrition_notes: DataPoint
    symptoms: DataPoint

class RiskFlag(BaseModel):
    day: str
    severity: Literal["low", "medium", "high"]
    description: str
    trigger_type: Literal["keyword_match", "llm_inference"]
    evidence: List[EvidenceItem]

class WeeklySummary(BaseModel):
    overview: DataPoint
    nutrition_adherence: DataPoint
    exercise_steps_summary: DataPoint
    sleep_summary: DataPoint
    water_intake_summary: DataPoint
    symptoms_stress_summary: DataPoint
    engagement_level: DataPoint
    key_barriers: List[DataPoint] = Field(default_factory=list)
    pending_actions: List[DataPoint] = Field(default_factory=list)
    recommended_next_action: DataPoint

class ClientIntelligenceReport(BaseModel):
    client_id: Optional[str] = "anonymised_client_01"
    period_label: str
    daily_metrics: List[DailyMetrics]
    weekly_summary: WeeklySummary
    risk_flags: List[RiskFlag] = Field(default_factory=list)
    review_status: Literal["pending_review", "approved", "edited", "rejected"] = "pending_review"
    reviewer_notes: Optional[str] = None
    generated_at: str

# SingleDayMetrics removed — use DailyMetrics directly (they were identical)
SingleDayMetrics = DailyMetrics
