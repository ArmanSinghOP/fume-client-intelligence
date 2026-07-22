from typing import TypedDict, List, Optional, Dict, Any
from schemas.output_schema import DailyMetrics, WeeklySummary, RiskFlag, ClientIntelligenceReport

class ParsedDay(TypedDict):
    day: str
    raw_text: str

class GraphState(TypedDict, total=False):
    raw_conversation: str
    parsed_days: List[ParsedDay]
    daily_metrics: List[DailyMetrics]
    coverage_summary: Dict[str, Any]
    weekly_summary: WeeklySummary
    risk_flags: List[RiskFlag]
    final_report: ClientIntelligenceReport
    human_review_decision: Optional[dict]
