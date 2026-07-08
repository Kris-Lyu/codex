from __future__ import annotations


def score_risk_events(date: str, etf_code: str, text_list: list[str]) -> dict[str, object]:
    """Placeholder risk-event scoring interface."""
    return {"date": date, "etf_code": etf_code, "llm_risk_score": 0.5, "llm_crowding_warning_score": 0.5, "risk_summary": "Mock risk score."}

