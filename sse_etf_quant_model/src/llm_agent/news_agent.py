from __future__ import annotations


def score_news(date: str, etf_code: str, industry: str, news_text_list: list[str]) -> dict[str, object]:
    """Placeholder news scoring interface."""
    return {"date": date, "etf_code": etf_code, "llm_news_sentiment_score": 0.5, "llm_theme_heat_score": 0.5, "summary": "Mock news score."}

