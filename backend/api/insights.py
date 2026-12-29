"""Gemini, then Hugging Face, then the built-in rules, reported step by step."""

import json
import logging
import queue
import threading
from collections.abc import Callable, Iterator

import pandas as pd

from src import ai_engine
from src.communication_assistant import generate_all_emails, generate_call_suggestions
from src.executive_summary import build_fallback_ai_decision

logger = logging.getLogger(__name__)

Notify = Callable[[dict], None]

GEMINI = "gemini"
HUGGING_FACE = "hugging_face"
BACKEND_FALLBACK = "backend_fallback"

MODE_LABELS = {
    GEMINI: "Gemini AI",
    HUGGING_FACE: "Hugging Face AI",
    BACKEND_FALLBACK: "Backend fallback",
}
BRIEF_TITLES = {
    GEMINI: "AI Decision Brief - Gemini",
    HUGGING_FACE: "AI Decision Brief - Hugging Face",
    BACKEND_FALLBACK: "Back Decision Brief",
}
TEXT_KEYS = {
    "executive_summary": "No executive summary returned.",
    "stakeholder_message": "No stakeholder message returned.",
}
LIST_KEYS = ["key_patterns", "backlog_priorities", "probable_root_causes", "leadership_actions"]
HEARTBEAT_SECONDS = 10


def gemini_failure_reason(error: Exception) -> str:
    if isinstance(error, ai_engine.AIQuotaExceededError):
        return "quota"
    if "api key is missing" in str(error).lower():
        return "not_configured"
    if "timeout" in type(error).__name__.lower() or "timed out" in str(error).lower():
        return "availability"
    return ai_engine.classify_gemini_error(error)[0]


def _checked(result: object) -> dict:
    """Both providers can answer valid JSON that is not a decision brief."""
    if not isinstance(result, dict) or not result.get("executive_summary"):
        raise ai_engine.AlternativeAIError("Incomplete brief.", category="response_parse")
    return result


def run_ai_chain(enriched: pd.DataFrame, notify: Notify) -> tuple[dict, str, list[dict]]:
    """Return the decision, its source and what failed on the way."""
    failures: list[dict] = []

    notify({"event": "progress", "stage": GEMINI})
    try:
        return _checked(ai_engine.generate_ai_decision_layer(enriched)), GEMINI, failures
    except Exception as error:
        reason = gemini_failure_reason(error)
        if isinstance(error, ai_engine.AlternativeAIError):
            reason = error.category
        failures.append({"provider": GEMINI, "reason": reason})
        logger.warning("Gemini failed | category=%s | action=trying_hugging_face", reason)

    notify({"event": "progress", "stage": HUGGING_FACE, "reason": failures[-1]["reason"]})
    try:
        decision = _checked(ai_engine.generate_huggingface_decision_layer(enriched))
        return decision, HUGGING_FACE, failures
    except Exception as error:
        reason = getattr(error, "category", "other")
        failures.append({"provider": HUGGING_FACE, "reason": reason})
        logger.warning("Hugging Face failed | category=%s | action=using_backend_fallback", reason)

    notify({"event": "progress", "stage": BACKEND_FALLBACK, "reason": failures[-1]["reason"]})
    return build_fallback_ai_decision(enriched), BACKEND_FALLBACK, failures


def _as_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)] if value else []


def build_insights(enriched: pd.DataFrame, notify: Notify) -> dict:
    decision, source, failures = run_ai_chain(enriched, notify)
    mode = MODE_LABELS[source]
    return {
        "source": source,
        "brief_title": BRIEF_TITLES[source],
        "failures": failures,
        "decision": {
            **{key: str(decision.get(key) or text) for key, text in TEXT_KEYS.items()},
            **{key: _as_list(decision.get(key)) for key in LIST_KEYS},
        },
        "emails": generate_all_emails(enriched, decision, mode),
        "calls": generate_call_suggestions(enriched, decision, mode),
    }


def stream_insights(enriched: pd.DataFrame, on_finish: Callable[[], None]) -> Iterator[str]:
    """One JSON document per line: progress events, then the result or an error."""
    events: queue.Queue[dict | None] = queue.Queue()

    def work() -> None:
        try:
            events.put({"event": "result", "insights": build_insights(enriched, events.put)})
        except Exception as error:
            logger.error("Insights failed | %s", type(error).__name__)
            events.put({"event": "error", "code": "internal_error"})
        finally:
            events.put(None)
            on_finish()

    threading.Thread(target=work, daemon=True).start()

    while True:
        try:
            event = events.get(timeout=HEARTBEAT_SECONDS)
        except queue.Empty:
            event = {"event": "heartbeat"}  # keeps proxies from closing a slow answer
        if event is None:
            return
        yield json.dumps(event, ensure_ascii=False) + "\n"
