"""Turns an uploaded export into the data the interface shows."""

import logging
from io import BytesIO

import pandas as pd

from src.data_loader import IncidentFileError, calculate_basic_metrics, load_incidents
from src.executive_summary import build_rule_based_summary
from src.incident_analyzer import enrich_incidents, get_pattern_summary

logger = logging.getLogger(__name__)

# The analysis always uses every row; only the tables sent to the browser stop here.
MAX_TABLE_ROWS = 2_000

PREVIEW_COLUMNS = [
    "incident_id",
    "priority",
    "state",
    "service",
    "short_description",
    "opened_by_email",
    "stakeholder_emails",
    "team_emails",
    "recurrence_type",
    "probable_root_cause",
    "estimated_impact",
    "suggested_backlog_priority",
]
BACKLOG_COLUMNS = [
    "incident_id",
    "service",
    "short_description",
    "priority_signal",
    "impact_signal",
    "estimated_effort",
    "value_score",
    "effort_score",
    "value_effort_ratio",
    "suggested_backlog_priority",
    "recommended_action",
]
PRIORITY_ORDER = ["Critical", "High", "Medium", "Low"]


def read_incidents(file_name: str, content: bytes) -> pd.DataFrame:
    """Load and enrich an export, or raise IncidentFileError with a clear code."""
    buffer = BytesIO(content)
    buffer.name = file_name
    try:
        raw = load_incidents(buffer)
    except IncidentFileError:
        raise
    except Exception as error:
        logger.info("Unreadable export | %s", type(error).__name__)
        raise IncidentFileError(
            "unreadable_file", "The file content is not a readable CSV or Excel table."
        ) from error

    if raw.empty:
        raise IncidentFileError("empty_file", "The file has headers but no incidents.")

    try:
        for column in ("priority", "state", "service"):
            raw[column] = raw[column].fillna("Unknown").astype(str).str.strip()
        return enrich_incidents(raw)
    except Exception as error:
        logger.warning("Export could not be scored | %s", type(error).__name__)
        raise IncidentFileError(
            "invalid_values", "Some columns hold values that the scoring rules cannot use."
        ) from error


def priority_badge(priority: object) -> str:
    text = str(priority).lower()
    for label in ("Critical", "High", "Medium"):
        if label.lower() in text:
            return label
    return "Low"


def impact_badge(impact: object) -> str:
    text = str(impact).lower()
    if "high" in text:
        return "High impact"
    if "medium" in text:
        return "Medium impact"
    return "Low impact"


def pattern_signal(count: int) -> str:
    if count >= 4:
        return "Concentrated"
    if count >= 2:
        return "Recurring"
    return "Monitor"


def _records(df: pd.DataFrame, limit: int | None = None) -> list[dict]:
    rows = df if limit is None else df.head(limit)
    # Missing cells become null: NaN is not valid JSON.
    return rows.astype(object).where(rows.notna(), None).to_dict(orient="records")


def _counts(df: pd.DataFrame, column: str) -> list[dict]:
    return [
        {"label": str(label), "count": int(count)}
        for label, count in df[column].value_counts().items()
    ]


def build_overview(enriched: pd.DataFrame) -> dict:
    metrics = calculate_basic_metrics(enriched)
    summary = build_rule_based_summary(enriched)

    patterns = get_pattern_summary(enriched)
    patterns.insert(0, "pattern_signal", patterns["incident_count"].apply(pattern_signal))

    backlog = enriched.sort_values(
        by=["value_effort_ratio", "value_score"], ascending=[False, False]
    ).copy()
    backlog["priority_signal"] = backlog["priority"].apply(priority_badge)
    backlog["impact_signal"] = backlog["estimated_impact"].apply(impact_badge)

    preview_columns = [column for column in PREVIEW_COLUMNS if column in enriched.columns]
    priorities = _counts(enriched, "priority")
    priorities.sort(
        key=lambda item: (
            PRIORITY_ORDER.index(item["label"])
            if item["label"] in PRIORITY_ORDER
            else len(PRIORITY_ORDER)
        )
    )

    return {
        "metrics": {
            **metrics,
            "recurring": summary["recurring_count"],
            "p1_candidates": summary["p1_count"],
        },
        "signal": {
            "main_recommendation": summary["main_recommendation"],
            "top_service": summary["top_service"],
            "top_root_cause": summary["top_root_cause"],
        },
        "table_row_limit": MAX_TABLE_ROWS,
        "preview": _records(enriched[preview_columns], MAX_TABLE_ROWS),
        "patterns": _records(patterns, MAX_TABLE_ROWS),
        "backlog": _records(backlog[BACKLOG_COLUMNS], MAX_TABLE_ROWS),
        "charts": {
            "priority": priorities,
            "service": _counts(enriched, "service"),
            "root_cause": _counts(enriched, "probable_root_cause"),
            "backlog_priority": _counts(enriched, "suggested_backlog_priority"),
        },
    }
