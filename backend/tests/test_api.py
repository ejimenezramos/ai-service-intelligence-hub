"""The numbers below come from the original Streamlit version: they must not change."""

import json
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd
import pytest
import xlwt
from fastapi.testclient import TestClient

from api.main import create_app
from src import ai_engine

DATA = Path(__file__).resolve().parent.parent / "data"
RETAIL = DATA / "sample_incidents_org1.csv"
AI_VARIABLES = [
    "INTELLIGENCE_HUB_GEMINI_API_KEY",
    "GEMINI_API_KEY_2",
    "INTELLIGENCE_HUB_HF_TOKEN",
    "INTELLIGENCE_HUB_HUGGING_FACE_TOKEN",
]
BRIEF = {
    "executive_summary": "Checkout is slow.",
    "key_patterns": ["a"],
    "probable_root_causes": ["b"],
    "backlog_priorities": ["c"],
    "leadership_actions": ["d"],
    "stakeholder_message": "We are on it.",
    "email_suggestions": [
        {"audience": "Business", "recipients": ["x@y.example"], "subject": "S", "body": "B"}
    ],
    "call_suggestions": [{"title": "T", "purpose": "P", "stakeholders": ["x@y.example"]}],
}


@pytest.fixture
def client(monkeypatch):
    for name in AI_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return TestClient(create_app(), raise_server_exceptions=False)


def upload(client, path="overview", content=None, name="sample_incidents_org1.csv"):
    content = RETAIL.read_bytes() if content is None else content
    return client.post(f"/api/incidents/{path}", files={"file": (name, content)})


def insights(client):
    response = upload(client, "insights")
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


@pytest.mark.parametrize(
    ("name", "metrics", "service", "cause", "patterns"),
    [
        ("sample_incidents_org1.csv", (12, 3, 8, 9, 8, 2), "Checkout Platform",
         "Performance or database query bottleneck", [4, 2, 1, 1, 1, 1, 1, 1]),
        ("sample_incidents_org2.xlsx", (12, 4, 10, 11, 9, 5), "Electronic Health Record",
         "Requires further investigation", [4, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("sample_incidents_org3.csv", (12, 4, 9, 11, 10, 2), "Public API Gateway",
         "Requires further investigation", [3, 3, 1, 1, 1, 1, 1, 1]),
    ],
)  # fmt: skip
def test_demo_results_match_the_original_app(client, name, metrics, service, cause, patterns):
    data = upload(client, content=(DATA / name).read_bytes(), name=name).json()
    assert tuple(data["metrics"].values()) == metrics
    assert list(data["metrics"]) == [
        "total", "open_incidents", "critical_high", "reopened", "recurring", "p1_candidates",
    ]  # fmt: skip
    assert data["signal"]["top_service"] == service
    assert data["signal"]["top_root_cause"] == cause
    assert [row["incident_count"] for row in data["patterns"]] == patterns
    assert len(data["preview"]) == len(data["backlog"]) == metrics[0]
    assert all(sum(i["count"] for i in chart) == metrics[0] for chart in data["charts"].values())


def test_pattern_and_backlog_signals(client):
    data = upload(client).json()
    assert [row["pattern_signal"] for row in data["patterns"][:3]] == [
        "Concentrated",
        "Recurring",
        "Monitor",
    ]
    ratios = [row["value_effort_ratio"] for row in data["backlog"]]
    assert ratios == sorted(ratios, reverse=True)
    assert [item["label"] for item in data["charts"]["priority"]] == ["Critical", "High", "Medium"]


def test_demo_files_are_listed_and_downloadable(client):
    demos = client.get("/api/demos").json()
    assert [demo["label"] for demo in demos] == [
        "Retail / E-commerce",
        "Healthcare / Hospital",
        "B2B SaaS Platform",
    ]
    for demo in demos:
        response = client.get(f"/api/demos/{demo['id']}/file")
        assert response.content == (DATA / demo["file"]).read_bytes()
        assert demo["file"] in response.headers["content-disposition"]
    assert client.get("/api/demos/nope/file").status_code == 404


def xls_bytes(df: pd.DataFrame) -> bytes:
    book = xlwt.Workbook()
    sheet = book.add_sheet("incidents")
    for x, column in enumerate(df.columns):
        sheet.write(0, x, column)
        for y, value in enumerate(df[column], start=1):
            sheet.write(y, x, "" if pd.isna(value) else str(value))
    buffer = BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def test_every_accepted_format_gives_the_same_result(client):
    df = pd.read_csv(RETAIL)
    xlsx = BytesIO()
    df.to_excel(xlsx, index=False)
    expected = upload(client).json()["metrics"]
    for content, name in [
        (xlsx.getvalue(), "export.xlsx"),
        (xls_bytes(df), "export.xls"),
        (RETAIL.read_bytes(), "EXPORT.CSV"),
        (RETAIL.read_bytes(), "csv-renamed-by-a-phone.xlsx"),
    ]:
        assert upload(client, content=content, name=name).json()["metrics"] == expected, name


def test_messy_headers_and_values_are_tolerated(client):
    df = pd.read_csv(RETAIL)
    df["reopened_count"] = df["reopened_count"].astype(object)
    df.loc[0, "reopened_count"] = None
    df.loc[1, "service"] = None
    df = df.rename(columns={"incident_id": " Incident ID ", "priority": "Prioritu"})
    response = upload(client, content=df.to_csv(index=False).encode())
    assert response.status_code == 200
    assert response.json()["metrics"]["total"] == 12


@pytest.mark.parametrize(
    ("content", "name", "code"),
    [
        (b"hello", "notes.pdf", "unsupported_format"),
        (b"incident_id,priority\n1,High\n", "a.csv", "missing_columns"),
        (b"", "a.csv", "empty_file"),
        (RETAIL.read_bytes().splitlines()[0], "a.csv", "empty_file"),
        (bytes(range(256)) * 20, "a.xlsx", "unreadable_file"),
        (b"x" * (10 * 1024 * 1024 + 1), "a.csv", "file_too_large"),
    ],
)
def test_file_problems_have_their_own_code(client, content, name, code):
    response = upload(client, content=content, name=name)
    assert response.status_code in {413, 422}
    assert response.json()["error"]["code"] == code


def test_missing_columns_are_named(client):
    error = upload(client, content=b"incident_id,priority\n1,High\n").json()["error"]
    assert error["message"].startswith("Missing required columns: opened_at, state")
    assert "business_impact" in error["columns"]


def test_without_ai_the_built_in_rules_answer(client):
    events = insights(client)
    assert [event.get("stage") for event in events[:-1]] == [
        "gemini",
        "hugging_face",
        "backend_fallback",
    ]
    result = events[-1]["insights"]
    assert result["source"] == "backend_fallback"
    assert result["brief_title"] == "Back Decision Brief"
    assert [f["reason"] for f in result["failures"]] == ["not_configured", "auth_or_permissions"]
    assert [email["subject"] for email in result["emails"]] == [
        "Incident improvement follow-up: Checkout Platform"
    ] * 2
    assert [call["title"] for call in result["calls"]] == [
        "Leadership alignment: Checkout Platform stability actions",
        "Technical review: Checkout Platform recurring incidents",
    ]


def test_gemini_answers_first(client, monkeypatch):
    monkeypatch.setattr(ai_engine, "generate_ai_decision_layer", lambda df: BRIEF)
    *progress, last = insights(client)
    assert [event["stage"] for event in progress] == ["gemini"]
    result = last["insights"]
    assert (result["source"], result["failures"]) == ("gemini", [])
    assert result["brief_title"] == "AI Decision Brief - Gemini"
    assert result["emails"][0]["subject"] == "S"
    assert result["calls"][0]["title"] == "T"


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ai_engine.AIQuotaExceededError("quota"), "quota"),
        (RuntimeError("503 UNAVAILABLE high demand"), "availability"),
        (TimeoutError("The read operation timed out"), "availability"),
        (RuntimeError("403 permission denied"), "auth_or_permissions"),
        (ValueError("AI response could not be parsed as JSON."), "response_parse"),
    ],
)
def test_hugging_face_takes_over_when_gemini_fails(client, monkeypatch, error, reason):
    def fail(_):
        raise error

    monkeypatch.setattr(ai_engine, "generate_ai_decision_layer", fail)
    monkeypatch.setattr(ai_engine, "generate_huggingface_decision_layer", lambda df: BRIEF)
    result = insights(client)[-1]["insights"]
    assert result["source"] == "hugging_face"
    assert result["brief_title"] == "AI Decision Brief - Hugging Face"
    assert result["failures"] == [{"provider": "gemini", "reason": reason}]


def test_an_incomplete_brief_is_not_shown(client, monkeypatch):
    monkeypatch.setattr(ai_engine, "generate_ai_decision_layer", lambda df: {"foo": 1})
    result = insights(client)[-1]["insights"]
    assert result["source"] == "backend_fallback"
    assert result["failures"][0] == {"provider": "gemini", "reason": "response_parse"}


def test_draft_and_calendar_links(client):
    result = insights(client)[-1]["insights"]
    email, call = result["emails"][0], result["calls"][0]
    gmail = parse_qs(urlparse(email["gmail_link"]).query)
    assert gmail["su"] == [email["subject"]]
    assert gmail["body"] == [email["content"]]
    assert "customer-support@northstar-retail.example" in gmail["to"][0]
    assert email["outlook_link"].startswith("https://outlook.live.com/mail/0/deeplink/compose?")
    assert email["mailto_link"].startswith("mailto:")
    assert "+" not in email["mailto_link"].split("?", 1)[1]
    assert call["calendar_link"].startswith("https://calendar.google.com/calendar/render?")
    assert call["outlook_calendar_link"].startswith("https://outlook.office.com/calendar/")
    ics = unquote(call["ics_link"].split(",", 1)[1])
    assert ics.startswith("BEGIN:VCALENDAR\r\n")
    assert "LOCATION:Microsoft Teams" in ics
    assert call["ics_filename"].endswith(".ics")


def test_long_impact_text_is_cut_between_words(client, monkeypatch):
    email = {**BRIEF["email_suggestions"][0], "rationale": "impact " * 60}
    brief = {**BRIEF, "email_suggestions": [email]}
    monkeypatch.setattr(ai_engine, "generate_ai_decision_layer", lambda df: brief)
    summary = insights(client)[-1]["insights"]["emails"][0]["impact_summary"]
    assert len(summary) <= 180
    assert summary.endswith("impact…")


def test_ai_requests_are_limited_per_client(monkeypatch):
    monkeypatch.setenv("AI_REQUESTS_PER_10_MINUTES", "1")
    monkeypatch.setattr(ai_engine, "generate_ai_decision_layer", lambda df: BRIEF)
    client = TestClient(create_app())
    assert upload(client, "insights").status_code == 200
    blocked = upload(client, "insights")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "rate_limited"
    assert int(blocked.headers["Retry-After"]) > 0


def test_analysis_slots_are_always_released(client, monkeypatch):
    def broken(*_):
        raise RuntimeError("boom")

    monkeypatch.setattr("api.insights.generate_all_emails", broken)
    for _ in range(6):  # more than MAX_CONCURRENT_INSIGHTS
        assert insights(client)[-1] == {"event": "error", "code": "internal_error"}


def test_security_headers_and_unexpected_errors(client, monkeypatch):
    response = client.get("/api/health")
    assert response.json() == {"status": "ok"}
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"

    def broken(_):
        raise RuntimeError("secret detail")

    monkeypatch.setattr("api.main.build_overview", broken)
    failure = upload(client)
    assert failure.status_code == 500
    assert "secret detail" not in failure.text


def test_a_new_deployment_shows_at_once(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("page")
    (tmp_path / "assets" / "app-hash.js").write_text("code")
    client = TestClient(create_app(static_dir=str(tmp_path)))
    assert client.get("/").headers["Cache-Control"] == "no-cache"
    assert "immutable" in client.get("/assets/app-hash.js").headers["Cache-Control"]
