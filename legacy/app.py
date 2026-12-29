import hashlib
import logging
import sys
import time
from pathlib import Path

import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from src.ai_engine import (
    AIQuotaExceededError,
    AlternativeAIError,
    generate_ai_decision_layer,
    generate_huggingface_decision_layer,
)
from src.communication_assistant import generate_all_emails, generate_call_suggestions
from src.data_loader import calculate_basic_metrics, load_incidents
from src.executive_summary import build_fallback_ai_decision, build_rule_based_summary
from src.incident_analyzer import enrich_incidents, get_pattern_summary
from ui import escape_html, load_css, load_template, render_ai_card_grid, render_template

#START
logger = logging.getLogger(__name__)
COMMUNICATION_CACHE_TTL_SECONDS = 60 * 60

AI_SOURCE_GEMINI = "gemini"
AI_SOURCE_HUGGING_FACE = "huggingFace"
AI_SOURCE_BACKEND_FALLBACK = "backendFallback"

AI_MODE_LABELS = {
    AI_SOURCE_GEMINI: "Gemini AI",
    AI_SOURCE_HUGGING_FACE: "Hugging Face AI",
    AI_SOURCE_BACKEND_FALLBACK: "Backend fallback",
}

GEMINI_QUOTA_MESSAGE = (
    "Gemini quota limit reached. We are generating the analysis using an alternative AI provider."
)
GEMINI_ERROR_MESSAGE = (
    "Gemini could not complete the analysis. We are generating the analysis using an alternative AI provider."
)
AI_FALLBACK_MESSAGE = (
    "The available AI providers could not complete the analysis. "
    "Showing basic backend-generated results instead."
)


def clear_communication_cache() -> None:
    st.session_state.pop("communication_emails", None)
    st.session_state.pop("communication_cache_key", None)
    st.session_state.pop("communication_cache_expires_at", None)


def expire_communication_cache() -> None:
    expires_at = st.session_state.get("communication_cache_expires_at")
    if expires_at and time.time() >= expires_at:
        clear_communication_cache()

TEAM_ICON = """
<svg viewBox="0 0 24 24" aria-hidden="true">
  <path d="M16 21v-2a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v2" />
  <circle cx="9.5" cy="7" r="4" />
  <path d="M22 21v-2a4 4 0 0 0-3-3.87" />
  <path d="M16 3.13a4 4 0 0 1 0 7.75" />
</svg>
"""

BACKLOG_ICON = """
<svg viewBox="0 0 24 24" aria-hidden="true">
  <path d="M9 11l3 3L22 4" />
  <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11" />
</svg>
"""

COMMS_ICON = """
<svg viewBox="0 0 24 24" aria-hidden="true">
  <path d="M21 15a4 4 0 0 1-4 4H7l-4 4V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z" />
  <path d="M8 9h8M8 13h5" />
</svg>
"""


CHART_COLORS = ["#215BFF", "#00A6A6", "#8FD14F", "#FFB020", "#FF5A5F", "#6E6EF6", "#7A8BA0"]
PRIORITY_COLORS = {
    "Critical": "#FF5A5F",
    "High": "#FFB020",
    "Medium": "#215BFF",
    "Low": "#8FD14F",
}
BACKLOG_COLORS = ["#215BFF", "#00A6A6", "#8FD14F", "#FFB020", "#6E6EF6", "#FF5A5F"]
DATA_DIR = BACKEND_DIR / "data"
DEMO_DATASETS = [
    {
        "path": DATA_DIR / "sample_incidents_org1.csv",
        "label": "Retail / E-commerce",
        "mime": "text/csv",
    },
    {
        "path": DATA_DIR / "sample_incidents_org2.xlsx",
        "label": "Healthcare / Hospital",
        "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    },
    {
        "path": DATA_DIR / "sample_incidents_org3.csv",
        "label": "B2B SaaS Platform",
        "mime": "text/csv",
    },
]


def polish_chart(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.92)",
        font=dict(color="#334155", family="Inter, Segoe UI, sans-serif", size=12),
        title_font=dict(color="#0F2F4F", size=16),
        margin=dict(l=24, r=24, t=58, b=28),
        legend=dict(bgcolor="rgba(255,255,255,0)", font=dict(size=11)),
        xaxis=dict(gridcolor="#E5EEF7", zerolinecolor="#E5EEF7"),
        yaxis=dict(gridcolor="#E5EEF7", zerolinecolor="#E5EEF7"),
    )
    return fig


def palette(count: int, colors: list[str]) -> list[str]:
    return [colors[index % len(colors)] for index in range(count)]


def render_preview_table(enriched_df):
    preview_columns = [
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
    available_columns = [column for column in preview_columns if column in enriched_df.columns]
    preview_df = enriched_df[available_columns].reset_index(drop=True)
    st.dataframe(preview_df, use_container_width=True, height=300, hide_index=True)


def render_context_nav(links: list[tuple[str, str]]) -> None:
    link_html = "".join([f'<a class="pill" href="{href}">{label}</a>' for label, href in links])
    render_template("context_nav.html", links=link_html)


def render_demo_dataset_downloads() -> None:
    st.markdown(
        """
        <div class="demo-download-card">
          <span class="input-card-eyebrow">Demo files</span>
          <h3>Try it with sample incident exports</h3>
          <p>Download a synthetic CSV or Excel dataset, then upload it in the incident export area.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for dataset in DEMO_DATASETS:
        dataset_path = dataset["path"]
        if not dataset_path.exists():
            st.caption(f"Demo file unavailable: {dataset_path.name}")
            continue

        st.download_button(
            label=f"Download {dataset['label']}",
            data=dataset_path.read_bytes(),
            file_name=dataset_path.name,
            mime=dataset["mime"],
            use_container_width=True,
            key=f"download-{dataset_path.stem}",
        )


def impact_badge(impact: str) -> str:
    impact_lower = str(impact).lower()
    if "high" in impact_lower:
        return "🔥 High impact"
    if "medium" in impact_lower:
        return "⚡ Medium impact"
    return "✅ Low impact"


def priority_badge(priority: str) -> str:
    priority_lower = str(priority).lower()
    if "critical" in priority_lower:
        return "Critical"
    if "high" in priority_lower:
        return "High"
    if "medium" in priority_lower:
        return "Medium"
    return "Low"


def pattern_signal(count: int) -> str:
    if count >= 4:
        return "🔥 Concentrated"
    if count >= 2:
        return "⚡ Recurring"
    return "✅ Monitor"


st.set_page_config(
    page_title="AI Service Intelligence Hub",
    page_icon="🧠",
    layout="wide",
)

load_css()

components.html(
    """
    <script>
      (() => {
        const doc = window.parent.document;
        const storageKey = "aisi-theme";
        const existing = doc.getElementById("aisi-theme-toggle");
        const preferred = window.parent.localStorage.getItem(storageKey) || "light";

        doc.documentElement.dataset.theme = preferred;

        if (existing) {
          existing.dataset.theme = preferred;
          existing.setAttribute("aria-label", preferred === "dark" ? "Switch to light mode" : "Switch to dark mode");
          return;
        }

        const button = doc.createElement("button");
        button.id = "aisi-theme-toggle";
        button.className = "theme-toggle";
        button.type = "button";
        button.dataset.theme = preferred;
        button.setAttribute("aria-label", preferred === "dark" ? "Switch to light mode" : "Switch to dark mode");
        button.innerHTML = "<span class='theme-sun'>☀</span><span class='theme-moon'>☾</span>";
        button.addEventListener("click", () => {
          const next = doc.documentElement.dataset.theme === "dark" ? "light" : "dark";
          doc.documentElement.dataset.theme = next;
          window.parent.localStorage.setItem(storageKey, next);
          button.dataset.theme = next;
          button.setAttribute("aria-label", next === "dark" ? "Switch to light mode" : "Switch to dark mode");
        });
        doc.body.appendChild(button);
      })();
    </script>
    """,
    height=0,
)

render_template("hero.html")


with st.container():
    st.markdown('<div id="upload-section" class="snap-anchor"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title landing-title">1. Input Data</div>',
        unsafe_allow_html=True,
    )
    upload_col, guidance_col = st.columns([0.58, 0.42], gap="large")
    with upload_col:
        st.markdown('<div class="upload-card-heading">Incident export</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="upload-helper-copy">Upload a CSV or Excel export from ServiceNow or another ITSM tool</p>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Incident export file (CSV, XLSX or XLS)",
            type=["csv", "xlsx", "xls"],
            help="On mobile, tap Choose file and select the export from Files or Downloads.",
        )

    with guidance_col:
        render_template("input_guidance_card.html")
        render_demo_dataset_downloads()

    components.html(
        """
        <script>
          (() => {
            const doc = window.parent.document;
            const sectionClasses = {
              "hero-section": "hero-snap-section",
              "upload-section": "landing-panel upload-panel",
              "overview-section": "workflow-section overview-section upload-focus-compact",
              "workspace-section": "workspace-section",
              "ai-analysis-section": "ai-snap-section",
              "communications-section": "communications-section",
              "ai-summary-section": "ai-summary-section"
            };

            const getMainBlock = () =>
              doc.querySelector('.block-container > div[data-testid="stVerticalBlock"]') ||
              doc.querySelector('.block-container [data-testid="stVerticalBlock"]');

            const sectionShellFor = (marker, mainBlock) => {
              if (!marker) return null;
              const directElement = marker.closest('[data-testid="stElementContainer"]') || marker.parentElement;
              if (marker.id === "hero-section") return directElement;

              let node = marker.parentElement;
              while (node && node !== mainBlock) {
                if (node.getAttribute?.("data-testid") === "stVerticalBlock") {
                  return node.closest('[data-testid="stElementContainer"]') || directElement;
                }
                node = node.parentElement;
              }
              return directElement;
            };

            const classifySections = () => {
              const mainBlock = getMainBlock();
              if (!mainBlock) return;

              Object.entries(sectionClasses).forEach(([id, classNames]) => {
                const marker = doc.getElementById(id);
                const shell = sectionShellFor(marker, mainBlock);
                if (!marker || !shell || shell.dataset.aisiSectionId === id) return;
                shell.classList.add(...classNames.split(" "));
                shell.dataset.aisiSectionId = id;
              });
            };

            window.parent.scrollToSection = (id) => {
              const target = doc.getElementById(id);
              if (!target) return;
              target.scrollIntoView({ behavior: "smooth", block: "start" });
            };

            classifySections();
            window.parent.__aisiSimpleNavObserver?.disconnect();
            window.parent.__aisiSimpleNavObserver = new MutationObserver(classifySections);
            window.parent.__aisiSimpleNavObserver.observe(getMainBlock() || doc.body, { childList: true, subtree: true });
          })();
        </script>
        """,
        height=0,
    )

if uploaded_file is None:
    st.stop()

st.markdown('<div id="uploaded-data-anchor"></div>', unsafe_allow_html=True)

try:
    raw_df = load_incidents(uploaded_file)
except Exception as error:
    render_template(
        "ai_status_banner.html",
        status="error",
        message=f"The uploaded file could not be processed. Please check the required columns and file format. Details: {error}",
    )
    st.stop()


file_digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
data_signature = f"{uploaded_file.name}:{uploaded_file.size}:{file_digest}"
if st.session_state.get("data_signature") != data_signature:
    st.session_state["data_signature"] = data_signature
    st.session_state["upload_scroll_nonce"] = st.session_state.get("upload_scroll_nonce", 0) + 1
    clear_communication_cache()
    st.session_state.pop("ai_result", None)
    st.session_state.pop("ai_mode", None)
    st.session_state.pop("ai_source", None)
    st.session_state.pop("ai_banner_status", None)
    st.session_state.pop("ai_banner_message", None)


enriched_df = enrich_incidents(raw_df)
metrics = calculate_basic_metrics(raw_df)
summary = build_rule_based_summary(enriched_df)
patterns_df = get_pattern_summary(enriched_df)

with st.container():
    st.markdown('<div id="overview-section" class="snap-anchor"></div>', unsafe_allow_html=True)
    st.markdown('<div id="overview" class="section-title">2. Operational Overview</div>', unsafe_allow_html=True)

    metric_columns = st.columns(6)
    metric_cards = [
        ("Total incidents", metrics["total"]),
        ("Open / in progress", metrics["open_incidents"]),
        ("Critical / high", metrics["critical_high"]),
        ("Reopened count", metrics["reopened"]),
        ("Recurring issues", summary["recurring_count"]),
        ("P1 candidates", summary["p1_count"]),
    ]

    for column, (label, value) in zip(metric_columns, metric_cards):
        with column:
            render_template("metric_card.html", label=label, value=value)


    preview_col, rule_col = st.columns([0.68, 0.32])
    with preview_col:
        st.markdown('<div id="file-preview" class="section-title compact-title">File Preview</div>', unsafe_allow_html=True)
        render_preview_table(enriched_df)

    with rule_col:
        st.markdown('<div class="section-title compact-title">Initial rule-based signal</div>', unsafe_allow_html=True)
        render_template(
            "overview_signal_card.html",
            main_recommendation=summary["main_recommendation"],
            top_service=summary["top_service"],
            top_root_cause=summary["top_root_cause"],
        )

    upload_scroll_key = f"{data_signature}:{st.session_state.get('upload_scroll_nonce', 0)}"
    components.html(
        f"""
        <script>
          (() => {{
            const key = {upload_scroll_key!r};
            const run = () => {{
              if (window.parent.__aisiUploadSectionScroll === key) return;
              window.parent.__aisiUploadSectionScroll = key;
              window.parent.scrollToSection?.("overview-section");
            }};
            window.parent.requestAnimationFrame(() => {{
              window.parent.requestAnimationFrame(run);
            }});
          }})();
        </script>
        """,
        height=0,
    )

with st.container():
    st.markdown('<div id="workspace-section" class="snap-anchor"></div>', unsafe_allow_html=True)
    st.markdown('<div id="workspace" class="section-title">3. Incident Workspace</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Patterns",
            "Backlog priorities",
            "Visual insights",
            "Leadership support",
        ]
    )


    with tab1:
        render_template(
            "insight_box.html",
            content="""
            Patterns are generated deterministically from service, probable root cause and recurrence signals.
            This keeps the analysis explainable and auditable.
            """,
        )
        styled_patterns_df = patterns_df.copy()
        if "incident_count" in styled_patterns_df.columns:
            styled_patterns_df["pattern_signal"] = styled_patterns_df["incident_count"].apply(pattern_signal)
            styled_patterns_df = styled_patterns_df[
                ["pattern_signal"]
                + [column for column in styled_patterns_df.columns if column != "pattern_signal"]
            ]
        st.dataframe(
            styled_patterns_df,
            use_container_width=True,
            height=360,
            hide_index=True,
            column_config={
                "pattern_signal": st.column_config.TextColumn(
                    "Signal",
                    help="Fast visual indicator based on incident concentration.",
                ),
                "incident_count": st.column_config.NumberColumn("Incidents"),
            },
        )


    with tab2:
        backlog_df = enriched_df.sort_values(
            by=["value_effort_ratio", "value_score"],
            ascending=[False, False],
        ).copy()
        backlog_df["priority_signal"] = backlog_df["priority"].apply(priority_badge)
        backlog_df["impact_signal"] = backlog_df["estimated_impact"].apply(impact_badge)

        st.dataframe(
            backlog_df[
                [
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
            ].reset_index(drop=True),
            use_container_width=True,
            height=440,
            hide_index=True,
            column_config={
                "impact_signal": st.column_config.TextColumn(
                    "Estimated impact",
                    help="Impact badge generated from priority, recurrence and business impact signals.",
                ),
                "priority_signal": st.column_config.TextColumn(
                    "Priority",
                    help="Visual priority signal for quick scanning.",
                ),
                "value_effort_ratio": st.column_config.NumberColumn(
                    "Value / effort",
                    format="%.2f",
                ),
            },
        )


    with tab3:
        st.markdown('<div class="viz-stage">', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="viz-cockpit">
              <div>
                <span class="viz-eyebrow">Operational analytics</span>
                <h3>Incident intelligence cockpit</h3>
                <p>Executive-ready views for priority, services, root-cause concentration and backlog focus.</p>
              </div>
              <div class="viz-stat-row">
                <div><b>{metrics["critical_high"]}</b><span>Critical / high</span></div>
                <div><b>{summary["recurring_count"]}</b><span>Recurring signals</span></div>
                <div><b>{summary["p1_count"]}</b><span>P1 candidates</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            priority_counts = enriched_df["priority"].value_counts().reset_index()
            priority_counts.columns = ["priority", "count"]

            fig = px.bar(
                priority_counts,
                x="priority",
                y="count",
                text="count",
                title="Incidents by priority",
                color="priority",
                color_discrete_map=PRIORITY_COLORS,
                category_orders={"priority": ["Critical", "High", "Medium", "Low"]},
            )
            fig.update_traces(textposition="inside", marker_line_width=0, hovertemplate="%{x}: %{y}<extra></extra>")
            fig.update_layout(showlegend=False)
            fig.update_layout(transition=dict(duration=650, easing="cubic-in-out"))
            polish_chart(fig)
            st.plotly_chart(fig, use_container_width=True)

        with chart_col2:
            service_counts = enriched_df["service"].value_counts().reset_index()
            service_counts.columns = ["service", "count"]

            fig = px.pie(
                service_counts,
                names="service",
                values="count",
                title="Incident volume by service",
                hole=0.58,
                color_discrete_sequence=CHART_COLORS,
            )
            fig.update_traces(
                textinfo="percent",
                marker=dict(line=dict(color="#FFFFFF", width=3)),
                hovertemplate="%{label}: %{value} incidents<extra></extra>",
                pull=[0.035 if index == 0 else 0 for index in range(len(service_counts))],
            )
            fig.update_layout(transition=dict(duration=650, easing="cubic-in-out"))
            polish_chart(fig)
            st.plotly_chart(fig, use_container_width=True)

        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            root_counts = enriched_df["probable_root_cause"].value_counts().reset_index()
            root_counts.columns = ["root_cause", "count"]

            fig = px.bar(
                root_counts,
                x="count",
                y="root_cause",
                orientation="h",
                text="count",
                title="Probable root cause distribution",
            )
            fig.update_traces(
                marker_color=palette(len(root_counts), CHART_COLORS),
                marker_line_width=0,
                textposition="inside",
                hovertemplate="%{y}: %{x}<extra></extra>",
            )
            fig.update_layout(transition=dict(duration=650, easing="cubic-in-out"))
            polish_chart(fig)
            st.plotly_chart(fig, use_container_width=True)

        with chart_col4:
            backlog_counts = enriched_df["suggested_backlog_priority"].value_counts().reset_index()
            backlog_counts.columns = ["backlog_priority", "count"]

            fig = px.bar(
                backlog_counts,
                x="count",
                y="backlog_priority",
                orientation="h",
                text="count",
                title="Suggested backlog priority",
            )
            fig.update_traces(
                marker_color=palette(len(backlog_counts), BACKLOG_COLORS),
                marker_line_width=0,
                textposition="inside",
                hovertemplate="%{y}: %{x}<extra></extra>",
            )
            fig.update_layout(transition=dict(duration=650, easing="cubic-in-out"))
            polish_chart(fig)
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


    with tab4:
        support_col1, support_col2, support_col3 = st.columns(3)

        with support_col1:
            render_template(
                "leadership_card.html",
                title="Team coordination",
                icon=TEAM_ICON,
                content="""
                Identify workload concentration, recurring services and ownership signals
                to guide follow-up conversations with the right teams.
                """,
            )

        with support_col2:
            render_template(
                "leadership_card.html",
                title="Backlog refinement",
                icon=BACKLOG_ICON,
                content="""
                Translate incidents into backlog candidates using impact, effort,
                recurrence and value/effort ratio.
                """,
            )

        with support_col3:
            render_template(
                "leadership_card.html",
                title="Stakeholder communication",
                icon=COMMS_ICON,
                content="""
                Convert technical incidents into business-readable messages,
                priorities and recommended next actions.
                """,
            )


with st.container():
    st.markdown('<div id="ai-analysis-section" class="snap-anchor"></div>', unsafe_allow_html=True)
    st.markdown('<div id="ai-engine" class="section-title">4. AI Analysis</div>', unsafe_allow_html=True)
    ai_action_col, _ = st.columns([0.56, 0.44])
    with ai_action_col:
        st.markdown(
            f'<section class="ai-analysis-panel">{load_template("cta_ai_box.html")}</section>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="ai-button-wrap">', unsafe_allow_html=True)
        generate_ai = st.button("Generate Insights", type="primary", use_container_width=False)
        st.markdown("</div>", unsafe_allow_html=True)
        ai_loading_placeholder = st.empty()


if generate_ai:
    clear_communication_cache()
    st.session_state["ai_request_id"] = st.session_state.get("ai_request_id", 0) + 1
    ai_request_key = f"{data_signature}:{st.session_state['ai_request_id']}"
    ai_source = AI_SOURCE_GEMINI
    ai_mode = AI_MODE_LABELS[ai_source]
    banner_status = None
    banner_message = None
    loading_placeholder = ai_loading_placeholder

    with loading_placeholder.container():
        st.markdown('<div id="ai-loading-anchor"></div>', unsafe_allow_html=True)
        render_template("ai_loading.html")
        components.html(
            f"""
            <script>
                setTimeout(() => {{
                    const key = {ai_request_key!r};
                    if (window.parent.__aisiAiLoadingScroll !== key) {{
                        window.parent.__aisiAiLoadingScroll = key;
                        window.parent.scrollToSection?.("ai-analysis-section");
                    }}
                }}, 250);
            </script>
            """,
            height=0,
        )

    st.session_state.pop("ai_cache", None)
    try:
        logger.info("Starting Gemini analysis for %s.", data_signature)
        ai_result = generate_ai_decision_layer(enriched_df)
        ai_source = AI_SOURCE_GEMINI
        ai_mode = AI_MODE_LABELS[ai_source]
    except AIQuotaExceededError:
        logger.warning("Gemini failed | category=quota | action=trying_hugging_face")
        try:
            ai_result = generate_huggingface_decision_layer(enriched_df)
            ai_source = AI_SOURCE_HUGGING_FACE
            ai_mode = AI_MODE_LABELS[ai_source]
            banner_status = "quota"
            banner_message = GEMINI_QUOTA_MESSAGE
        except AlternativeAIError as hf_error:
            logger.warning(
                "Hugging Face failed after Gemini quota | category=%s | action=using_backend_fallback",
                getattr(hf_error, "category", "unknown"),
            )
            ai_result = build_fallback_ai_decision(enriched_df)
            ai_source = AI_SOURCE_BACKEND_FALLBACK
            ai_mode = AI_MODE_LABELS[ai_source]
            banner_status = "fallback"
            banner_message = AI_FALLBACK_MESSAGE
    except Exception as error:
        logger.warning(
            "Gemini failed | category=non_quota | detail=%s | action=trying_hugging_face",
            str(error)[:500],
        )
        try:
            ai_result = generate_huggingface_decision_layer(enriched_df)
            ai_source = AI_SOURCE_HUGGING_FACE
            ai_mode = AI_MODE_LABELS[ai_source]
            banner_status = "error"
            banner_message = GEMINI_ERROR_MESSAGE
        except AlternativeAIError as hf_error:
            logger.warning(
                "Hugging Face failed after Gemini error | category=%s | action=using_backend_fallback",
                getattr(hf_error, "category", "unknown"),
            )
            ai_result = build_fallback_ai_decision(enriched_df)
            ai_source = AI_SOURCE_BACKEND_FALLBACK
            ai_mode = AI_MODE_LABELS[ai_source]
            banner_status = "fallback"
            banner_message = AI_FALLBACK_MESSAGE
    finally:
        if banner_status == "quota":
            banner_message = GEMINI_QUOTA_MESSAGE
        elif banner_status == "error":
            banner_message = GEMINI_ERROR_MESSAGE
        elif banner_status == "fallback":
            banner_message = AI_FALLBACK_MESSAGE
        loading_placeholder.empty()

    st.session_state["ai_result"] = ai_result
    st.session_state["ai_mode"] = ai_mode
    st.session_state["ai_source"] = ai_source
    st.session_state["ai_banner_status"] = banner_status
    st.session_state["ai_banner_message"] = banner_message


ai_result = st.session_state.get("ai_result")
ai_mode = st.session_state.get("ai_mode")
ai_source = st.session_state.get("ai_source")

if ai_result:
    result_scroll_key = f"{data_signature}:{st.session_state.get('ai_request_id', 'initial')}"
    components.html(
        f"""
        <script>
            setTimeout(() => {{
                const key = {result_scroll_key!r};
                if (window.parent.__aisiAiResultScroll !== key) {{
                    window.parent.__aisiAiResultScroll = key;
                    window.parent.scrollToSection?.("communications-section");
                }}
            }}, 700);
        </script>
        """,
        height=0,
    )

    with st.container():
        st.markdown('<div id="communications-section" class="snap-anchor"></div>', unsafe_allow_html=True)
        if ai_source == AI_SOURCE_BACKEND_FALLBACK:
            decision_brief_label = "Back Decision Brief"
        elif ai_source == AI_SOURCE_HUGGING_FACE:
            decision_brief_label = "AI Decision Brief - Hugging Face"
        else:
            decision_brief_label = "AI Decision Brief - Gemini"

        banner_status = st.session_state.get("ai_banner_status")
        banner_message = st.session_state.get("ai_banner_message")
        banner_html = ""
        if banner_status and banner_message:
            banner_html = (
                load_template("ai_status_banner.html")
                .replace("{{status}}", escape_html(banner_status))
                .replace("{{ status }}", escape_html(banner_status))
                .replace("{{message}}", escape_html(banner_message))
                .replace("{{ message }}", escape_html(banner_message))
            )

        st.markdown(
            f"""
            <div class="ai-status-brief-row">
                <div class="ai-status-brief-banner">{banner_html}</div>
                <a class="pill ai-brief-link" href="#ai-decision-brief">{escape_html(decision_brief_label)}</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">6. Communication Assistant Suggestions</div>', unsafe_allow_html=True)

        expire_communication_cache()
        communication_cache_key = f"{data_signature}:{st.session_state.get('ai_request_id', 0)}:{ai_mode}"
        if st.session_state.get("communication_cache_key") != communication_cache_key:
            st.session_state["communication_emails"] = generate_all_emails(enriched_df, ai_result, ai_mode)
            st.session_state["communication_cache_key"] = communication_cache_key
            st.session_state["communication_cache_expires_at"] = time.time() + COMMUNICATION_CACHE_TTL_SECONDS

        emails = st.session_state.get("communication_emails", [])
        email_cols = st.columns(2)
        for index, email in enumerate(emails):
            with email_cols[index % 2]:
                render_template(
                    "email_card.html",
                    audience=email["audience"],
                    subject=email["subject"],
                    stakeholder_summary=email["stakeholder_summary"],
                    impact_summary=email["impact_summary"],
                    gmail_link=email["gmail_link"].replace("&", "&amp;"),
                    outlook_link=email["outlook_link"].replace("&", "&amp;"),
                    mailto_link=email["mailto_link"].replace("&", "&amp;"),
                )

        calls = generate_call_suggestions(enriched_df, ai_result, ai_mode)
        call_cols = st.columns(2)
        for index, call in enumerate(calls):
            with call_cols[index % 2]:
                render_template(
                    "call_card.html",
                    title=call["title"],
                    stakeholder_summary=call["stakeholder_summary"],
                    purpose=call["purpose"],
                    calendar_link=call["calendar_link"].replace("&", "&amp;"),
                    outlook_calendar_link=call["outlook_calendar_link"].replace("&", "&amp;"),
                    ics_link=call["ics_link"],
                    ics_filename=call["ics_filename"],
                )

        components.html(
            """
            <script>
              (() => {
                const doc = window.parent.document;
                const bindOutlookLinks = () => {
                  doc.querySelectorAll('.outlook-calendar-link').forEach((link) => {
                    if (link.dataset.aisiBound === 'true') return;
                    link.dataset.aisiBound = 'true';
                    link.addEventListener('click', (event) => {
                      event.preventDefault();
                      const outlookWindow = window.parent.open('about:blank', '_blank');
                      const downloadLink = doc.createElement('a');
                      downloadLink.href = link.dataset.icsUrl;
                      downloadLink.download = link.dataset.icsFilename;
                      doc.body.appendChild(downloadLink);
                      downloadLink.click();
                      downloadLink.remove();
                      window.parent.setTimeout(() => {
                        if (outlookWindow && !outlookWindow.closed) {
                          outlookWindow.location.href = link.dataset.outlookUrl;
                        } else {
                          window.parent.location.href = link.dataset.outlookUrl;
                        }
                      }, 450);
                    });
                  });
                };

                bindOutlookLinks();
                window.parent.setTimeout(bindOutlookLinks, 250);
              })();
            </script>
            """,
            height=0,
        )

    with st.container():
        st.markdown(
            '<div id="ai-summary-section" class="snap-anchor"></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div id="ai-decision-brief" class="section-title">7. {decision_brief_label}</div>',
            unsafe_allow_html=True,
        )
        render_template(
            "insight_box.html",
            content=f"""
            <b>Executive summary</b><br>
            {escape_html(ai_result.get("executive_summary", "No executive summary returned."))}
            """,
        )

        render_ai_card_grid(
            [
                ("Key patterns", ai_result.get("key_patterns", [])),
                ("Backlog priorities", ai_result.get("backlog_priorities", [])),
                ("Probable root causes", ai_result.get("probable_root_causes", [])),
                ("Leadership actions", ai_result.get("leadership_actions", [])),
            ]
        )

        render_template(
            "insight_box.html",
            content=f"""
            <b>Stakeholder message</b><br>
            {escape_html(ai_result.get("stakeholder_message", "No stakeholder message returned."))}
            """,
        )
        render_template("footer.html")
