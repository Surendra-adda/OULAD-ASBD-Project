

from pathlib import Path
from typing import Optional
import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# Page setup, theme, and paths
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="OULAD | Learning Analytics",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#17233b; --muted:#5d6a82; --line:#e2e8f2; --brand:#5356d9; --teal:#0f9e91; }
    .stApp {
      background: radial-gradient(ellipse at 5% 0%, rgba(83,86,217,.08), transparent 30%),
                  radial-gradient(ellipse at 95% 5%, rgba(15,158,145,.07), transparent 27%), #f6f8fc;
      color:var(--ink); font-family:'DM Sans',sans-serif;
    }
    [data-testid="stHeader"] { background:rgba(246,248,252,.92); }
    .block-container { padding-top:1.35rem; padding-bottom:3rem; max-width:1500px; }
    h1,h2,h3,h4 { font-family:'Manrope',sans-serif !important; letter-spacing:-.025em; }
    h1 { color:#17233b !important; font-weight:800 !important; }
    h2,h3,h4 { color:#233150 !important; font-weight:750 !important; }
    p, li, label, .stMarkdown, [data-testid="stCaptionContainer"] { color:#26334d; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#17213b,#24345a); }
    [data-testid="stSidebar"] * { color:#f2f5ff; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#d2daf0 !important; }
    /* Dropdown menu values must remain dark on their light popover background. */
    [data-testid="stSidebar"] [role="listbox"], [data-testid="stSidebar"] [role="listbox"] * { color:#1d2942 !important; }
    [data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea { color:#17233b !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] [data-testid="stMultiSelect"] { color:#17233b; }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:15px 18px; box-shadow:0 7px 22px rgba(28,42,75,.04); }
    [data-testid="stMetricLabel"] { color:#68758e !important; font-weight:650; }
    [data-testid="stMetricValue"] { color:#17233b !important; font-weight:800; }
    [data-testid="stTabs"] [role="tablist"] { gap:6px; border-bottom:1px solid var(--line); padding-bottom:7px; }
    [data-testid="stTabs"] button[role="tab"] { background:#fff; border:1px solid #e1e7f1; border-radius:10px; color:#46536c; padding:9px 13px; font-weight:700; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { background:var(--brand); color:#fff; border-color:var(--brand); }
    [data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:12px; color:#26334d; }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color:#1d2942 !important; font-weight:650; }
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] li { color:#26334d !important; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    [data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:6px; box-shadow:0 6px 18px rgba(28,42,75,.035); }
    div.stButton > button, div.stDownloadButton > button { background:var(--brand); color:#fff; border:0; border-radius:10px; font-weight:700; }
    div.stButton > button:hover, div.stDownloadButton > button:hover { background:#4144bd; color:#fff; }
    [data-testid="stAlert"] { border-radius:12px; }
    .hero { border-radius:22px; padding:28px 30px; margin-bottom:20px; background:linear-gradient(118deg,#1b2748,#343e82 57%,#5558d5); color:#fff; box-shadow:0 12px 32px rgba(38,45,99,.15); }
    .hero-kicker { color:#c8d1ff; font-size:11px; font-weight:800; letter-spacing:.16em; text-transform:uppercase; margin-bottom:9px; }
    .hero-title { color:#fff; font-family:'Manrope',sans-serif; font-size:clamp(26px,3vw,39px); line-height:1.15; font-weight:800; letter-spacing:-.035em; }
    .hero-copy { color:#edf0ff; max-width:900px; font-size:15px; line-height:1.65; margin-top:12px; }
    .chip { display:inline-block; margin:14px 7px 0 0; padding:6px 10px; border:1px solid rgba(255,255,255,.25); background:rgba(255,255,255,.11); color:#fff; border-radius:999px; font-size:11px; font-weight:700; }
    .note { color:#68758e; font-size:13px; margin-top:-5px; margin-bottom:15px; }
    .card { height:100%; background:#fff; border:1px solid var(--line); border-radius:15px; padding:17px; box-shadow:0 6px 18px rgba(28,42,75,.03); }
    .card-label { color:#717e96; font-size:11px; font-weight:800; letter-spacing:.09em; text-transform:uppercase; }
    .card-title { color:#233150; font-size:17px; font-weight:800; margin:7px 0 6px; }
    .card-copy { color:#5e6b83; font-size:13px; line-height:1.55; }
    .callout { background:#fff; border-left:4px solid #5356d9; border-radius:8px; padding:12px 15px; color:#26334d; margin:8px 0 14px; }
    .small-muted { color:#68758e; font-size:12px; }
    hr { border-color:var(--line) !important; }
    footer { visibility:hidden; }

    /* ---------- Visual navigation upgrades ---------- */
    .block-container { max-width: 1560px; padding-top: 1rem; }

    .topbar {
      display:flex; align-items:center; justify-content:space-between; gap:16px;
      padding:10px 2px 16px; margin-bottom:4px;
    }
    .brand-wrap { display:flex; align-items:center; gap:12px; }
    .brand-mark {
      width:44px; height:44px; border-radius:13px;
      display:flex; align-items:center; justify-content:center;
      background:linear-gradient(135deg,#5356d9,#0f9e91); color:#fff;
      font-size:22px; font-weight:800;
    }
    .brand-name { font-family:'Manrope',sans-serif; font-size:18px; font-weight:800; color:#17233b; line-height:1.05; }
    .brand-sub { font-size:11px; color:#6d7890; margin-top:4px; }
    .status-pill {
      display:inline-flex; align-items:center; gap:7px; white-space:nowrap;
      padding:7px 11px; border-radius:999px; background:#ecfdf8;
      border:1px solid #c5eee4; color:#087c71; font-size:11px; font-weight:800;
    }
    .status-dot { width:7px; height:7px; border-radius:50%; background:#0f9e91; }

    .hero { position:relative; overflow:hidden; padding:38px 38px; }
    .hero:after {
      content:""; position:absolute; width:320px; height:320px; right:-90px; top:-135px;
      border-radius:50%; background:radial-gradient(circle,rgba(255,255,255,.17),transparent 67%);
    }
    .hero-title { max-width:900px; font-size:clamp(29px,3.4vw,46px); position:relative; z-index:1; }
    .hero-copy { max-width:980px; position:relative; z-index:1; }
    .chip { position:relative; z-index:1; }

    .section-ribbon {
      display:flex; flex-wrap:wrap; gap:8px; margin:16px 0 22px;
    }
    .section-ribbon span {
      background:#fff; border:1px solid #dfe6f1; border-radius:999px;
      padding:7px 11px; font-size:11px; font-weight:750; color:#43516b;
    }

    .research-grid {
      display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
      gap:12px; margin:16px 0 24px;
    }
    .research-stage {
      background:#fff; border:1px solid var(--line); border-radius:15px;
      padding:15px; min-height:122px; position:relative; overflow:hidden;
    }
    .research-stage:before {
      content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:#5356d9;
    }
    .research-stage:nth-child(2):before { background:#0f9e91; }
    .research-stage:nth-child(3):before { background:#d97706; }
    .research-stage:nth-child(4):before { background:#7c3aed; }
    .research-stage .n { font-size:10px; letter-spacing:.12em; font-weight:850; color:#8490a6; text-transform:uppercase; }
    .research-stage .t { margin-top:7px; font-weight:850; color:#1d2a45; font-size:15px; }
    .research-stage .d { margin-top:5px; color:#68758e; font-size:12px; line-height:1.45; }

    .result-strip {
      display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px;
      margin:10px 0 20px;
    }
    .result-tile {
      background:#fff; border:1px solid var(--line); border-radius:14px;
      padding:14px 15px;
    }
    .result-tile .k { color:#7b879d; font-size:10px; font-weight:850; text-transform:uppercase; letter-spacing:.08em; }
    .result-tile .v { color:#17233b; font-size:23px; font-weight:850; margin-top:5px; }
    .result-tile .s { color:#7b879d; font-size:11px; margin-top:3px; }

    .insight-box, .method-box, .limit-box {
      border-radius:13px; padding:15px 17px; margin:12px 0;
      border:1px solid;
    }
    .insight-box { background:#eefbf8; border-color:#c5eee4; }
    .method-box { background:#f1f4ff; border-color:#d9defb; }
    .limit-box { background:#fff8ed; border-color:#f3dfb7; }
    .box-kicker { font-size:10px; font-weight:850; letter-spacing:.10em; text-transform:uppercase; margin-bottom:5px; }
    .insight-box .box-kicker { color:#087c71; }
    .method-box .box-kicker { color:#5356d9; }
    .limit-box .box-kicker { color:#a65d00; }
    .box-copy { font-size:13px; line-height:1.55; color:#33415c; }

    .algo-header {
      display:flex; align-items:flex-start; justify-content:space-between; gap:16px;
      padding:18px 20px; background:#fff; border:1px solid var(--line);
      border-radius:15px; margin:10px 0 15px;
    }
    .algo-header .left { min-width:0; }
    .algo-kicker { color:#5356d9; font-size:10px; font-weight:850; letter-spacing:.12em; text-transform:uppercase; }
    .algo-title { color:#17233b; font-size:21px; font-weight:850; margin-top:4px; }
    .algo-copy { color:#68758e; font-size:12px; line-height:1.5; margin-top:5px; max-width:850px; }
    .algo-badge {
      background:#eef0ff; color:#5356d9; border:1px solid #d9defb;
      border-radius:999px; padding:7px 10px; font-size:10px; font-weight:850; white-space:nowrap;
    }

    [data-testid="stTabs"] [role="tablist"] {
      position:sticky; top:0; z-index:99; background:rgba(246,248,252,.96);
      padding:8px 0 9px; backdrop-filter:blur(8px);
      overflow-x:auto; flex-wrap:nowrap;
    }
    [data-testid="stTabs"] button[role="tab"] {
      white-space:nowrap; min-height:38px;
    }

    [data-testid="stSidebar"] { min-width:275px; max-width:300px; }
    [data-testid="stSidebar"] .stMultiSelect { margin-bottom:8px; }

    .stPlotlyChart, [data-testid="stPlotlyChart"] { overflow:hidden; }

    @media (max-width: 1100px) {
      .research-grid, .result-strip { grid-template-columns:repeat(2,minmax(0,1fr)); }
    }
    @media (max-width: 700px) {
      .research-grid, .result-strip { grid-template-columns:1fr; }
      .topbar { align-items:flex-start; }
      .status-pill { display:none; }
      .hero { padding:26px 22px; }
      .algo-header { flex-direction:column; }
    }
[data-testid="stSidebarCollapsedControl"] button {
      width: 42px !important;
      height: 42px !important;
      border-radius: 12px !important;
      background: #17213b !important;
      border: 1px solid rgba(255,255,255,.18) !important;
      color: #ffffff !important;
      box-shadow: 0 6px 18px rgba(23,33,59,.22) !important;
    }

    [data-testid="stSidebarCollapsedControl"] button:hover {
      background: #5356d9 !important;
    }

    /* When sidebar is open, keep its collapse button easy to find */
    [data-testid="stSidebarCollapseButton"] {
      position: sticky !important;
      top: 8px !important;
      z-index: 10001 !important;
    }


    /* Sidebar is intentionally unused; filters live in the main page */
    [data-testid="stSidebar"] {
      display: none !important;
    }

    [data-testid="stSidebarCollapsedControl"] {
      display: none !important;
    }

    /* Make filter expander prominent and easy to find */
    [data-testid="stExpander"] summary {
      min-height: 46px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


def find_project_root() -> Path:
    """Find the project root whether this file is dashboard/app.py or app.py."""
    here = Path(__file__).resolve().parent
    candidates = [here, *here.parents]
    for candidate in candidates:
        if (candidate / "data" / "processed" / "student_outcomes.csv").exists():
            return candidate
    # Expected placement is project_root/dashboard/app.py. Keep a reasonable fallback.
    return here.parent if here.name.lower() == "dashboard" else here


ROOT = find_project_root()
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
RAW_DIR = ROOT / "data" / "raw"


def find_optional_file(filename: str) -> Optional[Path]:
    """Search common output locations without assuming every optional file exists."""
    candidates = [
        OUTPUT_DIR / filename,
        ROOT / filename,
        DATA_DIR / filename,
        ROOT / "results" / filename,
        ROOT / "output" / filename,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


@st.cache_data(show_spinner=False)
def read_csv(path_string: str) -> pd.DataFrame:
    return pd.read_csv(path_string, low_memory=False)


def read_optional_csv(filename: str) -> Optional[pd.DataFrame]:
    path = find_optional_file(filename)
    if path is None:
        return None
    try:
        return read_csv(str(path))
    except Exception as exc:  # graceful if an optional analysis export is malformed
        st.warning(f"Could not read optional file `{path.name}`: {exc}")
        return None


@st.cache_data(show_spinner=False)
def load_required_data(outcomes_path: str, activity_path: str):
    return read_csv(outcomes_path), read_csv(activity_path)


# -----------------------------------------------------------------------------
# Small helpers used by all sections
# -----------------------------------------------------------------------------
OUTCOME_ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]


def format_pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%" if pd.notna(value) else "N/A"


def normalize_metric_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Normalize model metrics to percentage values and consistent column names."""
    fallback = pd.DataFrame([
        {"Model": "Majority baseline", "Accuracy": 52.2021, "Precision": 52.2021, "Recall": 100.0, "F1-score": 68.5958},
        {"Model": "Decision Tree", "Accuracy": 82.2636, "Precision": 79.3204, "Recall": 89.3067, "F1-score": 84.0178},
        {"Model": "Logistic Regression", "Accuracy": 78.2349, "Precision": 83.7306, "Recall": 72.3676, "F1-score": 77.6355},
    ])
    if df is None or df.empty or "model" not in [str(c).lower() for c in df.columns]:
        return fallback
    low_map = {str(c).lower(): c for c in df.columns}
    model_col = low_map.get("model")
    metric_aliases = {
        "Accuracy": ["accuracy"],
        "Precision": ["precision"],
        "Recall": ["recall"],
        "F1-score": ["f1_score", "f1-score", "f1"],
    }
    result = pd.DataFrame({"Model": df[model_col].astype(str)})
    for display, aliases in metric_aliases.items():
        source_col = next((low_map[a] for a in aliases if a in low_map), None)
        if source_col is None:
            result[display] = fallback.set_index("Model").reindex(result["Model"])[display].to_numpy()
        else:
            values = pd.to_numeric(df[source_col], errors="coerce")
            # The project export stores metric values between 0 and 1; also tolerate percentages.
            if values.dropna().empty:
                result[display] = float("nan")
            elif values.dropna().max() <= 1.00001:
                result[display] = values * 100
            else:
                result[display] = values
    return result


def make_reference_rules() -> pd.DataFrame:
    """Reported shortlist from the project's saved report; used only if no rule CSV exists."""
    return pd.DataFrame([
        {"Antecedent": "folder, quiz, url", "Outcome": "Pass", "Support": 4.9199, "Confidence": 74.8568, "Lift": 1.7704},
        {"Antecedent": "folder, page, url", "Outcome": "Pass", "Support": 4.8173, "Confidence": 74.8538, "Lift": 1.7704},
        {"Antecedent": "folder, quiz", "Outcome": "Pass", "Support": 4.9473, "Confidence": 74.8447, "Lift": 1.7702},
        {"Antecedent": "folder", "Outcome": "Pass", "Support": 4.9507, "Confidence": 74.8190, "Lift": 1.7696},
        {"Antecedent": "dataplus, url", "Outcome": "Pass", "Support": 6.5485, "Confidence": 70.9414, "Lift": 1.6778},
        {"Antecedent": "dataplus", "Outcome": "Pass", "Support": 6.5725, "Confidence": 70.8856, "Lift": 1.6765},
        {"Antecedent": "glossary, questionnaire, quiz, url", "Outcome": "Pass", "Support": 2.0357, "Confidence": 65.6009, "Lift": 1.5515},
        {"Antecedent": "glossary, questionnaire, url", "Outcome": "Pass", "Support": 2.0357, "Confidence": 65.3846, "Lift": 1.5464},
        {"Antecedent": "forumng, glossary, questionnaire, quiz", "Outcome": "Pass", "Support": 2.1692, "Confidence": 65.3608, "Lift": 1.5459},
        {"Antecedent": "glossary, questionnaire, quiz", "Outcome": "Pass", "Support": 2.2205, "Confidence": 65.3575, "Lift": 1.5458},
        {"Antecedent": "externalquiz", "Outcome": "Withdrawn", "Support": 4.3246, "Confidence": 25.8910, "Lift": 1.0557},
    ])


def normalize_rule_table(df: Optional[pd.DataFrame]) -> tuple[pd.DataFrame, bool]:
    """Convert a saved rule CSV to a common display table. Return table + is_reference."""
    if df is None or df.empty:
        return make_reference_rules(), True
    lower = {str(c).lower().strip(): c for c in df.columns}

    def first(*names):
        for name in names:
            if name.lower() in lower:
                return lower[name.lower()]
        return None

    antecedent_col = first("antecedents_text", "antecedent", "antecedents", "lhs", "items")
    consequent_col = first("consequent_text", "consequent", "consequents", "rhs", "outcome")
    support_col = first("support")
    confidence_col = first("confidence")
    lift_col = first("lift")
    if not all([antecedent_col, consequent_col, support_col, confidence_col, lift_col]):
        return make_reference_rules(), True

    result = pd.DataFrame()
    result["Antecedent"] = df[antecedent_col].astype(str)
    result["Outcome"] = df[consequent_col].astype(str)
    # Clean typical exported forms: outcome=Pass, frozenset({'folder', ...}), etc.
    result["Outcome"] = result["Outcome"].str.replace("outcome=", "", regex=False)
    result["Outcome"] = result["Outcome"].str.replace("final_result=", "", regex=False)
    result["Antecedent"] = result["Antecedent"].str.replace("frozenset(", "", regex=False).str.replace(")", "", regex=False)
    for col, source in [("Support", support_col), ("Confidence", confidence_col), ("Lift", lift_col)]:
        result[col] = pd.to_numeric(df[source], errors="coerce")
        # mlxtend output typically uses decimal proportions. Convert support/confidence to %.
        if col in {"Support", "Confidence"} and result[col].dropna().max() <= 1.00001:
            result[col] = result[col] * 100
    result = result.dropna(subset=["Support", "Confidence", "Lift"])
    result["Outcome"] = result["Outcome"].str.replace("frozenset(", "", regex=False).str.replace(")", "", regex=False)
    result["Outcome"] = result["Outcome"].str.replace(r"[{}'\"]", "", regex=True).str.strip()
    result["Antecedent"] = result["Antecedent"].str.replace(r"[{}'\"]", "", regex=True).str.strip()
    return result.sort_values("Lift", ascending=False), False


def student_course_keys(df: pd.DataFrame) -> list[str]:
    return [c for c in ["code_module", "code_presentation", "id_student"] if c in df.columns]


def make_dynamic_activity_patterns(activity_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate outcome-specific activity prevalence lift from the currently filtered data."""
    key_cols = student_course_keys(activity_df)
    required = set(key_cols + ["final_result", "activity_type"])
    if not key_cols or not required.issubset(activity_df.columns) or activity_df.empty:
        return pd.DataFrame()
    base = activity_df[key_cols + ["final_result", "activity_type"]].dropna(subset=["final_result", "activity_type"]).copy()
    # A transaction counts once for an activity type even if the source has repeated rows.
    base = base.drop_duplicates(key_cols + ["final_result", "activity_type"])
    transactions = base[key_cols + ["final_result"]].drop_duplicates()
    n_all = len(transactions)
    if n_all == 0:
        return pd.DataFrame()
    n_by_outcome = transactions.groupby("final_result").size().to_dict()
    overall_counts = base.groupby("activity_type")[key_cols].apply(lambda x: x.drop_duplicates().shape[0])
    overall_prev = overall_counts / n_all
    group_counts = base.groupby(["final_result", "activity_type"])[key_cols].apply(lambda x: x.drop_duplicates().shape[0])
    rows = []
    for (outcome, act_type), count in group_counts.items():
        denom = n_by_outcome.get(outcome, 0)
        group_prev = count / denom if denom else float("nan")
        overall = float(overall_prev.get(act_type, 0))
        rows.append({
            "outcome": outcome,
            "activity_type": act_type,
            "students_with_activity_and_outcome": int(count),
            "outcome_group_prevalence": group_prev,
            "overall_activity_prevalence": overall,
            "lift": group_prev / overall if overall > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def chart_layout(fig, height: int = 390):
    """Apply a consistent high-contrast theme to every Plotly chart.

    Plotly has its own text styling, so page-level CSS alone is not enough.
    Explicitly style axis ticks/titles, legend text, hover labels and annotations.
    """
    fig.update_layout(
        height=height,
        margin=dict(l=48, r=24, t=58, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(family="DM Sans, sans-serif", color="#26334d", size=12),
        title_font=dict(size=16, color="#17233b"),
        legend=dict(
            title=dict(font=dict(color="#26334d", size=12)),
            font=dict(color="#26334d", size=12),
            bgcolor="rgba(255,255,255,0.88)",
            borderwidth=0,
        ),
        hoverlabel=dict(
            bgcolor="#17233b",
            bordercolor="#17233b",
            font=dict(family="DM Sans, sans-serif", color="#ffffff", size=12),
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color="#26334d"),
            title_font=dict(color="#26334d"),
        ),
        uniformtext=dict(minsize=10, mode="hide"),
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False,
        tickfont=dict(color="#35435c", size=11),
        title_font=dict(color="#26334d", size=12),
        linecolor="#d7deea", ticks="outside",
    )
    fig.update_yaxes(
        gridcolor="#e8edf5", zeroline=False,
        tickfont=dict(color="#35435c", size=11),
        title_font=dict(color="#26334d", size=12),
        linecolor="#d7deea", ticks="outside",
    )
    # Keep pie/donut labels readable and legends dark on the light page.
    for trace in fig.data:
        if getattr(trace, "type", "") == "pie":
            trace.update(
                insidetextfont=dict(color="#ffffff", size=12),
                outsidetextfont=dict(color="#26334d", size=12),
            )
    return fig


def safe_download_df(label: str, df: pd.DataFrame, filename: str):
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=f"download_{filename}",
    )


# -----------------------------------------------------------------------------
# Load required files and validate schema
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
      <div class="brand-wrap">
        <div class="brand-mark">🎓</div>
        <div>
          <div class="brand-name">OULAD InsightLab</div>
          <div class="brand-sub">Advanced Student Learning Analytics · M.Tech Data Mining Project</div>
        </div>
      </div>
      <div class="status-pill"><span class="status-dot"></span> Integrated analytics pipeline</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Open University Learning Analytics Dataset · OULAD</div>
      <div class="hero-title">From learning activity to<br>student-risk intelligence</div>
      <div class="hero-copy">A complete OULAD analytics pipeline combining PySpark preprocessing, exploratory analysis, frequent-pattern mining, predictive modelling, evolutionary computing, clustering and behavioural similarity. Every research section presents the question, method, evidence, discovery and limitation.</div>
      <span class="chip">PYSPARK PREPARATION</span><span class="chip">EDA</span><span class="chip">APRIORI · FP-GROWTH · DIC</span><span class="chip">DT · LR · GENETIC ALGORITHM</span><span class="chip">K-MEANS · DBSCAN</span><span class="chip">COSINE SIMILARITY</span>
    </div>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="section-ribbon">
      <span>01 · Understand the data</span>
      <span>02 · Discover patterns</span>
      <span>03 · Predict outcomes</span>
      <span>04 · Segment behaviour</span>
      <span>05 · Compare similarity</span>
      <span>06 · Synthesize evidence</span>
    </div>

    <div class="research-grid">
      <div class="research-stage">
        <div class="n">Research stage 1</div>
        <div class="t">Data engineering & EDA</div>
        <div class="d">Transform OULAD interaction logs into interpretable student-course activity features using scalable preprocessing.</div>
      </div>
      <div class="research-stage">
        <div class="n">Research stage 2</div>
        <div class="t">Pattern & prediction mining</div>
        <div class="d">Compare Apriori, FP-Growth, DIC, Decision Tree, Logistic Regression and evolutionary classification.</div>
      </div>
      <div class="research-stage">
        <div class="n">Research stage 3</div>
        <div class="t">Unsupervised discovery</div>
        <div class="d">Use K-Means and DBSCAN to reveal broad engagement groups and extreme low-activity risk segments.</div>
      </div>
      <div class="research-stage">
        <div class="n">Research stage 4</div>
        <div class="t">Evidence synthesis</div>
        <div class="d">Test behavioural similarity, compare findings across methods and state practical implications and limitations.</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

outcomes_path = DATA_DIR / "student_outcomes.csv"
activity_path = DATA_DIR / "student_activity.csv"
if not outcomes_path.exists() or not activity_path.exists():
    st.error("The dashboard cannot find its two required processed datasets.")
    st.markdown(f"**Project root detected:** `{ROOT}`")
    st.markdown("Required files:")
    st.code(
        "data/processed/student_outcomes.csv\ndata/processed/student_activity.csv",
        language="text",
    )
    st.info("Save this file as `dashboard/app.py` inside your project and run `streamlit run dashboard/app.py` from the project root. Run `python src/prepare_data.py` first if the processed datasets have not been created.")
    st.stop()

try:
    outcomes, activity = load_required_data(str(outcomes_path), str(activity_path))
except Exception as exc:
    st.error(f"Could not load the required project datasets: {exc}")
    st.stop()

required_outcome_cols = {"code_module", "code_presentation", "id_student", "final_result"}
required_activity_cols = {"code_module", "code_presentation", "id_student", "total_clicks", "activity_type", "final_result"}
if not required_outcome_cols.issubset(outcomes.columns):
    st.error(f"student_outcomes.csv is missing required columns: {sorted(required_outcome_cols - set(outcomes.columns))}")
    st.write("Columns found:", list(outcomes.columns))
    st.stop()
if not required_activity_cols.issubset(activity.columns):
    st.error(f"student_activity.csv is missing required columns: {sorted(required_activity_cols - set(activity.columns))}")
    st.write("Columns found:", list(activity.columns))
    st.stop()

outcomes = outcomes.drop_duplicates(["code_module", "code_presentation", "id_student"]).copy()
outcomes = outcomes.dropna(subset=["final_result"])
activity = activity.copy()
activity["total_clicks"] = pd.to_numeric(activity["total_clicks"], errors="coerce").fillna(0).clip(lower=0)
activity = activity.dropna(subset=["final_result", "activity_type"])
activity["final_result"] = activity["final_result"].astype(str)

# Optional result files. Prefer the current project exports if present.
patterns_export = read_optional_csv("outcome_activity_patterns.csv")
benchmark_export = read_optional_csv("benchmark_summary.csv")
metrics_export = read_optional_csv("classification_metrics.csv")
feature_export = read_optional_csv("classification_feature_importance.csv")
rules_export = read_optional_csv("top_association_rules.csv")
if rules_export is None:
    for candidate_name in ["improved_association_rules.csv", "association_rules_shortlist.csv", "association_rules.csv", "rules.csv"]:
        rules_export = read_optional_csv(candidate_name)
        if rules_export is not None:
            break
rule_table, using_reference_rules = normalize_rule_table(rules_export)
model_metrics = normalize_metric_df(metrics_export)

# End-semester extension outputs
dic_itemsets_export = read_optional_csv("dic_frequent_itemsets.csv")
ga_metrics_export = read_optional_csv("ga_classification_metrics.csv")
ga_history_export = read_optional_csv("ga_fitness_history.csv")
ga_confusion_export = read_optional_csv("ga_confusion_matrix.csv")
ga_weights_export = read_optional_csv("ga_best_weights.csv")
kmeans_scores_export = read_optional_csv("kmeans_silhouette_scores.csv")
kmeans_profiles_export = read_optional_csv("kmeans_cluster_profiles.csv")
kmeans_outcomes_export = read_optional_csv("kmeans_cluster_outcomes.csv")
dbscan_summary_export = read_optional_csv("dbscan_summary.csv")
dbscan_profiles_export = read_optional_csv("dbscan_cluster_profiles.csv")
dbscan_parameters_export = read_optional_csv("dbscan_parameter_search.csv")
cosine_summary_export = read_optional_csv("cosine_similarity_summary.csv")
cosine_pairs_export = read_optional_csv("cosine_similarity_top_pairs.csv")

# Reference summary values from the project report, used only if no benchmark CSV exists.
if benchmark_export is None or benchmark_export.empty or not {"algorithm", "mean"}.issubset({str(c).lower() for c in benchmark_export.columns}):
    benchmark_df = pd.DataFrame([
        {"Algorithm": "Apriori", "Mean (seconds)": 6.21923, "Median (seconds)": 6.02884, "Std. dev. (seconds)": 0.67874, "Min (seconds)": 5.656012, "Max (seconds)": 6.972838},
        {"Algorithm": "FP-Growth", "Mean (seconds)": 0.430232, "Median (seconds)": 0.421566, "Std. dev. (seconds)": 0.055104, "Min (seconds)": 0.379975, "Max (seconds)": 0.489156},
    ])
    using_reference_benchmark = True
else:
    bmap = {str(c).lower(): c for c in benchmark_export.columns}
    benchmark_df = pd.DataFrame({
        "Algorithm": benchmark_export[bmap["algorithm"]].astype(str),
        "Mean (seconds)": pd.to_numeric(benchmark_export[bmap["mean"]], errors="coerce"),
    })
    for display, key in [("Median (seconds)", "median"), ("Std. dev. (seconds)", "std"), ("Min (seconds)", "min"), ("Max (seconds)", "max")]:
        benchmark_df[display] = pd.to_numeric(benchmark_export[bmap[key]], errors="coerce") if key in bmap else float("nan")
    using_reference_benchmark = False

# -----------------------------------------------------------------------------
# Filters and analysis scope
# -----------------------------------------------------------------------------

modules = sorted(outcomes["code_module"].dropna().astype(str).unique().tolist())
presentations = sorted(outcomes["code_presentation"].dropna().astype(str).unique().tolist())
result_values = [x for x in OUTCOME_ORDER if x in set(outcomes["final_result"].astype(str))]
result_values += [x for x in sorted(set(outcomes["final_result"].astype(str))) if x not in result_values]

st.markdown(
    """
    <div class="method-box">
      <div class="box-kicker">Interactive analysis scope</div>
      <div class="box-copy">
        Use the filters below for descriptive outcome, course and engagement views.
        Saved mining, classification, clustering and similarity experiments remain the original recorded runs unless explicitly stated otherwise.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("🎛️ Filters & scope", expanded=False):
    f1, f2, f3 = st.columns(3)

    with f1:
        selected_modules = st.multiselect(
            "Course modules",
            options=modules,
            default=modules,
            key="main_filter_modules",
        )

    with f2:
        selected_presentations = st.multiselect(
            "Presentations",
            options=presentations,
            default=presentations,
            key="main_filter_presentations",
        )

    with f3:
        selected_results = st.multiselect(
            "Final outcomes",
            options=result_values,
            default=result_values,
            key="main_filter_results",
        )

    st.caption(
        "Outcome rows are student-course records. Activity rows are aggregated "
        "student-course-activity-type records, so one student-course can appear in multiple activity rows."
    )

filtered_outcomes = outcomes[
    outcomes["code_module"].astype(str).isin(selected_modules)
    & outcomes["code_presentation"].astype(str).isin(selected_presentations)
    & outcomes["final_result"].astype(str).isin(selected_results)
].copy()

filtered_activity = activity[
    activity["code_module"].astype(str).isin(selected_modules)
    & activity["code_presentation"].astype(str).isin(selected_presentations)
    & activity["final_result"].astype(str).isin(selected_results)
].copy()


# -----------------------------------------------------------------------------
# Dashboard tabs
# -----------------------------------------------------------------------------
(
    tab_overview,
    tab_pipeline,
    tab_eda,
    tab_mining,
    tab_classification,
    tab_advanced,
    tab_clustering,
    tab_similarity,
    tab_explorer,
    tab_synthesis,
) = st.tabs([
    "Overview",
    "Data & implementation",
    "Exploratory analysis",
    "Association mining",
    "Classification",
    "DIC & evolutionary computing",
    "Clustering",
    "Similarity analysis",
    "Dataset explorer",
    "Research synthesis",
])

with tab_overview:
    st.subheader("Project at a glance")
    st.markdown('<div class="note">The headline counts below are read from the current processed files. Other tabs explain how each analysis was carried out.</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Outcome records", f"{len(outcomes):,}")
    c2.metric("Activity rows", f"{len(activity):,}")
    c3.metric("Student-course activity transactions", f"{activity[student_course_keys(activity)].drop_duplicates().shape[0]:,}" if student_course_keys(activity) else "N/A")
    c4.metric("Activity types", f"{activity['activity_type'].nunique():,}")

    st.markdown(
        """
        <div class="result-strip">
          <div class="result-tile"><div class="k">Best predictive model</div><div class="v">82.26%</div><div class="s">Decision Tree accuracy · binary task</div></div>
          <div class="result-tile"><div class="k">Best clustering separation</div><div class="v">0.7117</div><div class="s">K-Means silhouette · K = 2</div></div>
          <div class="result-tile"><div class="k">Extreme-risk subgroup</div><div class="v">99.68%</div><div class="s">Fail/Withdrawn in DBSCAN low-activity cluster</div></div>
          <div class="result-tile"><div class="k">DIC validation</div><div class="v">217 / 217</div><div class="s">Exact frequent-itemset agreement</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Why this project?")
    st.write("The raw interaction log is too detailed to compare directly. This project turns those interactions into clearer student-course summaries, looks for combinations of activities associated with outcomes, compares mining algorithms, and tests whether activity features can classify a broad outcome group.")

    if filtered_outcomes.empty:
        st.warning("No outcome records match the current sidebar filters. Select at least one module, presentation and outcome.")
    else:
        outcome_counts = filtered_outcomes["final_result"].value_counts().reindex(OUTCOME_ORDER, fill_value=0).rename_axis("Outcome").reset_index(name="Student-course records")
        total_n = len(filtered_outcomes)
        pass_n = int(filtered_outcomes["final_result"].isin(["Pass", "Distinction"]).sum())
        course_keys = student_course_keys(filtered_activity)
        active_records = filtered_activity[course_keys].drop_duplicates().shape[0] if course_keys else 0
        student_clicks = filtered_activity.groupby(course_keys + ["final_result"], as_index=False)["total_clicks"].sum() if not filtered_activity.empty and course_keys else pd.DataFrame()
        median_clicks = float(student_clicks["total_clicks"].median()) if not student_clicks.empty else float("nan")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Filtered outcome records", f"{total_n:,}")
        m2.metric("Pass + Distinction", format_pct(pass_n / total_n * 100))
        m3.metric("Active student-course records", f"{active_records:,}")
        m4.metric("Median recorded clicks", f"{median_clicks:,.0f}" if pd.notna(median_clicks) else "N/A")

        left, right = st.columns(2)
        with left:
            fig = px.bar(outcome_counts, x="Outcome", y="Student-course records", color="Outcome", text_auto=True, title="Number of records by final outcome")
            st.plotly_chart(chart_layout(fig, 360), use_container_width=True)
        with right:
            fig = px.pie(outcome_counts, names="Outcome", values="Student-course records", hole=0.48, title="Share of outcome records")
            st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

    st.markdown("#### Main findings recorded in this project")
    row1 = st.columns(3)
    card_texts = [
        ("Frequent-pattern mining", "Apriori, FP-Growth and DIC", "Apriori and FP-Growth returned 41,319 frequent itemsets under the reported settings. DIC was separately validated on a 100-transaction sample and matched exact counting with 217/217 frequent itemsets."),
        ("Prediction", "Decision Tree remained strongest", "Decision Tree reached 82.26% accuracy in the recorded binary experiment. The new Genetic Algorithm four-class classifier reached 50.27% accuracy while demonstrating evolutionary optimization across 40 generations."),
        ("Student segmentation", "Low engagement is a strong risk signal", "K-Means separated high- and low-engagement groups; roughly 87% of the low-engagement cluster failed or withdrew. DBSCAN isolated 316 extremely inactive students, 99.68% of whom failed or withdrew."),
    ]
    for col, (label, title, body) in zip(row1, card_texts):
        with col:
            st.markdown(f'<div class="card"><div class="card-label">{label}</div><div class="card-title">{title}</div><div class="card-copy">{body}</div></div>', unsafe_allow_html=True)

    st.markdown("#### Read the dashboard in this order")
    st.markdown("**1. Data & implementation** explains source files, PySpark preparation and outputs. **2. Exploratory analysis** characterises the processed data. **3. Association mining** covers Apriori/FP-Growth, formulas, benchmark and rules. **4. Classification** presents the original supervised experiment. **5. DIC & evolutionary computing** contains the end-semester Apriori variant and GA classifier. **6. Clustering** compares K-Means and DBSCAN. **7. Similarity analysis** evaluates cosine similarity. **8. Dataset explorer** supports reproducibility. **9. Research synthesis** integrates all discoveries and limitations.")

with tab_pipeline:
    st.subheader("Data & implementation")
    st.markdown('<div class="note">What each stage does, why it is needed, and what it produces.</div>', unsafe_allow_html=True)

    source_col, process_col, analysis_col = st.columns(3)
    for col, label, title, copy in [
        (source_col, "Stage 1 · Source", "OULAD CSV files", "Student results plus virtual learning environment (VLE) interaction records and resource metadata."),
        (process_col, "Stage 2 · Prepare", "Clean and aggregate", "Read the large interaction file in chunks, attach resource-type labels, convert clicks to numbers, and aggregate by student, course presentation, activity type and date."),
        (analysis_col, "Stage 3 · Analyse", "Mine, classify, explain", "Build activity transactions, compare Apriori/FP-Growth, evaluate classifiers and present the results through this dashboard."),
    ]:
        with col:
            st.markdown(f'<div class="card"><div class="card-label">{label}</div><div class="card-title">{title}</div><div class="card-copy">{copy}</div></div>', unsafe_allow_html=True)

    st.markdown("#### The main files and their role")
    file_rows = [
        {"File": "student_outcomes.csv", "What it contains": "One record per student-course presentation with the final result label.", "Why it is used": "Outcome distribution, course comparisons and outcome labels for analysis."},
        {"File": "student_activity.csv", "What it contains": "Aggregated student-course activity rows with activity type, click totals and outcome labels.", "Why it is used": "Engagement comparisons, transactions and classification features."},
        {"File": "daily_activity.csv", "What it contains": "Aggregated daily activity produced by preprocessing.", "Why it is used": "Inspecting activity over dates and checking the output of the aggregation pipeline."},
        {"File": "outcome_activity_patterns.csv", "What it contains": "Activity-type prevalence and lift by outcome, if this export exists.", "Why it is used": "A simple activity-versus-outcome association view; different from multi-item association rules."},
        {"File": "top_association_rules.csv", "What it contains": "A shortlist of rules with support, confidence, lift and outcome, if exported.", "Why it is used": "Show interpretable combinations of activity types associated with outcomes."},
    ]
    st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Dataset sizes detected on disk")
    dataset_defs = [
        ("student_outcomes.csv", DATA_DIR / "student_outcomes.csv", "Student-course results"),
        ("student_activity.csv", DATA_DIR / "student_activity.csv", "Student-course activity-type aggregates"),
        ("daily_activity.csv", DATA_DIR / "daily_activity.csv", "Daily-level activity aggregates"),
    ]
    size_rows = []
    for filename, path, description in dataset_defs:
        if path.exists():
            try:
                df = read_csv(str(path))
                size_rows.append({"File": filename, "Rows": len(df), "Columns": len(df.columns), "Size (MB)": round(path.stat().st_size / (1024 * 1024), 2), "Meaning": description})
            except Exception as exc:
                size_rows.append({"File": filename, "Rows": "Could not read", "Columns": "—", "Size (MB)": "—", "Meaning": str(exc)})
        else:
            size_rows.append({"File": filename, "Rows": "Not found", "Columns": "—", "Size (MB)": "—", "Meaning": description})
    st.dataframe(pd.DataFrame(size_rows), use_container_width=True, hide_index=True)

    st.info("Important: 32,593 outcome rows, 240,357 student-course-activity-type rows, 53,079 daily rows and 29,228 active student-course transactions are different units of analysis. They are not competing counts of unique students. The figures above are calculated from your current files, so they take priority if your files changed.")

    with st.expander("Preprocessing explained step by step", expanded=False):
        st.markdown("**Why chunk the interaction file?** It is large, and loading it all at once can use excessive memory. The project report describes reading `studentVle.csv` in chunks of 200,000 rows; 200,000 is the chunk size, not the total row count.")
        st.markdown("**Why join with `vle.csv`?** The VLE metadata maps resource-site identifiers to human-readable activity types such as `forumng`, `quiz`, `homepage` and `oucontent`.")
        st.markdown("**Why aggregate?** Many raw interactions belong to the same student, course presentation, resource type or date. Aggregation reduces the size and creates features that are easier to analyse.")
        st.code(
            "# Simplified illustration of the processing approach\n"
            "for chunk in pd.read_csv('studentVle.csv', chunksize=200_000):\n"
            "    chunk = chunk.merge(vle[['id_site', 'activity_type']], on='id_site', how='left')\n"
            "    chunk['activity_type'] = chunk['activity_type'].fillna('unknown')\n"
            "    # group / sum click counts and retain the keys needed for analysis\n"
            "    # combine partial aggregates after all chunks have been processed",
            language="python",
        )
        st.caption("This is an explanatory sketch of the method, not a verbatim copy of `src/prepare_data.py`.")

    st.markdown("#### Which script does what?")
    script_rows = [
        {"Script": "src/inspect_data.py", "Purpose": "Check source files and columns before processing."},
        {"Script": "src/prepare_data.py", "Purpose": "Process the large VLE log in chunks and create processed activity tables."},
        {"Script": "src/analyze_data.py / student_level_analysis.py", "Purpose": "Produce descriptive summaries and student-course engagement features / transactions."},
        {"Script": "src/course_outcome_analysis.py / outcome_pattern_analysis.py", "Purpose": "Compare course results and summarize activity-type prevalence by outcome."},
        {"Script": "src/mine_patterns.py", "Purpose": "Run Apriori and FP-Growth on the same transaction encoding."},
        {"Script": "src/summarize_benchmark.py / improve_rules.py", "Purpose": "Summarize runtime results and create a smaller, less redundant rule shortlist."},
        {"Script": "src/classification_analysis.py", "Purpose": "Train baseline, Decision Tree and Logistic Regression models; export metrics and confusion matrices."},
        {"Script": "dashboard/app.py", "Purpose": "Present outputs, definitions, charts and downloadable tables."},
    ]
    st.dataframe(pd.DataFrame(script_rows), use_container_width=True, hide_index=True)

with tab_eda:
    st.subheader("Exploratory analysis")
    st.markdown('<div class="note">These charts describe the filtered data. They help show where differences exist before trying to interpret patterns.</div>', unsafe_allow_html=True)

    if filtered_outcomes.empty:
        st.warning("No records match the current filters. Update the selections in the left sidebar.")
    else:
        outcome_counts = filtered_outcomes["final_result"].value_counts().reindex(OUTCOME_ORDER, fill_value=0).rename_axis("Outcome").reset_index(name="Records")
        left, right = st.columns(2)
        with left:
            fig = px.bar(outcome_counts, x="Outcome", y="Records", color="Outcome", text_auto=True, title="Final outcomes in the selected records")
            st.plotly_chart(chart_layout(fig), use_container_width=True)
        with right:
            course_table = pd.crosstab(
                [filtered_outcomes["code_module"], filtered_outcomes["code_presentation"]],
                filtered_outcomes["final_result"], normalize="index",
            ).mul(100).reset_index()
            course_table.columns.name = None
            rate_long = course_table.melt(id_vars=["code_module", "code_presentation"], var_name="Outcome", value_name="Percentage")
            fig = px.bar(rate_long, x="code_module", y="Percentage", color="Outcome", barmode="stack", facet_col="code_presentation", facet_col_wrap=3, title="Outcome percentages within each course presentation", labels={"code_module": "Course module", "code_presentation": "Presentation"})
            st.plotly_chart(chart_layout(fig, 460), use_container_width=True)

        st.markdown("#### Recorded engagement by outcome")
        keys = student_course_keys(filtered_activity)
        if filtered_activity.empty or not keys:
            st.info("No activity rows match the current filters.")
        else:
            student_clicks = filtered_activity.groupby(keys + ["final_result"], as_index=False)["total_clicks"].sum()
            result_order = [x for x in OUTCOME_ORDER if x in student_clicks["final_result"].unique()]
            fig = px.box(student_clicks, x="final_result", y="total_clicks", color="final_result", points=False, category_orders={"final_result": result_order}, title="Total recorded clicks per active student-course record", labels={"final_result": "Final outcome", "total_clicks": "Recorded clicks"})
            # A log scale makes heavily skewed click counts easier to compare.
            fig.update_yaxes(type="log", title="Recorded clicks (log scale; zero values omitted)")
            st.plotly_chart(chart_layout(fig, 420), use_container_width=True)
            summary = student_clicks.groupby("final_result")["total_clicks"].agg(Records="count", Median="median", Mean="mean").reset_index().rename(columns={"final_result": "Outcome"})
            st.dataframe(summary.round(1), use_container_width=True, hide_index=True)
            st.caption("The count is aggregated per student-course presentation. Recorded clicks are platform interactions; they are not equivalent to time spent studying or learning quality.")

        st.markdown("#### Which activity types record the most clicks?")
        if not filtered_activity.empty:
            by_type = filtered_activity.groupby("activity_type", as_index=False)["total_clicks"].sum().sort_values("total_clicks", ascending=False).head(15)
            fig = px.bar(by_type.sort_values("total_clicks"), x="total_clicks", y="activity_type", orientation="h", text_auto=".2s", title="Top 15 activity types by recorded clicks", labels={"total_clicks": "Sum of recorded clicks", "activity_type": "VLE activity type"})
            st.plotly_chart(chart_layout(fig, 430), use_container_width=True)

        st.markdown("#### Course presentation outcome table")
        if not course_table.empty:
            st.dataframe(course_table.round(1), use_container_width=True, hide_index=True)
            safe_download_df("Download course outcome percentages", course_table, "course_outcome_percentages.csv")

with tab_mining:
    st.subheader("Association mining: discover activity combinations")
    st.markdown('<div class="note">This section shows what was mined, why it was used, the algorithm benchmark and the actual rules. The goal is to discover patterns that may deserve course-design review, not to claim cause and effect.</div>', unsafe_allow_html=True)

    st.markdown("#### 1. What was an association-mining transaction?")
    st.write("One transaction represents one student-course-presentation record that has recorded VLE activity. The transaction contains the distinct activity types seen for that record plus its final outcome item, for example `folder`, `quiz`, `url`, and `outcome=Pass`. The project report records 29,228 active transactions and a 29,228 × 24 encoded transaction matrix.")
    a, b, c, d = st.columns(4)
    a.metric("Transactions", "29,228")
    b.metric("Encoded items", "24 columns")
    c.metric("Minimum support", "2%")
    d.metric("Minimum confidence", "25%")
    st.markdown("**Why use it?** A large activity table tells us how often each resource was used. Association mining instead asks which resource types repeatedly appear together in the same student-course record and how often an outcome accompanies that combination.")

    with st.expander("How a transaction and rule look (simple example)", expanded=False):
        st.code("Transaction A: {folder, quiz, url, outcome=Pass}\nTransaction B: {homepage, oucontent, outcome=Withdrawn}\nTransaction C: {folder, quiz, outcome=Pass}", language="text")
        st.write("These are illustrative examples to explain the representation, not raw individual student records. The mining algorithm searches the full transaction set, not just these examples.")

    st.markdown("#### 2. What do support, confidence and lift mean?")
    with st.expander("View the formulas and plain-English meanings", expanded=True):
        st.markdown("**Support** — what fraction of all transactions contain both the activity combination and the outcome.")
        st.latex(r"\operatorname{Support}(A\rightarrow B)=\frac{\#(A\cup B)}{N}")
        st.markdown("**Confidence** — among transactions containing activity combination A, what fraction also contain outcome B.")
        st.latex(r"\operatorname{Confidence}(A\rightarrow B)=\frac{\operatorname{Support}(A\cup B)}{\operatorname{Support}(A)}")
        st.markdown("**Lift** — how much more or less often B appears with A than B appears overall.")
        st.latex(r"\operatorname{Lift}(A\rightarrow B)=\frac{\operatorname{Confidence}(A\rightarrow B)}{\operatorname{Support}(B)}")
        st.markdown("**How to read lift:** lift = 1 means no lift over the baseline; above 1 means a positive association; below 1 means the outcome is less frequent with the activity pattern than its overall rate. Lift does not establish causality.")

    st.markdown("#### 3. Apriori versus FP-Growth")
    st.write("Apriori expands candidate itemsets level by level and prunes combinations that do not meet support. FP-Growth compresses the transaction database into an FP-tree and mines frequent patterns from that structure. Both were run with the same minimum-support setting so their outputs could be compared fairly.")
    if benchmark_df.empty:
        st.warning("No benchmark output is available.")
    else:
        algo_col = "Algorithm"
        mean_col = "Mean (seconds)"
        apriori_mean = benchmark_df.loc[benchmark_df[algo_col].str.lower().str.contains("apriori"), mean_col]
        fpg_mean = benchmark_df.loc[benchmark_df[algo_col].str.lower().str.contains("fp"), mean_col]
        speedup = float(apriori_mean.iloc[0] / fpg_mean.iloc[0]) if not apriori_mean.empty and not fpg_mean.empty and fpg_mean.iloc[0] > 0 else float("nan")
        k1, k2, k3 = st.columns(3)
        k1.metric("Apriori mean runtime", f"{float(apriori_mean.iloc[0]):.3f} s" if not apriori_mean.empty else "N/A")
        k2.metric("FP-Growth mean runtime", f"{float(fpg_mean.iloc[0]):.3f} s" if not fpg_mean.empty else "N/A")
        k3.metric("Mean-runtime speedup", f"{speedup:.2f}×" if pd.notna(speedup) else "N/A")
        runtime_plot = benchmark_df[[algo_col, mean_col]].dropna()
        fig = px.bar(runtime_plot, x=algo_col, y=mean_col, color=algo_col, text_auto=".3f", title="Mean execution time across three runs", labels={algo_col: "Algorithm", mean_col: "Mean runtime (seconds)"})
        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)
        show_cols = [c for c in ["Algorithm", "Mean (seconds)", "Median (seconds)", "Std. dev. (seconds)", "Min (seconds)", "Max (seconds)"] if c in benchmark_df.columns]
        st.dataframe(benchmark_df[show_cols].round(4), use_container_width=True, hide_index=True)
        st.success("Reported benchmark result: both algorithms found 41,319 frequent itemsets, with matching itemset/support results. FP-Growth was about 14.46× faster on mean runtime in these three runs.")
        st.caption("Runtime is the measured mining-call time, not the entire data-loading and preprocessing workflow. Results depend on hardware and parameter settings.")
        if using_reference_benchmark:
            st.caption("Reference benchmark values are shown because `benchmark_summary.csv` was not found in the project output folders. If your latest benchmark differs, the CSV will automatically take precedence when present.")

    st.markdown("#### 4. Actual shortlisted association rules")
    st.write("The table below shows the activity combination on the left and the associated outcome on the right. Support refers to the share of all transactions that contain the whole combination and outcome; confidence is conditional on the activity combination being present.")
    if using_reference_rules:
        st.info("Showing the shortlist documented in the current project report because a usable rule-export CSV was not found. Place `top_association_rules.csv` in `outputs/` to show the current exported shortlist automatically.")
    display_rules = rule_table.copy()
    outcome_filter = st.multiselect("Filter rules by outcome", sorted(display_rules["Outcome"].dropna().unique()), default=sorted(display_rules["Outcome"].dropna().unique()), key="rule_outcome_filter")
    min_lift = st.slider("Minimum lift to display", min_value=1.0, max_value=2.5, value=1.0, step=0.05, key="rule_lift_filter")
    max_rules_to_show = st.selectbox("Number of rules to show", [10, 25, 50, 100], index=0, key="rule_max_rows")
    display_rules = display_rules[display_rules["Outcome"].isin(outcome_filter) & (display_rules["Lift"] >= min_lift)].sort_values("Lift", ascending=False)
    st.caption(f"{len(display_rules):,} rules meet the selected filters; showing the top {min(max_rules_to_show, len(display_rules)):,} by lift.")
    visible_rules = display_rules.head(max_rules_to_show)
    st.dataframe(visible_rules.round({"Support": 2, "Confidence": 2, "Lift": 3}), use_container_width=True, hide_index=True)
    if not visible_rules.empty:
        safe_download_df("Download the displayed rules", visible_rules, "displayed_association_rules.csv")

    st.markdown("#### 5. How to interpret the main results")
    st.markdown(
        """
        - **`folder, quiz, url → Pass`** has about **4.92% support**, **74.86% confidence** and **1.77 lift** in the reported shortlist. In everyday language: about 4.92% of all active transactions contain that complete combination and the Pass outcome; among transactions with those three activity types, about 74.86% have Pass as the outcome. The outcome is about 1.77 times as prevalent as its baseline rate in this dataset.
        - **`folder → Pass`** has about **4.95% support**, **74.82% confidence** and **1.77 lift**. This is a simpler rule with a similar measured association.
        - **`dataplus → Pass`** has about **6.57% support**, **70.89% confidence** and **1.68 lift**. This rule covers more transactions than the folder/quiz/url combination, but has a lower confidence and lift.
        - **`externalquiz → Withdrawn`** has about **4.32% support**, **25.89% confidence** and **1.056 lift**. The lift is only slightly above 1, so the association is weak compared with the Pass rules.
        """
    )

    st.warning("Important limitation in the reported rule output: 14,383 outcome rules were generated—14,367 for Pass and 16 for Withdrawn, with none for Fail or Distinction under the selected settings and transaction encoding. This does not prove there are no Fail/Distinction patterns. It reflects the chosen thresholds, encoding and active-student population. Several Pass rules overlap and should not be counted as independent discoveries.")

    st.markdown("#### 6. How could these findings help course improvement?")
    st.markdown("Use the rules as **questions to investigate**, not as instructions to force more clicks. For example, course teams could check whether folder pages, quizzes and URLs form a common learning path in modules with stronger outcomes; confirm that these resources are accessible and useful; and investigate whether some resources are hard to find or poorly timed. The weak `externalquiz → Withdrawn` lift is not a strong standalone signal. Validate each pattern across course presentations and with teaching context before changing course design.")

    st.markdown("#### 7. Separate analysis: activity-type lift by outcome")
    st.write("This is not the same as a multi-item association rule. It asks whether one activity type is present in a larger share of one outcome group than it is across the active records overall. The values below are recalculated from the currently filtered activity file, where the available columns permit it.")
    dynamic_patterns = make_dynamic_activity_patterns(filtered_activity)
    if dynamic_patterns.empty and patterns_export is not None and not filtered_activity.empty:
        # Use the exported summary only if rows exist but dynamic input columns were insufficient.
        dynamic_patterns = patterns_export.copy()
    if dynamic_patterns.empty:
        st.info("Activity-type lift cannot be calculated because the current activity data do not contain the needed columns.")
    else:
        pattern_outcomes = sorted(dynamic_patterns["outcome" if "outcome" in dynamic_patterns.columns else "final_result"].dropna().astype(str).unique())
        outcome_col = "outcome" if "outcome" in dynamic_patterns.columns else "final_result"
        chosen_pattern_outcome = st.selectbox("Choose outcome for single-activity lift", pattern_outcomes, index=pattern_outcomes.index("Distinction") if "Distinction" in pattern_outcomes else 0, key="single_activity_outcome")
        min_count = st.slider("Minimum student-course records containing activity", min_value=1, max_value=max(500, int(dynamic_patterns["students_with_activity_and_outcome"].max()) if "students_with_activity_and_outcome" in dynamic_patterns.columns else 500), value=30, step=10, key="pattern_min_count")
        pv = dynamic_patterns[dynamic_patterns[outcome_col].astype(str) == chosen_pattern_outcome].copy()
        if "students_with_activity_and_outcome" in pv.columns:
            pv = pv[pv["students_with_activity_and_outcome"] >= min_count]
        if pv.empty:
            st.info("No activity types meet the selected minimum count for this outcome.")
        elif "lift" in pv.columns:
            pv = pv.sort_values("lift", ascending=False)
            if "activity_type" in pv.columns:
                fig = px.bar(pv.head(15).sort_values("lift"), x="lift", y="activity_type", orientation="h", title=f"Top single-activity lift values for {chosen_pattern_outcome}", labels={"lift": "Lift versus overall activity prevalence", "activity_type": "Activity type"}, hover_data=[c for c in ["students_with_activity_and_outcome"] if c in pv.columns])
                fig.add_vline(x=1, line_dash="dash", annotation_text="Lift = 1 (baseline)")
                st.plotly_chart(chart_layout(fig, 420), use_container_width=True)
            show_cols = [c for c in [outcome_col, "activity_type", "students_with_activity_and_outcome", "outcome_group_prevalence", "overall_activity_prevalence", "lift"] if c in pv.columns]
            st.dataframe(pv[show_cols].head(100).round(3), use_container_width=True, hide_index=True)
        else:
            st.info("The loaded activity-pattern export has no `lift` column.")
    st.caption("A lift above 1 means the activity type is more prevalent in that outcome group than overall; it is descriptive association, not evidence that the activity caused that outcome.")

with tab_classification:
    st.subheader("Classification: predict a broad outcome group")
    st.markdown('<div class="note">The classification task is different from association mining: it uses several activity features together to assign each held-out student-course record to one of two groups.</div>', unsafe_allow_html=True)

    st.markdown("#### 1. Target, features and evaluation design")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="card"><div class="card-label">Positive class (1)</div><div class="card-title">Pass or Distinction</div><div class="card-copy">The model is counted as correct for the positive class when it identifies an actual Pass/Distinction record as positive.</div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card"><div class="card-label">Negative class (0)</div><div class="card-title">Fail or Withdrawn</div><div class="card-copy">These outcomes are grouped together for this binary experiment; the model is not predicting the original four outcomes separately.</div></div>', unsafe_allow_html=True)
    st.write("The recorded experiment used 22 activity/engagement features and excluded outcome labels and identifiers from the predictors. A student-grouped train/test split was used to avoid the same student ID appearing in both partitions.")
    st.markdown("**Recorded split:** 23,370 training records and 5,858 test records; 20,859 distinct student IDs in training and 5,215 in test, with no student overlap.")

    st.markdown("#### 2. What do the evaluation metrics mean?")
    with st.expander("View evaluation formulas and definitions", expanded=True):
        st.markdown("**Accuracy** — fraction of all test predictions that are correct.")
        st.latex(r"\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}")
        st.markdown("**Precision** — among predictions labelled positive, the fraction that are actually positive.")
        st.latex(r"\mathrm{Precision}=\frac{TP}{TP+FP}")
        st.markdown("**Recall** — among all actual positive records, the fraction the model identifies.")
        st.latex(r"\mathrm{Recall}=\frac{TP}{TP+FN}")
        st.markdown("**F1-score** — one combined measure of precision and recall; it is high only when both are reasonably strong.")
        st.latex(r"F_1=2\cdot\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}")
        st.markdown("**Confusion-matrix terms:** TP = actual positive predicted positive; TN = actual negative predicted negative; FP = actual negative predicted positive; FN = actual positive predicted negative.")

    st.markdown("#### 3. Results from the recorded test experiment")
    st.dataframe(model_metrics.round(2), use_container_width=True, hide_index=True)
    metric_choice = st.selectbox("Metric to compare", ["Accuracy", "Precision", "Recall", "F1-score"], index=3, key="classification_metric_choice")
    fig = px.bar(model_metrics, x="Model", y=metric_choice, color="Model", text_auto=".2f", title=f"Classifier comparison: {metric_choice}", range_y=[0, 100], labels={metric_choice: f"{metric_choice} (%)"})
    st.plotly_chart(chart_layout(fig, 370), use_container_width=True)
    st.caption("These are saved experiment results; the dashboard does not train the classifiers again on each interaction.")

    st.markdown("#### 4. Confusion matrix: where the models made mistakes")
    matrix_choice = st.radio("Choose model", ["Decision Tree", "Logistic Regression"], horizontal=True, key="confusion_model_choice")
    if matrix_choice == "Decision Tree":
        cm = pd.DataFrame([[2088, 712], [327, 2731]], index=["Actual: Fail/Withdrawn", "Actual: Pass/Distinction"], columns=["Predicted: Fail/Withdrawn", "Predicted: Pass/Distinction"])
    else:
        cm = pd.DataFrame([[2370, 430], [845, 2213]], index=["Actual: Fail/Withdrawn", "Actual: Pass/Distinction"], columns=["Predicted: Fail/Withdrawn", "Predicted: Pass/Distinction"])
    cm_plot = go.Figure(data=go.Heatmap(z=cm.values, x=["Predicted negative", "Predicted positive"], y=["Actual negative", "Actual positive"], text=cm.values, texttemplate="%{text}", colorscale="Blues", showscale=True))
    cm_plot.update_layout(title=f"{matrix_choice} — test-set predictions", xaxis_title="Predicted class", yaxis_title="Actual class")
    st.plotly_chart(chart_layout(cm_plot, 390), use_container_width=True)
    st.dataframe(cm, use_container_width=True)
    st.caption("Rows are the actual classes; columns are the predicted classes. The positive class is Pass/Distinction.")

    st.markdown("#### 5. What do the model results tell us?")
    st.markdown("- **Decision Tree:** highest recorded accuracy (82.26%) and F1-score (84.02%); recall is 89.31%, so it identifies more actual Pass/Distinction records than Logistic Regression in this test.")
    st.markdown("- **Logistic Regression:** higher precision (83.73%) and fewer false positives in its confusion matrix, but lower recall (72.37%).")
    st.markdown("- **Majority baseline:** predicts every test record as positive, so its recall is 100%; this does not mean it is a useful balanced model. Its accuracy is only 52.20%.")
    st.warning("Important limitation: the feature set aggregates activity over the course. The results are retrospective classification, not early-warning prediction. To test an early-warning use case, rebuild features using activity only up to a chosen course week, then evaluate on held-out students.")

    if feature_export is not None and not feature_export.empty:
        fmap = {str(c).lower(): c for c in feature_export.columns}
        if "feature" in fmap and "importance" in fmap:
            feature_df = pd.DataFrame({"Feature": feature_export[fmap["feature"]].astype(str), "Importance": pd.to_numeric(feature_export[fmap["importance"]], errors="coerce")}).dropna().sort_values("Importance", ascending=False)
        else:
            feature_df = pd.DataFrame()
    else:
        feature_df = pd.DataFrame([
            {"Feature": "clicks_homepage", "Importance": 0.599831},
            {"Feature": "clicks_quiz", "Importance": 0.148358},
            {"Feature": "total_clicks", "Importance": 0.085736},
            {"Feature": "clicks_page", "Importance": 0.059772},
            {"Feature": "clicks_oucontent", "Importance": 0.041335},
            {"Feature": "clicks_url", "Importance": 0.025465},
        ])
    if not feature_df.empty:
        st.markdown("#### Feature importance from the Decision Tree")
        top_features = feature_df.head(12).sort_values("Importance")
        fig = px.bar(top_features, x="Importance", y="Feature", orientation="h", title="Features the Decision Tree used most", labels={"Importance": "Reported importance", "Feature": "Feature"})
        st.plotly_chart(chart_layout(fig, 420), use_container_width=True)
        st.caption("In the saved run, homepage clicks had the largest importance. Feature importance reflects how the fitted tree used these features; it does not prove that more homepage clicks cause a better outcome. Total clicks may overlap with activity-specific click counts.")

    with st.expander("Classification implementation summary", expanded=False):
        st.code("src/classification_analysis.py", language="text")
        st.write("The script creates a binary label (Pass/Distinction versus Fail/Withdrawn), uses activity features as predictors, splits records by student group, trains the baseline and classifiers, and exports metrics, predictions, confusion matrices and feature importance.")


with tab_advanced:
    st.subheader("DIC & evolutionary computing")
    st.markdown(
        '<div class="note">End-semester extension: an Apriori-family variant is validated independently, then a Genetic Algorithm is used as an evolutionary four-class classifier.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="algo-header">
          <div class="left">
            <div class="algo-kicker">Apriori-family extension</div>
            <div class="algo-title">Dynamic Itemset Counting (DIC)</div>
            <div class="algo-copy">Research question: can a dynamic counting strategy reproduce exact frequent-itemset results while introducing candidates during database scans?</div>
          </div>
          <div class="algo-badge">VALIDATED EXPERIMENT</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        "DIC is an Apriori-family frequent-itemset method that allows new candidates to enter counting while a database pass is still in progress. "
        "The implementation uses block-wise transaction processing and DIC states rather than waiting for a complete Apriori pass before promoting candidates."
    )
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Validation transactions", "100")
    d2.metric("Minimum support", "10%")
    d3.metric("DIC frequent itemsets", "217")
    d4.metric("Exact frequent itemsets", "217")

    st.success(
        "Validation result: DIC and independent exact counting produced the same 217 frequent itemsets. "
        "This establishes correctness on the controlled validation sample."
    )

    with st.expander("How the DIC validation was designed", expanded=True):
        st.markdown(
            """
            1. A reproducible sample of **100 OULAD activity transactions** was used.
            2. Minimum support was fixed at **10 transactions (10%)**.
            3. DIC processed the transactions in blocks and dynamically promoted candidates.
            4. An independent brute-force exact counter enumerated itemsets up to the validation size limit.
            5. The final frequent-itemset dictionaries were compared exactly.
            """
        )
        st.code(
            "Transactions: 100\n"
            "Minimum support count: 10\n"
            "DIC frequent itemsets: 217\n"
            "Exact frequent itemsets: 217\n"
            "VALIDATION PASSED",
            language="text",
        )

    st.markdown("#### Why the full DIC run was not used as the headline result")
    st.warning(
        "The full OULAD transaction set produces tens of thousands of frequent itemsets. "
        "The original block-by-block PySpark DIC implementation became computationally expensive because many active candidates had to be repeatedly evaluated. "
        "Therefore the project reports a correctness-validated DIC experiment rather than claiming an incomplete full-data result. "
        "The earlier 22-singleton CSV must not be interpreted as the complete DIC output."
    )

    st.markdown(
        """
        <div class="algo-header">
          <div class="left">
            <div class="algo-kicker">Evolutionary computing</div>
            <div class="algo-title">Genetic Algorithm classifier</div>
            <div class="algo-copy">Research question: can population-based evolutionary optimisation learn a useful four-class student-outcome decision model from engagement features?</div>
          </div>
          <div class="algo-badge">40 GENERATIONS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        "The Genetic Algorithm represents a four-class linear decision model as a chromosome. "
        "Each chromosome contains weights for the four outcome classes. Fitness is macro-F1 on the validation set, so minority classes are not ignored."
    )

    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Population", "50 chromosomes")
    g2.metric("Generations", "40")
    g3.metric("Final test accuracy", "50.27%")
    g4.metric("Macro F1", "43.25%")

    with st.expander("GA representation and operators", expanded=True):
        st.markdown(
            """
            **Representation:** weights for six log-transformed, standardised engagement features plus bias terms for four outcome classes.

            **Features:** total clicks, interaction records, active days, activity types, average clicks per activity and maximum activity clicks.

            **Fitness:** macro-F1 on a validation partition.

            **Selection:** tournament selection.

            **Crossover:** arithmetic crossover.

            **Mutation:** Gaussian perturbation of selected genes.

            **Elitism:** the best chromosomes are copied directly into the next generation.

            **Data split:** approximately 70% train, 15% validation and 15% test, stratified by final result.
            """
        )

    if ga_history_export is not None and not ga_history_export.empty:
        history = ga_history_export.copy()
        fig = px.line(
            history,
            x="generation",
            y=[c for c in ["best_fitness", "average_fitness", "overall_best_fitness"] if c in history.columns],
            markers=False,
            title="GA convergence across 40 generations",
            labels={"value": "Macro-F1 fitness", "generation": "Generation", "variable": "Fitness series"},
        )
        st.plotly_chart(chart_layout(fig, 410), use_container_width=True)
    else:
        st.info("`ga_fitness_history.csv` was not found; the recorded run improved best validation fitness from 0.3758 to 0.4459.")

    ga_class_df = pd.DataFrame([
        {"Outcome": "Distinction", "Precision": 29.44, "Recall": 28.85, "F1": 29.14},
        {"Outcome": "Pass", "Precision": 60.74, "Recall": 69.69, "F1": 64.91},
        {"Outcome": "Fail", "Precision": 34.21, "Recall": 27.15, "F1": 30.27},
        {"Outcome": "Withdrawn", "Precision": 50.05, "Recall": 47.40, "F1": 48.69},
    ])
    fig = px.bar(
        ga_class_df.melt(id_vars="Outcome", var_name="Metric", value_name="Percentage"),
        x="Outcome",
        y="Percentage",
        color="Metric",
        barmode="group",
        title="GA class-wise test performance",
        range_y=[0, 100],
    )
    st.plotly_chart(chart_layout(fig, 390), use_container_width=True)

    ga_cm = pd.DataFrame(
        [[131, 286, 22, 15],
         [277, 1292, 175, 110],
         [25, 321, 272, 384],
         [12, 228, 326, 510]],
        index=["Actual Distinction", "Actual Pass", "Actual Fail", "Actual Withdrawn"],
        columns=["Pred Distinction", "Pred Pass", "Pred Fail", "Pred Withdrawn"],
    )
    cm_fig = go.Figure(
        data=go.Heatmap(
            z=ga_cm.values,
            x=ga_cm.columns,
            y=ga_cm.index,
            text=ga_cm.values,
            texttemplate="%{text}",
            colorscale="Purples",
        )
    )
    cm_fig.update_layout(title="Genetic Algorithm — four-class confusion matrix")
    st.plotly_chart(chart_layout(cm_fig, 430), use_container_width=True)

    st.markdown("#### What did we learn from the GA?")
    st.markdown(
        """
        - Fitness improved from **0.3758** in generation 1 to **0.4459** by generation 38, so evolutionary search was genuinely improving the chromosome population.
        - On the unseen test set, accuracy was **50.27%** and macro-F1 was **43.25%**.
        - **Pass** was the easiest class (F1 **64.91%**); **Distinction** and **Fail** were more difficult.
        - Distinction was often confused with Pass, while Fail and Withdrawn overlapped substantially.
        - The result is valuable as a comparison: evolutionary optimisation worked, but the representation was less suitable than the earlier Decision Tree for this dataset.
        """
    )
    st.warning(
        "The original Decision Tree/Logistic Regression experiment is binary (Pass/Distinction versus Fail/Withdrawn), whereas the GA experiment is four-class. "
        "Their headline accuracies therefore answer related but not identical prediction tasks and should not be interpreted as a perfectly controlled model leaderboard."
    )


with tab_clustering:
    st.subheader("Clustering: discovering latent student-engagement groups")
    st.markdown(
        '<div class="note">Final-result labels are not used to form the clusters. Outcomes are inspected only after clustering to interpret the behavioural groups.</div>',
        unsafe_allow_html=True,
    )

    method = st.radio("Clustering experiment", ["K-Means", "DBSCAN"], horizontal=True, key="cluster_method")

    if method == "K-Means":
        st.markdown(
            """
            <div class="algo-header">
              <div class="left">
                <div class="algo-kicker">Partition clustering</div>
                <div class="algo-title">K-Means with model selection</div>
                <div class="algo-copy">Research question: what broad natural engagement groups exist when outcome labels are not used during clustering?</div>
              </div>
              <div class="algo-badge">BEST K = 2</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(
            "Six student-level engagement features were log-transformed and standardised. "
            "K was evaluated from 2 to 6 using the silhouette coefficient, which compares within-cluster cohesion with separation from other clusters."
        )
        k1, k2, k3 = st.columns(3)
        k1.metric("Best K", "2")
        k2.metric("Silhouette coefficient", "0.7117")
        k3.metric("Student-course records", "29,228")

        if kmeans_scores_export is not None and not kmeans_scores_export.empty:
            fig = px.line(
                kmeans_scores_export,
                x="k",
                y="silhouette_score",
                markers=True,
                title="K-Means model selection: silhouette score by K",
            )
            st.plotly_chart(chart_layout(fig, 360), use_container_width=True)
        else:
            score_df = pd.DataFrame({
                "k": [2, 3, 4, 5, 6],
                "silhouette_score": [0.7117, 0.6470, 0.5953, 0.5559, 0.5164],
            })
            fig = px.line(score_df, x="k", y="silhouette_score", markers=True, title="K-Means model selection: silhouette score by K")
            st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

        profile_df = pd.DataFrame([
            {"Cluster": "High engagement", "Students": 20282, "Avg total clicks": 1888.88, "Avg interactions": 501.45, "Avg active days": 252.99, "Avg activity types": 9.26},
            {"Cluster": "Low engagement", "Students": 8946, "Avg total clicks": 144.74, "Avg interactions": 54.20, "Avg active days": 30.54, "Avg activity types": 5.86},
        ])
        st.dataframe(profile_df, use_container_width=True, hide_index=True)

        engagement_long = profile_df.melt(
            id_vars=["Cluster", "Students"],
            value_vars=["Avg total clicks", "Avg interactions", "Avg active days", "Avg activity types"],
            var_name="Feature",
            value_name="Average",
        )
        fig = px.bar(engagement_long, x="Feature", y="Average", color="Cluster", barmode="group", title="Behavioural profile of the two K-Means clusters")
        st.plotly_chart(chart_layout(fig, 410), use_container_width=True)

        outcome_df = pd.DataFrame([
            {"Cluster": "High engagement", "Outcome": "Distinction", "Count": 2909},
            {"Cluster": "High engagement", "Outcome": "Pass", "Count": 11314},
            {"Cluster": "High engagement", "Outcome": "Fail", "Count": 3373},
            {"Cluster": "High engagement", "Outcome": "Withdrawn", "Count": 2686},
            {"Cluster": "Low engagement", "Outcome": "Distinction", "Count": 115},
            {"Cluster": "Low engagement", "Outcome": "Pass", "Count": 1044},
            {"Cluster": "Low engagement", "Outcome": "Fail", "Count": 3305},
            {"Cluster": "Low engagement", "Outcome": "Withdrawn", "Count": 4482},
        ])
        fig = px.bar(outcome_df, x="Cluster", y="Count", color="Outcome", barmode="stack", title="Outcomes observed after K-Means clustering")
        st.plotly_chart(chart_layout(fig, 390), use_container_width=True)

        st.success(
            "Discovery: the low-engagement cluster contains 8,946 records and about 87% are Fail or Withdrawn. "
            "The high-engagement cluster contains 20,282 records and about 70% are Pass or Distinction."
        )
        st.caption(
            "Interpretation is associative, not causal. K-Means was fit without final-result labels; the strong post-hoc outcome difference shows that engagement structure aligns with academic risk."
        )

    else:
        st.markdown(
            """
            <div class="algo-header">
              <div class="left">
                <div class="algo-kicker">Density clustering</div>
                <div class="algo-title">DBSCAN</div>
                <div class="algo-copy">Research question: can density structure reveal an extreme behavioural subgroup or outlier pattern that broad partition clustering may hide?</div>
              </div>
              <div class="algo-badge">EPS = 0.90 · MINPTS = 10</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write(
            "DBSCAN groups points using density rather than a pre-specified number of clusters. "
            "It uses Eps (neighbourhood radius) and MinPts (minimum neighbours) and can label sparse observations as noise."
        )

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Best Eps", "0.90")
        b2.metric("MinPts", "10")
        b3.metric("Clusters", "2")
        b4.metric("Silhouette", "0.6327")

        if dbscan_parameters_export is not None and not dbscan_parameters_export.empty:
            param = dbscan_parameters_export.copy()
            fig = px.line(param, x="eps", y="silhouette", markers=True, title="DBSCAN parameter search")
            st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

        profile = pd.DataFrame([
            {"Group": "Main cluster", "Students": 28911, "Avg clicks": 1369.87, "Avg interactions": 368.54, "Avg active days": 186.92, "Avg activity types": 8.30},
            {"Group": "Extreme low-engagement cluster", "Students": 316, "Avg clicks": 2.32, "Avg interactions": 1.45, "Avg active days": 1.40, "Avg activity types": 1.00},
            {"Group": "Noise", "Students": 1, "Avg clicks": 39.00, "Avg interactions": 27.00, "Avg active days": 4.00, "Avg activity types": 1.00},
        ])
        st.dataframe(profile, use_container_width=True, hide_index=True)

        risk_outcomes = pd.DataFrame([
            {"Outcome": "Withdrawn", "Count": 224},
            {"Outcome": "Fail", "Count": 91},
            {"Outcome": "Pass", "Count": 1},
            {"Outcome": "Distinction", "Count": 0},
        ])
        fig = px.bar(risk_outcomes, x="Outcome", y="Count", color="Outcome", text_auto=True, title="Outcomes in DBSCAN's extreme low-engagement cluster")
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

        st.error(
            "High-risk subgroup: 316 students averaged only 2.32 clicks and 1.4 active days; 315 of 316 (99.68%) failed or withdrew."
        )
        st.markdown(
            """
            **Why this adds something beyond K-Means:** K-Means creates broad partitions of the full population. DBSCAN additionally identifies a compact density-defined subgroup with almost no engagement and can label isolated observations as noise.

            **Practical interpretation:** extremely low platform activity is a strong candidate for an early-warning screening signal. It is not proof that inactivity causes the outcome.
            """
        )


with tab_similarity:
    st.subheader("Similarity analysis: comparing student learning behaviour")
    st.markdown(
        '<div class="note">Cosine similarity measures the angle between engagement vectors. It focuses on the shape or proportion of behaviour rather than simply Euclidean distance.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="algo-header">
          <div class="left">
            <div class="algo-kicker">Similarity analysis</div>
            <div class="algo-title">Cosine similarity</div>
            <div class="algo-copy">Research question: do students with nearly identical proportional engagement profiles necessarily share the same final outcome?</div>
          </div>
          <div class="algo-badge">1,999,000 PAIRS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Experimental design")

    st.write(
        "A reproducible sample of 2,000 student profiles was selected. "
        "Each profile used log-transformed total clicks, interaction records, active days and number of activity types. "
        "Every unordered pair was compared, producing 1,999,000 cosine-similarity calculations."
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Students sampled", "2,000")
    s2.metric("Pairs compared", "1,999,000")
    s3.metric("Same-outcome mean", "0.9972")
    s4.metric("Different-outcome mean", "0.9952")

    sim_df = pd.DataFrame([
        {"Pair type": "Same final outcome", "Average cosine similarity": 0.9972},
        {"Pair type": "Different final outcome", "Average cosine similarity": 0.9952},
    ])
    fig = px.bar(
        sim_df,
        x="Pair type",
        y="Average cosine similarity",
        text="Average cosine similarity",
        range_y=[0.99, 1.0],
        title="Average cosine similarity by outcome agreement",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    st.plotly_chart(chart_layout(fig, 370), use_container_width=True)

    st.markdown("### Top-pair agreement")
    a1, a2 = st.columns(2)
    a1.metric("Top 100 pairs with same outcome", "47")
    a2.metric("Top-100 same-outcome rate", "47%")

    if cosine_pairs_export is not None and not cosine_pairs_export.empty:
        st.markdown("#### Most similar saved pairs")
        st.dataframe(cosine_pairs_export.head(25), use_container_width=True, hide_index=True)

    with st.expander("Cosine similarity formula and interpretation", expanded=True):
        st.latex(r"\cos(\theta)=\frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\|\mathbf{y}\|}")
        st.markdown(
            """
            - A value near **1** means the two engagement vectors point in almost the same direction.
            - It does **not** mean the students generated the same absolute number of interactions.
            - Because all four engagement features move together strongly in this dataset, many pairs have very high cosine similarity.
            """
        )

    st.warning(
        "Discovery: same-outcome pairs were only slightly more similar on average (0.9972 versus 0.9952), and only 47% of the 100 most similar pairs shared the same outcome. "
        "Therefore behavioural-shape similarity alone is not a reliable outcome predictor."
    )
    st.markdown(
        """
        This result complements the clustering results. Clustering shows that **engagement level** is strongly related to risk, while cosine similarity shows that the **relative shape of engagement** is much less discriminative. Two students can distribute their activity similarly but still finish with different outcomes.
        """
    )


with tab_explorer:
    st.subheader("Dataset explorer")
    st.markdown('<div class="note">Select a processed dataset, check its size and columns, preview and search its values, or download the full CSV.</div>', unsafe_allow_html=True)

    data_options = {
        "Student outcomes": (DATA_DIR / "student_outcomes.csv", "One record per student-course presentation with the final result label."),
        "Student activity": (DATA_DIR / "student_activity.csv", "Aggregated student-course activity rows. A student-course can occupy several rows—typically one per activity type."),
        "Daily activity": (DATA_DIR / "daily_activity.csv", "Daily aggregated activity rows produced by the preparation pipeline."),
    }
    available = {name: (path, desc) for name, (path, desc) in data_options.items() if path.exists()}
    if not available:
        st.warning("No processed CSV datasets were found.")
    else:
        chosen_name = st.selectbox("Dataset", list(available.keys()), key="explorer_dataset_choice")
        chosen_path, description = available[chosen_name]
        selected_df = read_csv(str(chosen_path))
        st.info(description)
        d1, d2, d3 = st.columns(3)
        d1.metric("Rows", f"{len(selected_df):,}")
        d2.metric("Columns", f"{len(selected_df.columns):,}")
        d3.metric("File size", f"{chosen_path.stat().st_size / (1024 * 1024):.2f} MB")
        safe_download_df(f"Download {chosen_path.name}", selected_df, chosen_path.name)

        st.markdown("#### Search and preview records")
        search_term = st.text_input("Search all columns", placeholder="For example: Pass, quiz, a module code or a student ID", key="dataset_search")
        n_preview = st.selectbox("Rows to preview", [10, 25, 50, 100, 250], index=2, key="dataset_preview_rows")
        view_df = selected_df
        if search_term.strip():
            search = search_term.strip()
            mask = selected_df.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False, regex=False)).any(axis=1)
            view_df = selected_df.loc[mask]
            st.caption(f"Matching rows: {len(view_df):,}")
        st.dataframe(view_df.head(n_preview), use_container_width=True, hide_index=True)

        st.markdown("#### Column quality check")
        column_info = pd.DataFrame({
            "Column": selected_df.columns.astype(str),
            "Data type": [str(selected_df[c].dtype) for c in selected_df.columns],
            "Non-null values": [int(selected_df[c].notna().sum()) for c in selected_df.columns],
            "Missing values": [int(selected_df[c].isna().sum()) for c in selected_df.columns],
            "Unique values": [int(selected_df[c].nunique(dropna=True)) for c in selected_df.columns],
        })
        st.dataframe(column_info, use_container_width=True, hide_index=True)
        safe_download_df("Download column quality report", column_info, f"{chosen_path.stem}_column_report.csv")

    st.markdown("#### Available analysis exports")
    export_names = [
        "outcome_activity_patterns.csv",
        "top_association_rules.csv",
        "benchmark_summary.csv",
        "classification_metrics.csv",
        "classification_feature_importance.csv",
        "ga_classification_metrics.csv",
        "ga_fitness_history.csv",
        "ga_confusion_matrix.csv",
        "ga_best_weights.csv",
        "kmeans_silhouette_scores.csv",
        "kmeans_cluster_profiles.csv",
        "kmeans_cluster_outcomes.csv",
        "dbscan_summary.csv",
        "dbscan_cluster_profiles.csv",
        "dbscan_parameter_search.csv",
        "cosine_similarity_summary.csv",
        "cosine_similarity_top_pairs.csv",
    ]
    export_rows = []
    for name in export_names:
        path = find_optional_file(name)
        if path:
            try:
                output_df = read_csv(str(path))
                export_rows.append({"File": name, "Status": "Available", "Rows": len(output_df), "Columns": len(output_df.columns), "Location": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)})
            except Exception:
                export_rows.append({"File": name, "Status": "Found but could not read", "Rows": "—", "Columns": "—", "Location": str(path)})
        else:
            export_rows.append({"File": name, "Status": "Not found (reference values may be shown in analysis tabs)", "Rows": "—", "Columns": "—", "Location": "—"})
    st.dataframe(pd.DataFrame(export_rows), use_container_width=True, hide_index=True)


with tab_synthesis:
    st.subheader("Research synthesis: what the complete project contributes")
    st.markdown(
        '<div class="note">This section integrates the mid-semester and end-semester work into one research narrative and separates empirical findings from interpretation.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="method-box">
          <div class="box-kicker">How to read this project</div>
          <div class="box-copy"><b>Question → Method → Evidence → Discovery → Limitation.</b> This structure is used throughout the dashboard so algorithm output is always tied back to the research problem rather than shown as an isolated metric.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Research questions and evidence")
    synthesis_df = pd.DataFrame([
        {
            "Research question": "Which learning activities frequently occur together?",
            "Method": "Apriori / FP-Growth",
            "Evidence": "41,319 frequent itemsets under the reported 2% support setting; rule shortlist includes high-lift Pass associations.",
            "Interpretation": "Certain resource combinations repeatedly co-occur with outcomes, but association is not causation.",
        },
        {
            "Research question": "Can an Apriori-family variant be implemented and independently validated?",
            "Method": "Dynamic Itemset Counting",
            "Evidence": "217 DIC frequent itemsets exactly matched 217 exact-count itemsets on the 100-transaction validation experiment.",
            "Interpretation": "The DIC logic is correct on the validation sample; the full implementation is computationally expensive.",
        },
        {
            "Research question": "Can engagement features predict outcome?",
            "Method": "Decision Tree / Logistic Regression",
            "Evidence": "Binary experiment: Decision Tree 82.26% accuracy; Logistic Regression 78.23%.",
            "Interpretation": "Aggregated activity contains substantial retrospective predictive information.",
        },
        {
            "Research question": "Can evolutionary search produce a working four-class classifier?",
            "Method": "Genetic Algorithm",
            "Evidence": "Fitness rose 0.3758 → 0.4459; test accuracy 50.27%, macro-F1 43.25%.",
            "Interpretation": "Evolutionary optimisation improved the population, but the chosen representation was weaker than the earlier supervised models.",
        },
        {
            "Research question": "What latent engagement groups exist?",
            "Method": "K-Means",
            "Evidence": "Best K=2, silhouette 0.7117; low-engagement cluster has ~87% Fail/Withdrawn.",
            "Interpretation": "Student engagement level strongly aligns with academic-risk structure.",
        },
        {
            "Research question": "Are there extreme density-defined risk groups?",
            "Method": "DBSCAN",
            "Evidence": "316 extremely inactive students; 99.68% Fail/Withdrawn; silhouette 0.6327.",
            "Interpretation": "Extreme inactivity is the clearest candidate risk signal found in this project.",
        },
        {
            "Research question": "Do behaviourally similar students necessarily have the same outcome?",
            "Method": "Cosine similarity",
            "Evidence": "Same-outcome mean 0.9972 vs different-outcome mean 0.9952; only 47/100 top pairs share an outcome.",
            "Interpretation": "Similarity in behavioural proportions is insufficient by itself to explain academic outcome.",
        },
    ])
    st.dataframe(synthesis_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="insight-box">
          <div class="box-kicker">Central empirical insight</div>
          <div class="box-copy"><b>Engagement level is a strong risk signal, but behavioural similarity is not equivalent to outcome similarity.</b> K-Means and DBSCAN show strong outcome separation by engagement level, while cosine similarity shows that highly similar engagement proportions can still lead to different outcomes.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Cross-method interpretation")
    st.success(
        "Central finding: engagement level is a strong risk signal, especially at the extreme low-engagement end, "
        "but engagement behaviour does not completely determine academic outcome."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="card"><div class="card-label">Strongest predictive evidence</div>'
            '<div class="card-title">Decision Tree</div>'
            '<div class="card-copy">82.26% recorded binary-classification accuracy. It captured nonlinear interactions between activity features better than the logistic baseline.</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="card"><div class="card-label">Strongest unsupervised risk evidence</div>'
            '<div class="card-title">DBSCAN extreme-risk cluster</div>'
            '<div class="card-copy">315 of 316 extremely inactive students failed or withdrew, giving the project its clearest intervention-oriented signal.</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="card"><div class="card-label">Important negative result</div>'
            '<div class="card-title">Cosine similarity</div>'
            '<div class="card-copy">Near-identical engagement proportions did not imply the same outcome, showing that behavioural similarity is not equivalent to academic similarity.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="limit-box">
          <div class="box-kicker">Research caution</div>
          <div class="box-copy">The project deliberately separates <b>prediction</b>, <b>association</b> and <b>causation</b>. Most engagement features are retrospective full-course summaries, so the dashboard does not claim that these models are already deployment-ready early-warning systems.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Methodological limitations")
    st.markdown(
        """
        1. **Retrospective features:** several analyses use engagement aggregated over the full course, so they should not be presented as proven early-warning models.
        2. **Association versus causation:** frequent patterns, lift, clusters and feature importance describe relationships in recorded data; they do not establish that a resource or click behaviour caused an outcome.
        3. **Different prediction tasks:** the earlier Decision Tree/Logistic Regression experiment is binary, while the GA experiment predicts four classes. Direct accuracy comparison must therefore be qualified.
        4. **DIC scalability:** correctness was independently validated on a controlled sample; the full PySpark implementation is expensive because many active candidates are repeatedly scanned.
        5. **Cosine concentration:** engagement features are strongly positively aligned, producing very high cosine values and reducing discriminatory power.
        6. **DBSCAN parameter sensitivity:** the extreme-risk subgroup depends on the standardisation and chosen Eps/MinPts configuration.
        """
    )

    st.markdown("### Practical contribution")
    st.write(
        "The project supports a future early-intervention architecture in which PySpark prepares engagement streams, "
        "unsupervised models identify unusual/low-engagement behaviour, and supervised models estimate outcome risk. "
        "A proper operational system should recompute features only from information available up to a chosen course week, "
        "validate across different presentations, and evaluate fairness and calibration before any student-facing intervention."
    )

    st.markdown("### Complete algorithm coverage")
    coverage = pd.DataFrame([
        {"Concept": "Big-data preparation", "Technique": "PySpark aggregation", "Status": "Completed"},
        {"Concept": "Frequent itemset mining", "Technique": "Apriori", "Status": "Completed"},
        {"Concept": "FP-tree mining", "Technique": "FP-Growth", "Status": "Completed"},
        {"Concept": "Apriori variant", "Technique": "Dynamic Itemset Counting", "Status": "Validated experiment"},
        {"Concept": "Classical classification", "Technique": "Decision Tree / Logistic Regression", "Status": "Completed"},
        {"Concept": "Evolutionary computing", "Technique": "Genetic Algorithm classifier", "Status": "Completed"},
        {"Concept": "Partition clustering", "Technique": "K-Means", "Status": "Completed"},
        {"Concept": "Density clustering", "Technique": "DBSCAN", "Status": "Completed"},
        {"Concept": "Similarity measure", "Technique": "Cosine similarity", "Status": "Completed"},
        {"Concept": "Interactive analytics", "Technique": "Streamlit + Plotly dashboard", "Status": "Completed"},
    ])
    st.dataframe(coverage, use_container_width=True, hide_index=True)


st.divider()
st.caption("OULAD InsightLab · Advanced Learning Analytics & Data Mining · Findings describe recorded data, not causal effects. Clicks are platform interactions, not a direct measure of learning quality.")
