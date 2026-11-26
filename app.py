"""EduPro Analytics — Demand & Revenue Intelligence Dashboard"""

import json
import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from components.data_loader import load_data
from components.data_preparation import prepare_data
from components.feature_engineering import engineer_features
from components.feature_importance import get_feature_importance

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EduPro Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.block-container { padding-top:1.4rem; padding-bottom:2.5rem; max-width:1400px; }
.hero {
    background: linear-gradient(135deg,#0F172A 0%,#1E1B4B 45%,#3730A3 80%,#4F46E5 100%);
    padding:1.8rem 2.2rem 1.4rem 2.2rem; border-radius:16px; margin-bottom:1.6rem;
    box-shadow:0 10px 30px rgba(79,70,229,.18);
}
.hero h1 { margin:0; font-size:2rem; font-weight:800; color:#fff; letter-spacing:-.03em; }
.hero .tagline { margin:.45rem 0 0 0; font-size:.95rem; color:#C7D2FE; }
.hero .pill {
    display:inline-block; margin-top:.7rem; background:rgba(255,255,255,.12);
    border:1px solid rgba(255,255,255,.25); border-radius:999px;
    padding:.22rem .85rem; font-size:.78rem; color:#E0E7FF; letter-spacing:.04em;
}
div[data-testid="stMetric"] {
    background:#fff; border:1px solid #E2E8F0; border-top:3px solid #4F46E5;
    border-radius:12px; padding:.85rem 1rem; box-shadow:0 2px 6px rgba(15,23,42,.05);
}
div[data-testid="stMetricLabel"] {
    font-size:.77rem; font-weight:700; color:#64748B; text-transform:uppercase; letter-spacing:.05em;
}
div[data-testid="stMetricValue"] { font-size:1.6rem; font-weight:800; color:#0F172A; }
.sec-badge {
    display:inline-flex; align-items:center; gap:.45rem;
    background:#EEF2FF; border:1px solid #C7D2FE; border-radius:8px;
    padding:.35rem .85rem; font-size:.82rem; font-weight:700;
    color:#3730A3; margin-bottom:.85rem; letter-spacing:.03em;
}
.pred-card {
    background:linear-gradient(135deg,#EEF2FF 0%,#fff 100%);
    border:1px solid #C7D2FE; border-left:5px solid #4F46E5;
    border-radius:14px; padding:1.3rem 1.6rem; margin:1rem 0;
}
.pred-label { font-size:.78rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.06em; color:#4338CA; margin-bottom:.2rem; }
.pred-value { font-size:2.2rem; font-weight:900; color:#1E1B4B; margin:0; }
.pred-meta  { font-size:.86rem; color:#475569; margin-top:.4rem; }
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem;
}
.sidebar-brand {
    background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 60%, #3730A3 100%);
    border-radius: 12px;
    padding: 1.05rem 1.1rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
}
.sidebar-brand .brand-eyebrow {
    font-size: .68rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: .12em; color: #A5B4FC; margin: 0 0 .25rem 0;
}
.sidebar-brand h3 {
    margin: 0; font-size: 1.12rem; font-weight: 800; color: #FFFFFF; letter-spacing: -.01em;
}
.sidebar-brand p {
    margin: .22rem 0 0 0; font-size: .78rem; color: #C7D2FE;
}
.nav-section-label {
    font-size: .7rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: .09em; color: #64748B; margin: .25rem 0 .45rem .2rem;
}
section[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: .55rem .85rem !important;
    border-radius: 8px !important;
    font-size: .89rem !important;
    box-shadow: none !important;
    transition: background-color .15s ease, color .15s ease !important;
}
section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
    background-color: transparent !important;
    border: none !important;
    border-left: 3px solid transparent !important;
    color: #334155 !important;
    font-weight: 500 !important;
}
section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
    background-color: #F1F5F9 !important;
    color: #0F172A !important;
}
section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background-color: #EEF2FF !important;
    border: none !important;
    border-left: 3px solid #4F46E5 !important;
    color: #3730A3 !important;
    font-weight: 700 !important;
}
.sidebar-stats-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: .55rem;
    margin-top: .5rem;
}
.sidebar-stat-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 9px;
    padding: .55rem .65rem;
}
.sidebar-stat-label {
    font-size: .66rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: .05em; color: #64748B; margin-bottom: .15rem;
}
.sidebar-stat-val {
    font-size: .98rem; font-weight: 800; color: #0F172A;
}
</style>
""", unsafe_allow_html=True)


# ── Helper utilities ──────────────────────────────────────────────────────────

@st.cache_data
def get_datasets(path):
    return load_data(path)


def load_model_file(target):
    path = f"models/{target}_models.joblib"
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass
    from main import run_pipeline
    run_pipeline()
    return joblib.load(path) if os.path.exists(path) else None


def load_feature_columns(target):
    path = f"models/{target}_feature_columns.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_dropdown_options():
    path = "models/dropdown_options.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def build_input_row(feature_columns, user_values):
    num_defaults = {col: np.nan for col in feature_columns}
    row = {**num_defaults, **user_values}
    return pd.DataFrame([row])[feature_columns]


def section_badge(icon, label):
    st.markdown(f'<div class="sec-badge">{icon} {label}</div>', unsafe_allow_html=True)


def altair_hbar(df, x_field, y_field, color="#4F46E5", height=300, tooltip=None):
    tts = tooltip or [x_field, y_field]
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, color=color)
        .encode(x=alt.X(f"{x_field}:Q"), y=alt.Y(f"{y_field}:N", sort="-x"), tooltip=tts)
        .properties(height=height)
    )


def predict_all(models, feature_columns, user_vals):
    input_df = build_input_row(feature_columns, user_vals)
    return {name: float(pipe.predict(input_df)[0]) for name, pipe in models.items()}


# ── Shared prediction UI (defined BEFORE section routing) ────────────────────

def render_prediction_module(target, title, subtitle, unit_label, is_currency, key_prefix):
    section_badge("⚡", title)
    st.caption(subtitle)

    models = load_model_file(target)
    feature_cols = load_feature_columns(target)

    if not models:
        st.warning("Trained models not found. Run `python main.py` first.")
        return

    with st.container(border=True):
        c1, c2 = st.columns(2, gap="large")
        cats  = dropdown_opts.get("CourseCategory", sorted(data["CourseCategory"].dropna().unique().tolist()))
        lvls  = dropdown_opts.get("CourseLevel",    sorted(data["CourseLevel"].dropna().unique().tolist()))
        types = dropdown_opts.get("CourseType",     sorted(data["CourseType"].dropna().unique().tolist()))

        with c1:
            category = st.selectbox("Course Category", cats,  key=f"{key_prefix}_cat")
            level    = st.selectbox("Course Level",    lvls,  key=f"{key_prefix}_lvl")
            ctype    = st.selectbox("Course Type",     types, key=f"{key_prefix}_type")
            price    = st.number_input("Course Price ($)", min_value=0.0, value=150.0, step=25.0, key=f"{key_prefix}_price")
        with c2:
            duration = st.number_input("Duration (hours)", min_value=1.0, value=25.0, step=1.0, key=f"{key_prefix}_dur")
            rating   = st.slider("Course Rating",     1.0, 5.0, 3.8, 0.1, key=f"{key_prefix}_rat")
            exp      = st.number_input("Instructor Experience (yrs)", min_value=0, value=6, step=1, key=f"{key_prefix}_exp")
            t_rating = st.slider("Instructor Rating", 1.0, 5.0, 3.8, 0.1, key=f"{key_prefix}_trat")

        sel_model = st.selectbox("Primary Model", list(models.keys()), key=f"{key_prefix}_model")
        clicked   = st.button(f"Run {unit_label} Forecast", type="primary",
                              use_container_width=True, key=f"{key_prefix}_btn")

    if clicked:
        if not feature_cols:
            st.error("Feature columns file not found. Re-run `python main.py`.")
            return
        user_vals = {
            "CoursePrice": price, "CourseDuration": duration, "CourseRating": rating,
            "YearsOfExperience": float(exp), "TeacherRating": t_rating,
            "Teacher_Rating_Score": t_rating,
            "Month": pd.Timestamp.now().month, "Year": pd.Timestamp.now().year,
            "CourseCategory": category, "CourseLevel": level, "CourseType": ctype,
        }
        all_preds = predict_all(models, feature_cols, user_vals)
        primary   = max(0.0, all_preds[sel_model])
        fmt       = f"${primary:,.2f}" if is_currency else f"{int(round(primary)):,} enrollments / month"

        st.markdown(
            f'<div class="pred-card">'
            f'<div class="pred-label">Predicted Monthly {unit_label} &middot; {sel_model}</div>'
            f'<div class="pred-value">{fmt}</div>'
            f'<div class="pred-meta">Category: <b>{category}</b> &nbsp;&middot;&nbsp; Level: <b>{level}</b>'
            f' &nbsp;&middot;&nbsp; Type: <b>{ctype}</b> &nbsp;&middot;&nbsp; Price: <b>${price:,.0f}</b>'
            f' &nbsp;&middot;&nbsp; Duration: <b>{duration:.0f} hrs</b>'
            f' &nbsp;&middot;&nbsp; Instructor exp: <b>{exp} yrs</b></div></div>',
            unsafe_allow_html=True,
        )

        comp_df = pd.DataFrame(
            [{"Model": k, "Prediction": max(0.0, v)} for k, v in all_preds.items()]
        ).sort_values("Prediction", ascending=False)

        with st.expander("Compare all 5 models", expanded=True):
            cc, ct = st.columns([3, 2])
            with cc:
                st.altair_chart(
                    alt.Chart(comp_df).mark_bar(cornerRadiusEnd=6, color="#4F46E5")
                    .encode(x=alt.X("Prediction:Q", title=unit_label),
                            y=alt.Y("Model:N", sort="-x", title=""),
                            tooltip=["Model", alt.Tooltip("Prediction:Q", format=",.2f")])
                    .properties(height=220), use_container_width=True)
            with ct:
                st.dataframe(comp_df, use_container_width=True, hide_index=True)


# ── Future attractiveness engine (also defined before routing) ────────────────

@st.cache_data
def compute_future_attractiveness(course_data, _ignored):
    cd = course_data.copy().sort_values(["CourseID", "YearMonth"])

    def slope(series):
        s = series.dropna()
        if len(s) < 2:
            return 0.0
        x = np.arange(len(s), dtype=float)
        return float(np.polyfit(x, s.values.astype(float), 1)[0])

    enr_slope = cd.groupby("CourseID")["Enrollment_Count"].apply(lambda s: slope(s.tail(3))).rename("Enr_Slope")
    rev_slope = cd.groupby("CourseID")["Course_Revenue"].apply(lambda s: slope(s.tail(3))).rename("Rev_Slope")

    latest  = cd.sort_values("YearMonth").groupby("CourseID").last().reset_index()
    summary = (
        latest[["CourseID", "CourseName", "CourseCategory", "CourseLevel",
                "CourseType", "CoursePrice", "CourseRating", "Enrollment_Count", "Course_Revenue"]]
        .join(enr_slope, on="CourseID")
        .join(rev_slope, on="CourseID")
    )
    if "TeacherRating" in latest.columns:
        summary["TeacherRating"] = latest["TeacherRating"].values
        summary["Quality"] = (summary["CourseRating"] + summary["TeacherRating"]) / 2
    else:
        summary["Quality"] = summary["CourseRating"]

    def zscore(col):
        s = summary[col]
        std = s.std()
        return (s - s.mean()) / std if std > 0 else s * 0

    summary["z_demand"]  = zscore("Enr_Slope")
    summary["z_revenue"] = zscore("Rev_Slope")
    summary["z_quality"] = zscore("Quality")
    summary["Attractiveness_Score"] = (
        0.40 * summary["z_demand"] + 0.40 * summary["z_revenue"] + 0.20 * summary["z_quality"]
    )
    mn, mx = summary["Attractiveness_Score"].min(), summary["Attractiveness_Score"].max()
    summary["Score_100"] = ((summary["Attractiveness_Score"] - mn) / (mx - mn + 1e-9) * 100).round(1)
    summary["Demand_Trend"]  = summary["Enr_Slope"].apply(lambda v: "Up Growing" if v > 0.05 else ("Down Declining" if v < -0.05 else "Stable"))
    summary["Revenue_Trend"] = summary["Rev_Slope"].apply(lambda v: "Up Growing" if v > 0.5  else ("Down Declining" if v < -0.5  else "Stable"))
    summary["Tier"] = summary["Score_100"].apply(
        lambda s: "High Potential" if s >= 60 else ("Watch List" if s >= 35 else "Low Priority")
    )
    return summary.sort_values("Score_100", ascending=False).reset_index(drop=True)


# ── Data loading ──────────────────────────────────────────────────────────────

file_path = "data/EduPro_Dataset.xlsx"
if not os.path.exists(file_path):
    st.error("Dataset not found. Place `EduPro_Dataset.xlsx` in the `data/` folder.")
    st.stop()

try:
    datasets = get_datasets(file_path)
    cleaned, course_data = prepare_data(datasets)
    users    = cleaned["Users"]
    data     = engineer_features(course_data)
except Exception as err:
    st.error(f"Could not prepare dataset: {err}")
    st.stop()

dropdown_opts = load_dropdown_options()
courses_df    = cleaned["Courses"]
future_df     = compute_future_attractiveness(course_data, None)

# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🎓 EduPro Intelligence Platform</h1>
    <div class="tagline">
        Predictive intelligence that moves EduPro from reactive reporting to proactive planning —
        forecasting which courses will attract enrollments and generate revenue in the future.
    </div>
    <span class="pill">📡 2025 Data &nbsp;·&nbsp; 10,000 Transactions &nbsp;·&nbsp; 5 ML Models &nbsp;·&nbsp; Live Scenario Forecasting</span>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand-eyebrow">Analytics Suite</div>
        <h3>EduPro Platform</h3>
        <p>Demand &amp; Revenue Intelligence</p>
    </div>
    <div class="nav-section-label">Workspace</div>
    """, unsafe_allow_html=True)

    NAV_ITEMS = [
        "Overview",
        "Future Course Attractiveness",
        "Course Demand Prediction",
        "Revenue Forecast",
        "Feature Importance",
        "Category Comparison",
        "User Demographics",
        "Model Evaluation",
    ]
    if "section" not in st.session_state:
        st.session_state.section = "Overview"

    for item in NAV_ITEMS:
        is_active = st.session_state.section == item
        if st.button(
            item,
            key=f"nav_{item}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.section = item
            st.rerun()

    section = st.session_state.section

    st.divider()
    top_tier = (future_df["Tier"] == "High Potential").sum()
    total_rev = course_data["Course_Revenue"].sum()
    st.markdown(
        f"""
        <div class="nav-section-label">Dataset Snapshot</div>
        <div class="sidebar-stats-grid">
            <div class="sidebar-stat-box">
                <div class="sidebar-stat-label">Courses</div>
                <div class="sidebar-stat-val">{course_data['CourseID'].nunique()}</div>
            </div>
            <div class="sidebar-stat-box">
                <div class="sidebar-stat-label">Learners</div>
                <div class="sidebar-stat-val">{users['UserID'].nunique():,}</div>
            </div>
            <div class="sidebar-stat-box">
                <div class="sidebar-stat-label">Revenue</div>
                <div class="sidebar-stat-val">${total_rev:,.0f}</div>
            </div>
            <div class="sidebar-stat-box">
                <div class="sidebar-stat-label">High Potential</div>
                <div class="sidebar-stat-val">{top_tier}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════

if section == "Overview":
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Courses",       course_data["CourseID"].nunique())
    k2.metric("Learners",      f"{users['UserID'].nunique():,}")
    k3.metric("Enrollments",   f"{len(cleaned['Transactions']):,}")
    k4.metric("Instructors",   cleaned["Teachers"]["TeacherID"].nunique())
    k5.metric("Gross Revenue", f"${course_data['Course_Revenue'].sum():,.0f}")

    st.markdown("")
    col_l, col_r = st.columns([3, 2], gap="large")
    with col_l:
        with st.container(border=True):
            section_badge("📈", "Monthly Trend")
            monthly = (
                course_data
                .assign(Month=course_data["YearMonth"].dt.strftime("%Y-%m"))
                .groupby("Month", as_index=False)
                .agg(Enrollments=("Enrollment_Count", "sum"), Revenue=("Course_Revenue", "sum"))
            )
            metric_pick = st.radio("Show", ["Revenue", "Enrollments"], horizontal=True, label_visibility="collapsed")
            area = (
                alt.Chart(monthly)
                .mark_area(
                    line={"color": "#4F46E5", "strokeWidth": 2.5},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[alt.GradientStop(color="rgba(79,70,229,.35)", offset=0),
                               alt.GradientStop(color="rgba(79,70,229,.02)", offset=1)],
                        x1=1, x2=1, y1=1, y2=0,
                    ),
                )
                .encode(
                    x=alt.X("Month:N", title="Month"),
                    y=alt.Y(f"{metric_pick}:Q", title=metric_pick),
                    tooltip=["Month", "Enrollments", alt.Tooltip("Revenue:Q", format="$,.2f")],
                )
                .properties(height=290)
            )
            st.altair_chart(area, use_container_width=True)

    with col_r:
        with st.container(border=True):
            section_badge("💵", "Revenue by Category")
            cat_rev = (
                course_data.groupby("CourseCategory", as_index=False)["Course_Revenue"]
                .sum().sort_values("Course_Revenue", ascending=False)
            )
            st.altair_chart(
                alt.Chart(cat_rev).mark_bar(cornerRadiusEnd=5, color="#4F46E5")
                .encode(x=alt.X("Course_Revenue:Q", title="Revenue ($)"),
                        y=alt.Y("CourseCategory:N", sort="-x", title=""),
                        tooltip=["CourseCategory", alt.Tooltip("Course_Revenue:Q", format="$,.2f")])
                .properties(height=330), use_container_width=True
            )

    with st.expander("Browse raw course-month records"):
        st.dataframe(course_data.head(30), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# FUTURE COURSE ATTRACTIVENESS
# ════════════════════════════════════════════════════════════════════════════════

elif section == "Future Course Attractiveness":
    section_badge("🔮", "Future Course Attractiveness — Proactive Intelligence")
    st.markdown(
        "> **Which courses will attract enrollments and generate revenue in the future?**\n>\n"
        "> Each course is scored on three forward-looking dimensions and blended into a single\n"
        "> **Attractiveness Score (0–100)** — ranking where to focus curriculum investment,\n"
        "> marketing spend, and instructor hiring ahead of the next cycle."
    )

    with st.expander("How the score is calculated", expanded=False):
        ca, cb, cc = st.columns(3)
        ca.markdown("**📈 Demand Momentum (40%)**\n\nTrailing 3-month enrolment trend slope. Positive = gaining learners.")
        cb.markdown("**💰 Revenue Momentum (40%)**\n\nTrailing 3-month revenue trend slope. Paid courses with rising revenue rank highest.")
        cc.markdown("**⭐ Quality Signal (20%)**\n\nAverage of Course + Instructor rating. Quality sustains repeat enrolments.")

    high_df  = future_df[future_df["Tier"] == "High Potential"]
    watch_df = future_df[future_df["Tier"] == "Watch List"]
    low_df   = future_df[future_df["Tier"] == "Low Priority"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("High Potential Courses", len(high_df))
    k2.metric("Watch List Courses",     len(watch_df))
    k3.metric("Low Priority Courses",   len(low_df))
    k4.metric("Top Scorer",             future_df.iloc[0]["CourseName"])

    st.markdown("")
    tab1, tab2, tab3, tab4 = st.tabs(["🏆 Course Ranking", "🫧 Opportunity Bubble", "📊 Category Heat", "📈 Demand Trends"])

    with tab1:
        col_f, col_t = st.columns([2, 1], gap="large")
        with col_f:
            filter_tier = st.multiselect(
                "Filter by Tier",
                ["High Potential", "Watch List", "Low Priority"],
                default=["High Potential", "Watch List", "Low Priority"],
            )
            filter_cat = st.multiselect("Filter by Category", sorted(future_df["CourseCategory"].unique().tolist()), default=[])
        with col_t:
            sort_by = st.selectbox("Sort by", ["Score_100", "Enrollment_Count", "Course_Revenue", "Quality"])

        display = future_df[future_df["Tier"].isin(filter_tier)].copy()
        if filter_cat:
            display = display[display["CourseCategory"].isin(filter_cat)]
        display = display.sort_values(sort_by, ascending=False)

        tier_colors = {"High Potential": "#10B981", "Watch List": "#F59E0B", "Low Priority": "#EF4444"}

        score_chart = (
            alt.Chart(display.head(20))
            .mark_bar(cornerRadiusEnd=7)
            .encode(
                x=alt.X("Score_100:Q", scale=alt.Scale(domain=[0, 100]), title="Attractiveness Score (0–100)"),
                y=alt.Y("CourseName:N", sort="-x", title=""),
                color=alt.Color("Tier:N",
                    scale=alt.Scale(domain=list(tier_colors.keys()), range=list(tier_colors.values())),
                    legend=alt.Legend(title="Tier")),
                tooltip=["CourseName", "CourseCategory", "CourseLevel",
                         alt.Tooltip("Score_100:Q", title="Score"),
                         "Demand_Trend", "Revenue_Trend",
                         alt.Tooltip("CourseRating:Q", format=".2f")],
            )
            .properties(height=max(300, len(display.head(20)) * 22))
        )
        st.altair_chart(score_chart, use_container_width=True)

        show_cols = ["CourseName", "CourseCategory", "CourseLevel", "CourseType",
                     "Score_100", "Demand_Trend", "Revenue_Trend", "CourseRating",
                     "Enrollment_Count", "Course_Revenue", "Tier"]
        st.dataframe(
            display[show_cols].rename(columns={
                "Score_100": "Score /100", "CourseRating": "Rating",
                "Enrollment_Count": "Recent Enr.", "Course_Revenue": "Recent Rev. ($)",
            }),
            use_container_width=True, hide_index=True,
        )

    with tab2:
        st.markdown("**Opportunity Bubble: Score vs Revenue (bubble size = enrolments)**")
        bubble = (
            alt.Chart(future_df).mark_circle(opacity=0.82)
            .encode(
                x=alt.X("Score_100:Q", title="Attractiveness Score (0–100)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Course_Revenue:Q", title="Recent Monthly Revenue ($)"),
                size=alt.Size("Enrollment_Count:Q", title="Enrolments", scale=alt.Scale(range=[60, 1200])),
                color=alt.Color("Tier:N",
                    scale=alt.Scale(domain=["High Potential", "Watch List", "Low Priority"],
                                    range=["#10B981", "#F59E0B", "#EF4444"])),
                tooltip=["CourseName", "CourseCategory",
                         alt.Tooltip("Score_100:Q", title="Score"),
                         alt.Tooltip("Course_Revenue:Q", format="$,.2f"),
                         "Enrollment_Count", "Demand_Trend", "Revenue_Trend"],
            )
            .properties(height=440)
        )
        st.altair_chart(bubble, use_container_width=True)
        st.caption("Top-right = high score + high revenue: invest and scale. High score + low revenue = growth candidate (consider paid tier). Low score + low revenue = review or retire.")

    with tab3:
        st.markdown("**Average Attractiveness Score by Category and Level**")
        heat_df = (
            future_df.groupby(["CourseCategory", "CourseLevel"], as_index=False)["Score_100"]
            .mean().round(1)
        )
        heat = (
            alt.Chart(heat_df).mark_rect(cornerRadius=4)
            .encode(
                x=alt.X("CourseLevel:N", title="Level"),
                y=alt.Y("CourseCategory:N", title="Category"),
                color=alt.Color("Score_100:Q", title="Avg Score", scale=alt.Scale(scheme="blues")),
                tooltip=["CourseCategory", "CourseLevel", alt.Tooltip("Score_100:Q", title="Avg Score")],
            )
            .properties(height=380)
        )
        text_layer = (
            alt.Chart(heat_df).mark_text(fontSize=11, fontWeight="bold")
            .encode(
                x="CourseLevel:N", y="CourseCategory:N",
                text=alt.Text("Score_100:Q", format=".1f"),
                color=alt.condition(alt.datum.Score_100 > 65, alt.value("white"), alt.value("#1E1B4B")),
            )
        )
        st.altair_chart(heat + text_layer, use_container_width=True)

    with tab4:
        st.markdown("**Monthly Enrolment Trend — Top 10 High-Potential Courses**")
        top10 = future_df[future_df["Tier"] == "High Potential"]["CourseID"].head(10).tolist()
        trend_data = (
            course_data[course_data["CourseID"].isin(top10)]
            .assign(Month=course_data["YearMonth"].dt.strftime("%Y-%m"))
            .groupby(["Month", "CourseName"], as_index=False)["Enrollment_Count"].sum()
        )
        line = (
            alt.Chart(trend_data).mark_line(point=True, strokeWidth=2)
            .encode(
                x=alt.X("Month:N", title="Month"),
                y=alt.Y("Enrollment_Count:Q", title="Enrolments"),
                color=alt.Color("CourseName:N", title="Course"),
                tooltip=["Month", "CourseName", "Enrollment_Count"],
            )
            .properties(height=380)
        )
        st.altair_chart(line, use_container_width=True)
        st.caption("These courses are signalled as most likely to sustain and grow enrolments in the next planning period.")


# ════════════════════════════════════════════════════════════════════════════════
# COURSE DEMAND PREDICTION
# ════════════════════════════════════════════════════════════════════════════════

elif section == "Course Demand Prediction":
    render_prediction_module(
        "Enrollment_Count",
        "Live Course Demand Prediction",
        "Simulate monthly enrolments based on pricing, duration, level and instructor profile.",
        "Enrollment Count", False, "dem",
    )


# ════════════════════════════════════════════════════════════════════════════════
# REVENUE FORECAST
# ════════════════════════════════════════════════════════════════════════════════

elif section == "Revenue Forecast":
    render_prediction_module(
        "Course_Revenue",
        "Live Revenue Forecast",
        "Forecast monthly gross revenue and compare predictions across all trained models.",
        "Course Revenue", True, "rev",
    )

    with st.container(border=True):
        section_badge("📈", "Historical Revenue Trends by Category")
        all_cats = sorted(course_data["CourseCategory"].dropna().unique().tolist())
        sel_cats = st.multiselect("Filter categories", all_cats, default=all_cats[:5])
        mrev = (
            course_data[course_data["CourseCategory"].isin(sel_cats)]
            .assign(Month=course_data["YearMonth"].dt.strftime("%Y-%m"))
            .groupby(["Month", "CourseCategory"], as_index=False)["Course_Revenue"].sum()
        )
        if not mrev.empty:
            st.altair_chart(
                alt.Chart(mrev).mark_line(point=True, strokeWidth=2.2)
                .encode(
                    x=alt.X("Month:N", title="Month"),
                    y=alt.Y("Course_Revenue:Q", title="Revenue ($)"),
                    color=alt.Color("CourseCategory:N", title="Category"),
                    tooltip=["Month", "CourseCategory", alt.Tooltip("Course_Revenue:Q", format="$,.2f")],
                ).properties(height=340), use_container_width=True
            )


# ════════════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE
# ════════════════════════════════════════════════════════════════════════════════

elif section == "Feature Importance":
    section_badge("🔍", "Feature Importance Explorer")
    st.caption("Understand which attributes the ML models rely on most when predicting demand and revenue.")

    with st.container(border=True):
        fc1, fc2 = st.columns(2)
        with fc1:
            target = st.selectbox("Prediction Target", ["Course_Revenue", "Enrollment_Count"])
        mdls = load_model_file(target)
        if not mdls:
            st.warning("Train the models first.")
        else:
            with fc2:
                sel = st.selectbox("Model", list(mdls.keys()))
            try:
                imp   = get_feature_importance(mdls[sel])
                top_n = st.slider("Top N features", 5, len(imp), min(12, len(imp)))
                top   = imp.head(top_n)
                cl, cr = st.columns([3, 2], gap="large")
                with cl:
                    st.altair_chart(
                        alt.Chart(top).mark_bar(cornerRadiusEnd=5, color="#4F46E5")
                        .encode(x=alt.X("Importance:Q", title="Importance / |Coef|"),
                                y=alt.Y("Feature:N", sort="-x", title=""),
                                tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")])
                        .properties(height=max(260, top_n * 26)), use_container_width=True
                    )
                with cr:
                    st.dataframe(top, use_container_width=True, hide_index=True)
            except ValueError as e:
                st.warning(str(e))


# ════════════════════════════════════════════════════════════════════════════════
# CATEGORY COMPARISON
# ════════════════════════════════════════════════════════════════════════════════

elif section == "Category Comparison":
    section_badge("📂", "Category-Level Demand and Revenue Comparison")

    cat_sum = (
        course_data.groupby("CourseCategory", as_index=False)
        .agg(Enrollments=("Enrollment_Count", "sum"), Revenue=("Course_Revenue", "sum"),
             Avg_Price=("CoursePrice", "mean"), Avg_Rating=("CourseRating", "mean"))
        .sort_values("Revenue", ascending=False)
    )

    c1, c2 = st.columns(2, gap="large")
    for col, field, color, label in [
        (c1, "Revenue",     "#4F46E5", "Total Revenue by Category ($)"),
        (c2, "Enrollments", "#0EA5E9", "Total Enrollments by Category"),
    ]:
        with col:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.altair_chart(altair_hbar(cat_sum, field, "CourseCategory", color=color,
                                height=320, tooltip=["CourseCategory", field]), use_container_width=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        with st.container(border=True):
            st.markdown("**Revenue by Level**")
            lvl = course_data.groupby("CourseLevel", as_index=False).agg(
                Revenue=("Course_Revenue", "sum"), Enrollments=("Enrollment_Count", "sum"))
            st.altair_chart(
                alt.Chart(lvl).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#6366F1")
                .encode(x=alt.X("CourseLevel:N", sort="-y"), y="Revenue:Q",
                        tooltip=["CourseLevel", alt.Tooltip("Revenue:Q", format="$,.2f"), "Enrollments"])
                .properties(height=240), use_container_width=True
            )
    with c4:
        with st.container(border=True):
            st.markdown("**Enrollments: Free vs Paid**")
            typ = course_data.groupby("CourseType", as_index=False).agg(
                Enrollments=("Enrollment_Count", "sum"), Revenue=("Course_Revenue", "sum"))
            st.altair_chart(
                alt.Chart(typ).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(x="CourseType:N", y="Enrollments:Q",
                        color=alt.Color("CourseType:N", legend=None,
                                        scale=alt.Scale(range=["#10B981", "#4F46E5"])),
                        tooltip=["CourseType", "Enrollments", alt.Tooltip("Revenue:Q", format="$,.2f")])
                .properties(height=240), use_container_width=True
            )

    with st.expander("Full Category Summary Table", expanded=True):
        st.dataframe(cat_sum, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# USER DEMOGRAPHICS
# ════════════════════════════════════════════════════════════════════════════════

elif section == "User Demographics":
    section_badge("👥", "Learner Demographic Analysis")

    age = pd.to_numeric(users["Age"], errors="coerce")
    k1, k2, k3 = st.columns(3)
    k1.metric("Unique Learners", f"{users['UserID'].nunique():,}")
    k2.metric("Average Age",     f"{age.mean():.1f} yrs" if age.notna().any() else "N/A")
    k3.metric("Female Learners", f"{(users['Gender'] == 'Female').mean() * 100:.1f}%")

    st.markdown("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Age Distribution**")
            ad = age.dropna().astype(int).value_counts().sort_index().reset_index()
            ad.columns = ["Age", "Learners"]
            st.altair_chart(
                alt.Chart(ad).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#4F46E5")
                .encode(x=alt.X("Age:O"), y="Learners:Q", tooltip=["Age", "Learners"])
                .properties(height=270), use_container_width=True
            )
    with c2:
        with st.container(border=True):
            st.markdown("**Gender Distribution**")
            gd = users["Gender"].fillna("Unknown").value_counts().reset_index()
            gd.columns = ["Gender", "Learners"]
            st.altair_chart(
                alt.Chart(gd).mark_arc(innerRadius=58)
                .encode(theta="Learners:Q",
                        color=alt.Color("Gender:N", scale=alt.Scale(range=["#4F46E5", "#0EA5E9"])),
                        tooltip=["Gender", "Learners"])
                .properties(height=270), use_container_width=True
            )

    with st.expander("Browse Learner Directory"):
        st.dataframe(users.head(200), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# MODEL EVALUATION
# ════════════════════════════════════════════════════════════════════════════════

elif section == "Model Evaluation":
    section_badge("📐", "Model Benchmarking and Error Metrics")

    target = st.selectbox("Evaluation Target", ["Course_Revenue", "Enrollment_Count"])
    path   = f"models/{target}_evaluation.csv"

    if not os.path.exists(path):
        st.warning("Run `python main.py` to generate evaluation results.")
    else:
        ev   = pd.read_csv(path)
        best = ev.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Model", best["Model"].replace(" Regressor", "").replace(" Regression", ""))
        k2.metric("Best RMSE",  f"{best['RMSE']:.2f}")
        k3.metric("Best MAE",   f"{best['MAE']:.2f}")
        k4.metric("Best R2",    f"{best['R2 Score']:.4f}")

        st.markdown("")
        c1, c2, c3 = st.columns(3, gap="medium")
        for col, metric, color in [
            (c1, "RMSE",     "#EF4444"),
            (c2, "MAE",      "#F59E0B"),
            (c3, "R2 Score", "#10B981"),
        ]:
            with col:
                with st.container(border=True):
                    st.markdown(f"**{metric}**")
                    st.altair_chart(
                        alt.Chart(ev).mark_bar(cornerRadiusEnd=5, color=color)
                        .encode(
                            x=alt.X(f"{metric}:Q"),
                            y=alt.Y("Model:N", sort="-x" if metric == "R2 Score" else "x"),
                            tooltip=["Model", alt.Tooltip(f"{metric}:Q", format=".4f")],
                        ).properties(height=230), use_container_width=True
                    )

        with st.container(border=True):
            st.markdown("**Full Benchmark Table**")
            st.dataframe(ev, use_container_width=True, hide_index=True)
