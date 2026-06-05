import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Employee Absenteeism Analytics",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# SHARED CHART STYLE HELPER
# ============================================================

AXIS_STYLE = dict(
    color="#1B2A4A",
    tickfont=dict(color="#374151", size=12),
    title_font=dict(color="#1B2A4A", size=13),
    linecolor="#D1D5DB",
    gridcolor="#F3F4F6",
    showgrid=True,
)

def apply_chart_style(fig, title="", height=320):
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="DM Sans", color="#1B2A4A", size=12),
        title=dict(text=title, font=dict(size=14, color="#1B2A4A")),
        margin=dict(t=50, b=40, l=10, r=10),
        height=height,
        showlegend=False,
        coloraxis_showscale=False,
    )
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)
    return fig

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    /* Import fonts */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Hide Streamlit default header */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Main background */
    .stApp {
        background-color: #F7F8FC;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1B2A4A;
    }
    [data-testid="stSidebar"] * {
        color: #E8EDF5 !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        font-size: 15px;
        padding: 6px 0;
    }

    /* KPI cards */
    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        border-left: 4px solid #2563EB;
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 28px;
        font-weight: 700;
        color: #1B2A4A;
        line-height: 1;
    }
    .kpi-sub {
        font-size: 12px;
        color: #9CA3AF;
        margin-top: 4px;
    }

    /* Section headers */
    .section-title {
        font-family: 'DM Serif Display', serif;
        font-size: 22px;
        color: #1B2A4A;
        margin-bottom: 4px;
    }
    .section-sub {
        font-size: 13px;
        color: #6B7280;
        margin-bottom: 20px;
    }

    /* Risk badge */
    .risk-low {
        background: #D1FAE5; color: #065F46;
        padding: 6px 16px; border-radius: 20px;
        font-weight: 600; font-size: 14px; display: inline-block;
    }
    .risk-medium {
        background: #FEF3C7; color: #92400E;
        padding: 6px 16px; border-radius: 20px;
        font-weight: 600; font-size: 14px; display: inline-block;
    }
    .risk-high {
        background: #FEE2E2; color: #991B1B;
        padding: 6px 16px; border-radius: 20px;
        font-weight: 600; font-size: 14px; display: inline-block;
    }

    /* Prediction result box */
    .result-box {
        background: white;
        border-radius: 14px;
        padding: 28px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        text-align: center;
        margin-top: 16px;
    }
    .result-hours {
        font-size: 52px;
        font-weight: 700;
        color: #2563EB;
        line-height: 1;
    }
    .result-label {
        font-size: 14px;
        color: #6B7280;
        margin-top: 6px;
    }

    /* Input section cards */
    .input-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
        margin-bottom: 16px;
    }
    .input-card-title {
        font-weight: 600;
        font-size: 13px;
        color: #2563EB;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 12px;
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid #E5E7EB;
        margin: 24px 0;
    }

    /* Chart containers */
    .chart-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }

    /* Insight box */
    .insight-box {
        background: #EFF6FF;
        border-left: 3px solid #2563EB;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        font-size: 13px;
        color: #1E3A5F;
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL + SCALER
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load("absenteeism_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

@st.cache_data
def load_data():
    df = pd.read_csv("Absenteeism_at_work.csv", sep=";")
    df.columns = df.columns.str.strip()
    df.rename(columns={
        "Height": "Height_cm",
        "Weight": "Weight_kgs",
        "Son": "Number of Sons",
        "Pet": "Number of Pets",
        "Service time": "Service time in years",
        "Age": "Age_years",
        "Distance from Residence to Work": "Distance from Residence to Work(kms)",
        "Work load Average/day": "Work load Average per day",
    }, inplace=True)
    return df

try:
    model, scaler = load_model()
    model_loaded = True
except:
    model_loaded = False

try:
    df = load_data()
    data_loaded = True
except:
    data_loaded = False

# ============================================================
# HELPER MAPPINGS
# ============================================================

REASON_MAP = {
    0: "No reason recorded",
    1: "Infectious & parasitic diseases",
    2: "Neoplasms",
    3: "Blood & immune diseases",
    4: "Endocrine/metabolic diseases",
    5: "Mental & behavioural disorders",
    6: "Nervous system diseases",
    7: "Eye diseases",
    8: "Ear diseases",
    9: "Circulatory system diseases",
    10: "Respiratory diseases",
    11: "Digestive system diseases",
    12: "Skin diseases",
    13: "Musculoskeletal diseases",
    14: "Genitourinary diseases",
    15: "Pregnancy & childbirth",
    16: "Perinatal conditions",
    17: "Congenital malformations",
    18: "Symptoms & abnormal findings",
    19: "Injury & poisoning",
    20: "External causes",
    21: "Factors influencing health",
    22: "Patient follow-up",
    23: "Medical consultation",
    24: "Blood donation",
    25: "Laboratory examination",
    26: "Unjustified absence",
    27: "Physiotherapy",
    28: "Dental consultation",
}

MONTH_MAP = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
    9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"
}

DAY_MAP = {2: "Monday", 3: "Tuesday", 4: "Wednesday", 5: "Thursday", 6: "Friday"}

EDUCATION_MAP = {1: "High School", 2: "Graduate", 3: "Postgraduate", 4: "Master's/Doctorate"}

SEASON_MAP = {1: "Summer", 2: "Autumn", 3: "Winter", 4: "Spring"}

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("""
    <div style='padding: 10px 0 24px 0;'>
        <div style='font-size:22px; font-weight:700; letter-spacing:-0.5px;'>📋 AbsenteeIQ</div>
        <div style='font-size:12px; color:#94A3B8; margin-top:4px;'>Workforce Analytics Platform</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠  Overview", "🔮  Predict Absence", "📊  Analytics", "💰  Cost Impact"],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='border-color:#2D4270; margin:20px 0;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:11px; color:#64748B; line-height:1.6;'>
        <b style='color:#94A3B8;'>Model</b><br>Random Forest Regressor<br><br>
        <b style='color:#94A3B8;'>Dataset</b><br>740 absence records<br><br>
        <b style='color:#94A3B8;'>Target</b><br>Absenteeism Time (hrs)
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "🏠  Overview":

    st.markdown("<div class='section-title'>Workforce Absenteeism Overview</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Summary of absenteeism patterns across the organization — for HR, Operations, and Leadership.</div>", unsafe_allow_html=True)

    if not data_loaded:
        st.warning("⚠️ Could not load dataset. Make sure `Absenteeism_at_work.csv` is in the same folder.")
    else:
        # ---------- KPI CARDS ----------
        total_records = len(df)
        avg_hours = df["Absenteeism time in hours"].mean()
        medical_pct = round(((df["Reason for absence"] <= 21) & (df["Reason for absence"] >= 1)).mean() * 100, 1)
        high_risk_pct = round((df["Absenteeism time in hours"] > 8).mean() * 100, 1)
        most_common_reason = df["Reason for absence"].mode()[0]
        most_common_reason_label = REASON_MAP.get(most_common_reason, str(most_common_reason))
        peak_month = df.groupby("Month of absence")["Absenteeism time in hours"].mean().idxmax()

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-label'>Total Absence Events</div>
                <div class='kpi-value'>{total_records:,}</div>
                <div class='kpi-sub'>Records in dataset</div>
            </div>""", unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class='kpi-card' style='border-left-color:#7C3AED;'>
                <div class='kpi-label'>Avg Absence per Event</div>
                <div class='kpi-value'>{avg_hours:.1f} hrs</div>
                <div class='kpi-sub'>Mean across all events</div>
            </div>""", unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class='kpi-card' style='border-left-color:#059669;'>
                <div class='kpi-label'>Medical Absences</div>
                <div class='kpi-value'>{medical_pct}%</div>
                <div class='kpi-sub'>ICD-coded reasons</div>
            </div>""", unsafe_allow_html=True)

        with col4:
            st.markdown(f"""
            <div class='kpi-card' style='border-left-color:#DC2626;'>
                <div class='kpi-label'>High-Risk Events</div>
                <div class='kpi-value'>{high_risk_pct}%</div>
                <div class='kpi-sub'>Absences over 8 hours</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------- CHARTS ROW 1 ----------
        col_a, col_b = st.columns(2)

        with col_a:
            monthly = df[df["Month of absence"] > 0].groupby("Month of absence")["Absenteeism time in hours"].mean().reset_index()
            monthly["Month Name"] = monthly["Month of absence"].map(MONTH_MAP)
            fig_month = px.bar(
                monthly, x="Month Name", y="Absenteeism time in hours",
                title="Average Absence Hours by Month",
                color="Absenteeism time in hours",
                color_continuous_scale=["#BFDBFE", "#1D4ED8"],
                labels={"Absenteeism time in hours": "Avg Hours"}
            )
            apply_chart_style(fig_month)
            fig_month.update_xaxes(categoryorder="array",
                categoryarray=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
                **AXIS_STYLE)
            st.plotly_chart(fig_month, use_container_width=True)
            st.markdown(f"<div class='insight-box'>📌 Peak absenteeism month: <b>{MONTH_MAP.get(peak_month, peak_month)}</b>. HR can plan backup coverage proactively for this period.</div>", unsafe_allow_html=True)

        with col_b:
            day_avg = df.groupby("Day of the week")["Absenteeism time in hours"].mean().reset_index()
            day_avg["Day Name"] = day_avg["Day of the week"].map(DAY_MAP)
            fig_day = px.bar(
                day_avg, x="Day Name", y="Absenteeism time in hours",
                title="Average Absence Hours by Day of Week",
                color="Absenteeism time in hours",
                color_continuous_scale=["#DDD6FE", "#6D28D9"],
                labels={"Absenteeism time in hours": "Avg Hours"}
            )
            apply_chart_style(fig_day)
            fig_day.update_xaxes(categoryorder="array",
                categoryarray=["Monday","Tuesday","Wednesday","Thursday","Friday"],
                **AXIS_STYLE)
            st.plotly_chart(fig_day, use_container_width=True)
            peak_day = day_avg.loc[day_avg["Absenteeism time in hours"].idxmax(), "Day Name"]
            st.markdown(f"<div class='insight-box'>📌 Most absences occur on <b>{peak_day}</b>. Operations can adjust staffing or scheduling for this day.</div>", unsafe_allow_html=True)

        # ---------- CHARTS ROW 2 ----------
        col_c, col_d = st.columns(2)

        with col_c:
            reason_avg = df[df["Reason for absence"] > 0].copy()
            reason_avg["Reason Label"] = reason_avg["Reason for absence"].map(REASON_MAP)
            top_reasons = reason_avg.groupby("Reason Label")["Absenteeism time in hours"].sum().nlargest(8).reset_index()
            fig_reason = px.bar(
                top_reasons.sort_values("Absenteeism time in hours"),
                x="Absenteeism time in hours", y="Reason Label",
                orientation="h",
                title="Top 8 Reasons for Absence (Total Hours)",
                color="Absenteeism time in hours",
                color_continuous_scale=["#BBF7D0", "#065F46"],
                labels={"Absenteeism time in hours": "Total Hours"}
            )
            apply_chart_style(fig_reason, height=360)
            fig_reason.update_yaxes(title_text="", **AXIS_STYLE)
            st.plotly_chart(fig_reason, use_container_width=True)

        with col_d:
            season_avg = df.groupby("Seasons")["Absenteeism time in hours"].mean().reset_index()
            season_avg["Season Name"] = season_avg["Seasons"].map(SEASON_MAP)
            fig_season = px.pie(
                season_avg, values="Absenteeism time in hours", names="Season Name",
                title="Absence Distribution by Season",
                color_discrete_sequence=["#2563EB", "#059669", "#D97706", "#7C3AED"]
            )
            fig_season.update_traces(
                textfont=dict(color="white", size=13),
                pull=[0.03, 0.03, 0.03, 0.03]
            )
            fig_season.update_layout(
                font=dict(family="DM Sans", color="#1B2A4A", size=12),
                title=dict(text="Absence Distribution by Season", font=dict(size=14, color="#1B2A4A")),
                margin=dict(t=50, b=20, l=10, r=10),
                paper_bgcolor="white",
                height=320,
                showlegend=True,
                legend=dict(font=dict(color="#1B2A4A", size=12))
            )
            st.plotly_chart(fig_season, use_container_width=True)

# ============================================================
# PAGE 2: PREDICT
# ============================================================

elif page == "🔮  Predict Absence":

    st.markdown("<div class='section-title'>Predict Employee Absenteeism</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Enter employee details below to estimate predicted absence hours and risk level.</div>", unsafe_allow_html=True)

    if not model_loaded:
        st.error("❌ Model files not found. Make sure `absenteeism_model.pkl` and `scaler.pkl` are in the same folder as this app.")
    else:
        col_inputs, col_result = st.columns([1.1, 0.9])

        with col_inputs:
            # --- SECTION: WORK DETAILS ---
            st.markdown("<div class='input-card-title'>🏢 Work Details</div>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                month = st.selectbox(
                    "Month of Absence",
                    options=list(MONTH_MAP.keys()),
                    format_func=lambda x: MONTH_MAP[x],
                    index=5
                )
            with col2:
                day = st.selectbox(
                    "Day of Week",
                    options=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
                    index=1
                )
            col3, col4 = st.columns(2)
            with col3:
                distance = st.number_input("Distance to Work (km)", min_value=1, max_value=100, value=25)
            with col4:
                workload = st.number_input("Workload Avg / Day", min_value=150.0, max_value=400.0, value=260.0, step=10.0)

            st.markdown("<br>", unsafe_allow_html=True)

            # --- SECTION: DEMOGRAPHICS ---
            st.markdown("<div class='input-card-title'>👤 Employee Demographics</div>", unsafe_allow_html=True)
            col5, col6 = st.columns(2)
            with col5:
                education = st.selectbox(
                    "Education Level",
                    options=list(EDUCATION_MAP.keys()),
                    format_func=lambda x: EDUCATION_MAP[x]
                )
            with col6:
                sons = st.number_input("Number of Children", min_value=0, max_value=10, value=1)

            st.markdown("<br>", unsafe_allow_html=True)

            # --- SECTION: HEALTH & LIFESTYLE ---
            st.markdown("<div class='input-card-title'>❤️ Health & Lifestyle</div>", unsafe_allow_html=True)
            col7, col8 = st.columns(2)
            with col7:
                bmi = st.number_input("Body Mass Index (BMI)", min_value=15, max_value=50, value=25)
                bmi_category = "Underweight" if bmi < 18.5 else "Normal" if bmi < 25 else "Overweight" if bmi < 30 else "Obese"
                bmi_color = "#065F46" if bmi_category == "Normal" else "#92400E" if bmi_category == "Overweight" else "#991B1B" if bmi_category == "Obese" else "#1E40AF"
                st.markdown(f"<span style='font-size:12px; color:{bmi_color}; font-weight:600;'>BMI Category: {bmi_category}</span>", unsafe_allow_html=True)
            with col8:
                medical = st.selectbox("Is this a Medical Absence?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

            col9, col10 = st.columns(2)
            with col9:
                drinker = st.selectbox("Social Drinker", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            with col10:
                smoker = st.selectbox("Social Smoker", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

        with col_result:
            st.markdown("<br><br>", unsafe_allow_html=True)

            predict_btn = st.button("🔮  Predict Absenteeism", use_container_width=True, type="primary")

            if predict_btn:
                # Build day dummies
                day_3 = 1 if day == "Tuesday" else 0
                day_4 = 1 if day == "Wednesday" else 0
                day_5 = 1 if day == "Thursday" else 0
                day_6 = 1 if day == "Friday" else 0

                input_data = pd.DataFrame({
                    "Month of absence": [month],
                    "Distance from Residence to Work(kms)": [distance],
                    "Work load Average per day": [workload],
                    "Education": [education],
                    "Number of Sons": [sons],
                    "Social drinker": [drinker],
                    "Social smoker": [smoker],
                    "Body mass index": [bmi],
                    "is_medical_absence": [medical],
                    "day_3": [day_3],
                    "day_4": [day_4],
                    "day_5": [day_5],
                    "day_6": [day_6],
                })

                scaled = scaler.transform(input_data)
                raw_pred = model.predict(scaled)
                predicted_hours = float(np.expm1(raw_pred[0]))
                predicted_hours = max(0.0, predicted_hours)

                # Risk label
                if predicted_hours <= 4:
                    risk_label = "🟢 Low Risk"
                    risk_class = "risk-low"
                    risk_desc = "Employee is unlikely to have significant absenteeism."
                elif predicted_hours <= 8:
                    risk_label = "🟡 Medium Risk"
                    risk_class = "risk-medium"
                    risk_desc = "Moderate absence expected. Consider a check-in."
                else:
                    risk_label = "🔴 High Risk"
                    risk_class = "risk-high"
                    risk_desc = "High absence likely. HR intervention recommended."

                # Result box
                st.markdown(f"""
                <div class='result-box'>
                    <div class='result-label'>Predicted Absence Duration</div>
                    <div class='result-hours'>{predicted_hours:.1f}</div>
                    <div class='result-label'>hours</div>
                    <br>
                    <span class='{risk_class}'>{risk_label}</span>
                    <div style='font-size:13px; color:#6B7280; margin-top:12px;'>{risk_desc}</div>
                </div>
                """, unsafe_allow_html=True)

                # Gauge chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=predicted_hours,
                    number={"suffix": " hrs", "font": {"size": 22, "color": "#1B2A4A"}},
                    gauge={
                        "axis": {"range": [0, 20], "tickwidth": 1, "tickcolor": "#9CA3AF"},
                        "bar": {"color": "#2563EB"},
                        "steps": [
                            {"range": [0, 4], "color": "#D1FAE5"},
                            {"range": [4, 8], "color": "#FEF3C7"},
                            {"range": [8, 20], "color": "#FEE2E2"},
                        ],
                        "threshold": {
                            "line": {"color": "#DC2626", "width": 3},
                            "thickness": 0.75,
                            "value": predicted_hours
                        }
                    }
                ))
                fig_gauge.update_layout(
                    height=220,
                    margin=dict(t=20, b=10, l=20, r=20),
                    paper_bgcolor="white",
                    font=dict(family="DM Sans", color="#1B2A4A", size=13),
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

                # Key risk factors
                st.markdown("**Key factors in this profile:**")
                factors = []
                if bmi >= 30:
                    factors.append("⚠️ BMI indicates obesity")
                if drinker:
                    factors.append("⚠️ Social drinker")
                if smoker:
                    factors.append("⚠️ Social smoker")
                if distance > 40:
                    factors.append("⚠️ Long commute (>40 km)")
                if medical:
                    factors.append("⚠️ Medical reason for absence")
                if workload > 320:
                    factors.append("⚠️ High workload")
                if not factors:
                    factors.append("✅ No major risk flags identified")
                for f in factors:
                    st.markdown(f"- {f}")
            else:
                st.markdown("""
                <div style='background:white; border-radius:14px; padding:40px 20px;
                            text-align:center; box-shadow:0 1px 4px rgba(0,0,0,0.05);'>
                    <div style='font-size:40px; margin-bottom:12px;'>🔮</div>
                    <div style='font-size:15px; color:#6B7280;'>
                        Fill in the employee details on the left<br>and click <b>Predict</b> to see results.
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ============================================================
# PAGE 3: ANALYTICS
# ============================================================

elif page == "📊  Analytics":

    st.markdown("<div class='section-title'>Absenteeism Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Explore patterns across demographics, health, and work factors. Designed for HR and Operations teams.</div>", unsafe_allow_html=True)

    if not data_loaded:
        st.warning("⚠️ Dataset not found. Please add `Absenteeism_at_work.csv` to the app folder.")
    else:
        tab1, tab2, tab3 = st.tabs(["👥 Demographics", "❤️ Health & Lifestyle", "🏢 Work Factors"])

        # ---- TAB 1: DEMOGRAPHICS ----
        with tab1:
            col1, col2 = st.columns(2)

            with col1:
                df["Education Label"] = df["Education"].map(EDUCATION_MAP)
                edu_avg = df.groupby("Education Label")["Absenteeism time in hours"].mean().reset_index()
                fig_edu = px.bar(
                    edu_avg, x="Education Label", y="Absenteeism time in hours",
                    title="Avg Absence Hours by Education Level",
                    color="Absenteeism time in hours",
                    color_continuous_scale=["#BAE6FD", "#0369A1"],
                    labels={"Absenteeism time in hours": "Avg Hours"}
                )
                apply_chart_style(fig_edu)
                st.plotly_chart(fig_edu, use_container_width=True)
                st.markdown("<div class='insight-box'>💡 Higher education levels may correlate with different absence patterns, possibly due to more flexible roles.</div>", unsafe_allow_html=True)

            with col2:
                df["Age Group"] = pd.cut(df["Age_years"], bins=[20, 30, 40, 50, 60], labels=["20-30", "31-40", "41-50", "51-60"])
                age_avg = df.groupby("Age Group", observed=True)["Absenteeism time in hours"].mean().reset_index()
                fig_age = px.bar(
                    age_avg, x="Age Group", y="Absenteeism time in hours",
                    title="Avg Absence Hours by Age Group",
                    color="Absenteeism time in hours",
                    color_continuous_scale=["#FDE68A", "#B45309"],
                    labels={"Absenteeism time in hours": "Avg Hours"}
                )
                apply_chart_style(fig_age)
                st.plotly_chart(fig_age, use_container_width=True)

            col3, col4 = st.columns(2)
            with col3:
                sons_avg = df.groupby("Number of Sons")["Absenteeism time in hours"].mean().reset_index()
                sons_avg.columns = ["Number of Children", "Avg Absence Hours"]
                fig_sons = px.line(
                    sons_avg, x="Number of Children", y="Avg Absence Hours",
                    title="Avg Absence Hours by Number of Children",
                    markers=True, line_shape="spline",
                    color_discrete_sequence=["#7C3AED"]
                )
                apply_chart_style(fig_sons)
                st.plotly_chart(fig_sons, use_container_width=True)

            with col4:
                disc_avg = df.groupby("Disciplinary failure")["Absenteeism time in hours"].mean().reset_index()
                disc_avg["Disciplinary Failure"] = disc_avg["Disciplinary failure"].map({0: "No", 1: "Yes"})
                fig_disc = px.bar(
                    disc_avg, x="Disciplinary Failure", y="Absenteeism time in hours",
                    title="Avg Absence: Disciplinary Failure",
                    color="Disciplinary Failure",
                    color_discrete_map={"No": "#6EE7B7", "Yes": "#FCA5A5"},
                    labels={"Absenteeism time in hours": "Avg Hours"}
                )
                apply_chart_style(fig_disc)
                st.plotly_chart(fig_disc, use_container_width=True)

        # ---- TAB 2: HEALTH & LIFESTYLE ----
        with tab2:
            col1, col2 = st.columns(2)

            with col1:
                drink_avg = df.groupby("Social drinker")["Absenteeism time in hours"].mean().reset_index()
                drink_avg["Social Drinker"] = drink_avg["Social drinker"].map({0: "Non-Drinker", 1: "Social Drinker"})
                smoke_avg = df.groupby("Social smoker")["Absenteeism time in hours"].mean().reset_index()
                smoke_avg["Social Smoker"] = smoke_avg["Social smoker"].map({0: "Non-Smoker", 1: "Social Smoker"})

                fig_lifestyle = make_subplots(rows=1, cols=2, subplot_titles=("Drinking", "Smoking"))
                fig_lifestyle.add_trace(go.Bar(
                    x=drink_avg["Social Drinker"], y=drink_avg["Absenteeism time in hours"],
                    marker_color=["#6EE7B7", "#F87171"], name="Drinking"
                ), row=1, col=1)
                fig_lifestyle.add_trace(go.Bar(
                    x=smoke_avg["Social Smoker"], y=smoke_avg["Absenteeism time in hours"],
                    marker_color=["#93C5FD", "#FBBF24"], name="Smoking"
                ), row=1, col=2)
                apply_chart_style(fig_lifestyle, title="Avg Absence: Lifestyle Habits")
                st.plotly_chart(fig_lifestyle, use_container_width=True)

                drinker_mean = drink_avg[drink_avg["Social Drinker"]=="Social Drinker"]["Absenteeism time in hours"].values[0]
                non_drinker_mean = drink_avg[drink_avg["Social Drinker"]=="Non-Drinker"]["Absenteeism time in hours"].values[0]
                diff = drinker_mean - non_drinker_mean
                direction = "higher" if diff > 0 else "lower"
                st.markdown(f"<div class='insight-box'>💡 Social drinkers average <b>{abs(diff):.1f} hrs {direction}</b> absence than non-drinkers. This can inform wellness program design.</div>", unsafe_allow_html=True)

            with col2:
                df["BMI Group"] = pd.cut(df["Body mass index"],
                                          bins=[0, 18.5, 25, 30, 60],
                                          labels=["Underweight", "Normal", "Overweight", "Obese"])
                bmi_avg = df.groupby("BMI Group", observed=True)["Absenteeism time in hours"].mean().reset_index()
                fig_bmi = px.bar(
                    bmi_avg, x="BMI Group", y="Absenteeism time in hours",
                    title="Avg Absence Hours by BMI Category",
                    color="BMI Group",
                    color_discrete_map={
                        "Underweight": "#93C5FD",
                        "Normal": "#6EE7B7",
                        "Overweight": "#FCD34D",
                        "Obese": "#FCA5A5"
                    },
                    labels={"Absenteeism time in hours": "Avg Hours"}
                )
                apply_chart_style(fig_bmi)
                st.plotly_chart(fig_bmi, use_container_width=True)
                st.markdown("<div class='insight-box'>💡 Obese employees tend to have higher absenteeism. Wellness programs targeting BMI improvement may reduce absence rates.</div>", unsafe_allow_html=True)

            # Scatter: BMI vs Hours
            fig_scatter = px.scatter(
                df, x="Body mass index", y="Absenteeism time in hours",
                color="BMI Group",
                title="BMI vs Absenteeism Hours (Individual Events)",
                opacity=0.55, trendline="ols",
                color_discrete_map={
                    "Underweight": "#93C5FD",
                    "Normal": "#6EE7B7",
                    "Overweight": "#FCD34D",
                    "Obese": "#FCA5A5"
                },
                labels={"Body mass index": "BMI", "Absenteeism time in hours": "Absence Hours"}
            )
            apply_chart_style(fig_scatter, height=340)
            fig_scatter.update_layout(showlegend=True,
                legend=dict(font=dict(color="#1B2A4A", size=12)))
            st.plotly_chart(fig_scatter, use_container_width=True)

        # ---- TAB 3: WORK FACTORS ----
        with tab3:
            col1, col2 = st.columns(2)

            with col1:
                df["Distance Group"] = pd.cut(df["Distance from Residence to Work(kms)"],
                                               bins=[0, 10, 25, 50, 100],
                                               labels=["<10 km", "10-25 km", "25-50 km", ">50 km"])
                dist_avg = df.groupby("Distance Group", observed=True)["Absenteeism time in hours"].mean().reset_index()
                fig_dist = px.bar(
                    dist_avg, x="Distance Group", y="Absenteeism time in hours",
                    title="Avg Absence Hours by Commute Distance",
                    color="Absenteeism time in hours",
                    color_continuous_scale=["#D1FAE5", "#065F46"],
                    labels={"Absenteeism time in hours": "Avg Hours"}
                )
                apply_chart_style(fig_dist)
                st.plotly_chart(fig_dist, use_container_width=True)
                st.markdown("<div class='insight-box'>💡 Longer commutes may increase fatigue and absenteeism. Remote work or transport subsidies could help.</div>", unsafe_allow_html=True)

            with col2:
                df["Workload Group"] = pd.cut(df["Work load Average per day"],
                                               bins=[0, 200, 260, 320, 500],
                                               labels=["Low", "Medium", "High", "Very High"])
                wl_avg = df.groupby("Workload Group", observed=True)["Absenteeism time in hours"].mean().reset_index()
                fig_wl = px.bar(
                    wl_avg, x="Workload Group", y="Absenteeism time in hours",
                    title="Avg Absence Hours by Workload Level",
                    color="Absenteeism time in hours",
                    color_continuous_scale=["#FEF3C7", "#B45309"],
                    labels={"Absenteeism time in hours": "Avg Hours"}
                )
                apply_chart_style(fig_wl)
                st.plotly_chart(fig_wl, use_container_width=True)
                st.markdown("<div class='insight-box'>💡 Very high workload can lead to burnout and increased absences. Monitor workload distribution across teams.</div>", unsafe_allow_html=True)

            # Service time
            df["Service Group"] = pd.cut(df["Service time in years"],
                                          bins=[0, 5, 10, 15, 30],
                                          labels=["0-5 yrs", "6-10 yrs", "11-15 yrs", "15+ yrs"])
            svc_avg = df.groupby("Service Group", observed=True)["Absenteeism time in hours"].mean().reset_index()
            fig_svc = px.line(
                svc_avg, x="Service Group", y="Absenteeism time in hours",
                title="Avg Absence Hours by Years of Service",
                markers=True, line_shape="spline",
                color_discrete_sequence=["#2563EB"],
                labels={"Absenteeism time in hours": "Avg Hours", "Service Group": "Years of Service"}
            )
            apply_chart_style(fig_svc)
            st.plotly_chart(fig_svc, use_container_width=True)

# ============================================================
# PAGE 4: COST IMPACT
# ============================================================

elif page == "💰  Cost Impact":

    st.markdown("<div class='section-title'>Financial Cost of Absenteeism</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Translate predicted absence hours into business cost. Designed for Finance teams and Leadership.</div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("#### Cost Parameters")
        hourly_cost = st.number_input(
            "Employee Hourly Cost (salary + overhead) $",
            min_value=10.0, max_value=500.0, value=35.0, step=5.0
        )
        replacement_multiplier = st.slider(
            "Replacement/Overtime Cost Multiplier",
            min_value=1.0, max_value=3.0, value=1.5, step=0.1,
            help="e.g. 1.5x means a replacement worker costs 50% more"
        )
        num_employees = st.number_input(
            "Number of Employees in Scope",
            min_value=1, max_value=10000, value=100
        )
        avg_events_per_year = st.number_input(
            "Avg Absence Events per Employee per Year",
            min_value=1, max_value=50, value=6
        )
        predicted_hours_input = st.number_input(
            "Avg Predicted Hours per Absence Event",
            min_value=0.5, max_value=40.0, value=4.0, step=0.5,
            help="Use the value from the Predict page, or enter manually"
        )

    with col_right:
        st.markdown("#### Cost Breakdown")

        total_absence_hours = num_employees * avg_events_per_year * predicted_hours_input
        direct_cost = total_absence_hours * hourly_cost
        replacement_cost = total_absence_hours * hourly_cost * (replacement_multiplier - 1)
        total_cost = direct_cost + replacement_cost
        cost_per_employee = total_cost / num_employees

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-label'>Total Absence Hours / Year</div>
                <div class='kpi-value'>{total_absence_hours:,.0f}</div>
                <div class='kpi-sub'>Across {num_employees} employees</div>
            </div><br>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class='kpi-card' style='border-left-color:#DC2626;'>
                <div class='kpi-label'>Total Annual Cost</div>
                <div class='kpi-value'>${total_cost:,.0f}</div>
                <div class='kpi-sub'>Direct + Replacement</div>
            </div>""", unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class='kpi-card' style='border-left-color:#7C3AED;'>
                <div class='kpi-label'>Direct Salary Cost</div>
                <div class='kpi-value'>${direct_cost:,.0f}</div>
                <div class='kpi-sub'>Lost productive time</div>
            </div><br>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div class='kpi-card' style='border-left-color:#059669;'>
                <div class='kpi-label'>Cost per Employee / Year</div>
                <div class='kpi-value'>${cost_per_employee:,.0f}</div>
                <div class='kpi-sub'>Avg per head</div>
            </div>""", unsafe_allow_html=True)

        # Waterfall chart
        fig_waterfall = go.Figure(go.Waterfall(
            name="Cost Breakdown",
            orientation="v",
            measure=["relative", "relative", "total"],
            x=["Direct Salary Cost", "Replacement/Overtime", "Total Annual Cost"],
            y=[direct_cost, replacement_cost, 0],
            connector={"line": {"color": "#D1D5DB"}},
            increasing={"marker": {"color": "#FCA5A5"}},
            totals={"marker": {"color": "#1D4ED8"}},
            text=[f"${direct_cost:,.0f}", f"${replacement_cost:,.0f}", f"${total_cost:,.0f}"],
            textposition="outside"
        ))
        apply_chart_style(fig_waterfall, title="Annual Cost Waterfall", height=360)
        fig_waterfall.update_layout(showlegend=False)
        st.plotly_chart(fig_waterfall, use_container_width=True)

    # Reduction scenario
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("#### 💡 Savings Potential — What If We Reduce Absenteeism?")
    reduction_pct = st.slider("Target Reduction in Absence Hours (%)", 5, 50, 20, step=5)
    saved_hours = total_absence_hours * (reduction_pct / 100)
    saved_cost = saved_hours * hourly_cost * replacement_multiplier

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.markdown(f"""
        <div class='kpi-card' style='border-left-color:#059669;'>
            <div class='kpi-label'>Hours Saved / Year</div>
            <div class='kpi-value'>{saved_hours:,.0f}</div>
            <div class='kpi-sub'>At {reduction_pct}% reduction</div>
        </div>""", unsafe_allow_html=True)
    with col_s2:
        st.markdown(f"""
        <div class='kpi-card' style='border-left-color:#059669;'>
            <div class='kpi-label'>Cost Savings / Year</div>
            <div class='kpi-value'>${saved_cost:,.0f}</div>
            <div class='kpi-sub'>Potential ROI of interventions</div>
        </div>""", unsafe_allow_html=True)
    with col_s3:
        st.markdown(f"""
        <div class='kpi-card' style='border-left-color:#059669;'>
            <div class='kpi-label'>Savings per Employee</div>
            <div class='kpi-value'>${saved_cost/num_employees:,.0f}</div>
            <div class='kpi-sub'>Per head annually</div>
        </div>""", unsafe_allow_html=True)
