#!/usr/bin/env python
"""
Diabetes Risk Prediction — Professional Streamlit Dashboard (Dark Mode)
Loads the trained XGBoost + Neural Network models and lets a user enter
patient data to get a real-time risk assessment.
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model_def import build_nn_model

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="DiabetesIQ | Risk Intelligence",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACT_DIR = "artifacts"
TARGET_NAMES = ["Low", "Moderate", "High"]
RISK_COLORS = {"Low": "#22c55e", "Moderate": "#f59e0b", "High": "#ef4444"}

# ----------------------------------------------------------------------
# Dark theme styling
# ----------------------------------------------------------------------
CUSTOM_CSS = """
<style>
:root{
    --bg:#0b0f19; --panel:#111827; --panel-2:#161d2c; --border:#232c40;
    --text:#e5e9f2; --muted:#8b95a7; --accent:#6d5ef8; --accent-2:#22d3ee;
}
.stApp{ background: radial-gradient(1200px 600px at 10% -10%, #151b2e 0%, #0b0f19 55%) fixed; color:var(--text);}
section[data-testid="stSidebar"]{ background:var(--panel); border-right:1px solid var(--border); }
h1,h2,h3,h4{ color:var(--text) !important; letter-spacing:.2px;}
p, label, .stMarkdown{ color:var(--text); }
.block-container{ padding-top:1.6rem; padding-bottom:3rem; }

/* Hero header */
.hero{
    background:linear-gradient(135deg, rgba(109,94,248,.18), rgba(34,211,238,.10));
    border:1px solid var(--border); border-radius:18px; padding:26px 30px; margin-bottom:22px;
}
.hero-title{ font-size:2.1rem; font-weight:800; margin:0; background:linear-gradient(90deg,#a78bfa,#22d3ee);
    -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero-sub{ color:var(--muted); margin-top:6px; font-size:.98rem; }

/* Cards */
.card{ background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:20px 22px; margin-bottom:16px; }
.card h3{ margin-top:0; font-size:1.02rem; color:#c7cee0 !important; text-transform:uppercase; letter-spacing:.6px; }
.metric-row{ display:flex; gap:14px; }
.metric-box{ flex:1; background:var(--panel-2); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }
.metric-label{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.5px;}
.metric-value{ font-size:1.5rem; font-weight:700; color:var(--text); }

/* Verdict badge */
.badge{ display:inline-block; padding:8px 18px; border-radius:999px; font-weight:700; font-size:1.05rem; }

/* Recommendation list */
.rec-item{ background:var(--panel-2); border:1px solid var(--border); border-left:3px solid var(--accent-2);
    border-radius:10px; padding:12px 16px; margin-bottom:10px; color:var(--text); }

/* Sidebar section title */
.side-title{ color:#a5b4fc; font-weight:700; font-size:.82rem; text-transform:uppercase; letter-spacing:.7px;
    margin:18px 0 6px 0; border-bottom:1px solid var(--border); padding-bottom:6px;}

/* Buttons */
.stButton>button{ background:linear-gradient(90deg,#6d5ef8,#22d3ee); color:#0b0f19; font-weight:700;
    border:none; border-radius:10px; padding:.7rem 1rem; width:100%; transition:transform .12s ease; }
.stButton>button:hover{ transform:translateY(-1px); filter:brightness(1.06); }

footer{ visibility:hidden; }
#MainMenu{ visibility:hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Load artifacts (cached)
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(f"{ARTIFACT_DIR}/preprocessor.pkl")
    xgb_model = joblib.load(f"{ARTIFACT_DIR}/xgb_model.pkl")

    # Rebuild the exact same architecture used in training, then load only
    # the weights. This sidesteps Keras full-model (config) deserialization,
    # which breaks across Keras versions (e.g. a "quantization_config" /
    # "could not be deserialized properly" error).
    with open(f"{ARTIFACT_DIR}/nn_input_dim.json") as f:
        input_dim = json.load(f)["input_dim"]
    nn_model = build_nn_model(input_dim)
    nn_model.load_weights(f"{ARTIFACT_DIR}/nn_model.weights.h5")

    with open(f"{ARTIFACT_DIR}/feature_schema.json") as f:
        schema = json.load(f)
    with open(f"{ARTIFACT_DIR}/metrics.json") as f:
        metrics = json.load(f)
    return preprocessor, xgb_model, nn_model, schema, metrics


try:
    preprocessor, xgb_model, nn_model, schema, metrics = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model artifacts not found. Run `python train_model.py` first to "
        "generate the `artifacts/` folder (preprocessor, models, schema)."
    )
    st.stop()

NUM_COLS = schema["num_cols"]
CAT_COLS = schema["cat_cols"]
OPTIONS = schema["options"]
RANGES = schema["ranges"]

# Friendly labels / grouping for the input form
NUM_LABELS = {
    "Age": ("Age (years)", 1.0),
    "Height_cm": ("Height (cm)", 0.5),
    "Weight_kg": ("Weight (kg)", 0.5),
    "BMI": ("BMI", 0.1),
    "Waist_Circumference_cm": ("Waist Circumference (cm)", 0.5),
    "Blood_Glucose": ("Blood Glucose (mg/dL)", 1.0),
    "HbA1c": ("HbA1c (%)", 0.1),
    "Fasting_Blood_Sugar": ("Fasting Blood Sugar (mg/dL)", 1.0),
    "Insulin_Level": ("Insulin Level (µU/mL)", 0.5),
    "Blood_Pressure_Systolic": ("Systolic BP (mmHg)", 1.0),
    "Blood_Pressure_Diastolic": ("Diastolic BP (mmHg)", 1.0),
    "Total_Cholesterol": ("Total Cholesterol (mg/dL)", 1.0),
    "HDL": ("HDL (mg/dL)", 0.5),
    "LDL": ("LDL (mg/dL)", 0.5),
    "Triglycerides": ("Triglycerides (mg/dL)", 1.0),
    "Heart_Rate": ("Resting Heart Rate (bpm)", 1.0),
    "Exercise_Hours_Per_Week": ("Exercise (hrs/week)", 0.5),
    "Daily_Walking_Minutes": ("Daily Walking (minutes)", 1.0),
    "Sleep_Hours": ("Sleep (hrs/night)", 0.5),
    "Daily_Water_Intake_L": ("Water Intake (L/day)", 0.1),
}
CAT_LABELS = {c: c.replace("_", " ") for c in CAT_COLS}

FORM_GROUPS = {
    "👤 Demographics": ["Age", "Gender", "Country", "Height_cm", "Weight_kg", "BMI", "Waist_Circumference_cm"],
    "🩺 Clinical Vitals": ["Blood_Glucose", "HbA1c", "Fasting_Blood_Sugar", "Insulin_Level",
                            "Blood_Pressure_Systolic", "Blood_Pressure_Diastolic", "Heart_Rate"],
    "🧪 Lipid Profile": ["Total_Cholesterol", "HDL", "LDL", "Triglycerides"],
    "🏃 Lifestyle & Habits": ["Physical_Activity_Level", "Exercise_Hours_Per_Week", "Daily_Walking_Minutes",
                               "Diet_Quality", "Sugar_Intake_Level", "Sleep_Hours", "Stress_Level",
                               "Smoking_Status", "Alcohol_Consumption", "Daily_Water_Intake_L"],
    "📋 Medical History": ["Family_History_Diabetes", "Hypertension", "Heart_Disease", "Fatty_Liver", "PCOS",
                            "Medication_Adherence", "Work_Type", "Residence_Type"],
}

RECOMMENDATIONS = {
    "Low": [
        "Maintain your current healthy routine — regular exercise and balanced meals.",
        "Schedule a routine glucose screening once a year.",
        "Keep monitoring weight, blood pressure, and cholesterol during annual check-ups.",
    ],
    "Moderate": [
        "Book a consultation with your physician to review these results in detail.",
        "Reduce refined sugar and processed carbohydrate intake.",
        "Aim for at least 150 minutes of moderate exercise per week.",
        "Re-check HbA1c and fasting glucose within the next 3–6 months.",
    ],
    "High": [
        "Consult a doctor promptly for a full diabetes work-up.",
        "Begin a structured blood-sugar monitoring plan.",
        "Adopt a low-sugar, high-fiber diet under medical guidance.",
        "Increase physical activity gradually, as advised by a healthcare provider.",
        "Review any current medications and adherence with your care team.",
    ],
}

PRESETS = {
    "Healthy Profile": {
        "Age": 30, "Blood_Glucose": 85, "HbA1c": 5.2, "BMI": 22.0,
        "Exercise_Hours_Per_Week": 6.0, "Physical_Activity_Level": "High",
        "Diet_Quality": "Healthy", "Family_History_Diabetes": "No",
    },
    "Pre-Diabetes / Moderate Risk": {
        "Age": 45, "Blood_Glucose": 115, "HbA1c": 6.1, "BMI": 27.5,
        "Exercise_Hours_Per_Week": 2.0, "Physical_Activity_Level": "Moderate",
        "Diet_Quality": "Average", "Family_History_Diabetes": "Yes",
    },
    "High Risk / Diabetic Profile": {
        "Age": 58, "Blood_Glucose": 165, "HbA1c": 8.1, "BMI": 33.0,
        "Exercise_Hours_Per_Week": 0.5, "Physical_Activity_Level": "Low",
        "Diet_Quality": "Poor", "Family_History_Diabetes": "Yes",
    },
}

# ----------------------------------------------------------------------
# Sidebar — model settings
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.3rem;">🩸 DiabetesIQ</div>', unsafe_allow_html=True)
    st.caption("Dual-model diabetes risk intelligence")

    st.markdown('<div class="side-title">Prediction Engine</div>', unsafe_allow_html=True)
    engine = st.radio(
        "Model", ["Ensemble (avg)", "Neural Network", "XGBoost"],
        index=0, label_visibility="collapsed",
    )

    st.markdown('<div class="side-title">Model Performance</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("NN Test Acc", f"{metrics['neural_network']['test_accuracy']*100:.1f}%")
    c2.metric("XGB Test Acc", f"{metrics['xgboost']['test_accuracy']*100:.1f}%")
    c1.metric("NN F1 (macro)", f"{metrics['neural_network']['f1_macro']:.3f}")
    c2.metric("XGB F1 (macro)", f"{metrics['xgboost']['f1_macro']:.3f}")

    st.markdown('<div class="side-title">Dataset</div>', unsafe_allow_html=True)
    st.caption(f"Train samples: {metrics['n_train']:,}  \nTest samples: {metrics['n_test']:,}")

    st.markdown('<div class="side-title">Quick Fill</div>', unsafe_allow_html=True)
    preset = st.selectbox(
        "Load a sample profile", 
        ["— none —"] + list(PRESETS.keys()),
        label_visibility="collapsed",
    )

# ----------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <p class="hero-title">Diabetes Risk Intelligence Dashboard</p>
        <p class="hero-sub">Enter a patient profile to generate an instant, model-backed diabetes risk assessment
        using a trained Neural Network and XGBoost classifier.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Quick Test via Data Upload / Presets
# ----------------------------------------------------------------------
st.markdown('<div class="card"><h3>🧪 Fast Test Data Setup</h3>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload a CSV dataset to test patient rows directly", type=["csv"])

preset_vals = PRESETS.get(preset, {}).copy()

if uploaded_file is not None:
    try:
        df_uploaded = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df_uploaded)} records successfully.")
        
        row_idx = st.number_input(
            "Select Row Index to autofill input fields:", 
            min_value=0, 
            max_value=len(df_uploaded) - 1, 
            value=0, 
            step=1
        )
        
        # Pull values from selected row to populate preset_vals
        selected_row = df_uploaded.iloc[row_idx].to_dict()
        for k, v in selected_row.items():
            if k in NUM_COLS + CAT_COLS:
                preset_vals[k] = v
                
        st.caption(f"Currently testing values from Row #{row_idx}")
    except Exception as e:
        st.error(f"Error loading CSV file: {e}")

st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------
tabs = st.tabs(list(FORM_GROUPS.keys()))
inputs = {}

for tab, (group_name, fields) in zip(tabs, FORM_GROUPS.items()):
    with tab:
        cols = st.columns(3)
        for i, field in enumerate(fields):
            col = cols[i % 3]
            with col:
                if field in NUM_COLS:
                    label, step = NUM_LABELS.get(field, (field, 1.0))
                    rng = RANGES[field]
                    default = preset_vals.get(field, round(rng["median"], 1))
                    inputs[field] = st.number_input(
                        label, min_value=float(rng["min"]) * 0.5, max_value=float(rng["max"]) * 1.5,
                        value=float(default), step=step, key=f"in_{field}",
                    )
                else:
                    label = CAT_LABELS.get(field, field)
                    opts = OPTIONS[field]
                    default = preset_vals.get(field, opts[0])
                    idx = opts.index(default) if default in opts else 0
                    inputs[field] = st.selectbox(label, opts, index=idx, key=f"in_{field}")

st.write("")
predict_clicked = st.button("🔍  Analyze Diabetes Risk", use_container_width=True)

# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
if predict_clicked:
    row = {c: inputs[c] for c in NUM_COLS + CAT_COLS}
    X_input = pd.DataFrame([row])
    X_proc = preprocessor.transform(X_input)

    nn_probs = nn_model.predict(X_proc, verbose=0)[0]
    xgb_probs = xgb_model.predict_proba(X_proc)[0]

    if engine == "Neural Network":
        probs = nn_probs
    elif engine == "XGBoost":
        probs = xgb_probs
    else:
        probs = (nn_probs + xgb_probs) / 2

    pred_idx = int(np.argmax(probs))
    pred_label = TARGET_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    color = RISK_COLORS[pred_label]

    st.markdown("---")
    result_col, chart_col = st.columns([1, 1.3])

    with result_col:
        st.markdown(
            f"""
            <div class="card">
                <h3>Risk Verdict</h3>
                <span class="badge" style="background:{color}22; color:{color}; border:1px solid {color}66;">
                    {pred_label} Risk
                </span>
                <div style="margin-top:16px;" class="metric-row">
                    <div class="metric-box">
                        <div class="metric-label">Confidence</div>
                        <div class="metric-value" style="color:{color};">{confidence*100:.1f}%</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-label">Engine</div>
                        <div class="metric-value" style="font-size:1.1rem;">{engine}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="card"><h3>Recommendations</h3>', unsafe_allow_html=True)
        for rec in RECOMMENDATIONS[pred_label]:
            st.markdown(f'<div class="rec-item">• {rec}</div>', unsafe_allow_html=True)
        st.markdown(
            '<p style="color:#8b95a7; font-size:.8rem; margin-top:8px;">'
            'This tool provides a statistical estimate, not a medical diagnosis. '
            'Always consult a licensed healthcare professional.</p></div>',
            unsafe_allow_html=True,
        )

    with chart_col:
        # Probability gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number={"suffix": "%", "font": {"color": color, "size": 40}},
            title={"text": f"{pred_label} Risk Confidence", "font": {"color": "#e5e9f2", "size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#8b95a7"},
                "bar": {"color": color},
                "bgcolor": "#161d2c",
                "borderwidth": 1,
                "bordercolor": "#232c40",
                "steps": [
                    {"range": [0, 50], "color": "#1c2438"},
                    {"range": [50, 80], "color": "#232c40"},
                    {"range": [80, 100], "color": "#2a3350"},
                ],
            },
        ))
        fig_gauge.update_layout(
            height=260, margin=dict(l=20, r=20, t=50, b=10),
            paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e5e9f2"},
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Class probability bar chart (both models)
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=TARGET_NAMES, y=nn_probs * 100, name="Neural Network",
            marker_color="#6d5ef8",
        ))
        fig_bar.add_trace(go.Bar(
            x=TARGET_NAMES, y=xgb_probs * 100, name="XGBoost",
            marker_color="#22d3ee",
        ))
        fig_bar.update_layout(
            barmode="group", height=280, title="Model Probability Comparison",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e5e9f2"}, yaxis_title="Probability (%)",
            legend=dict(orientation="h", y=1.15, x=0),
            margin=dict(l=10, r=10, t=60, b=10),
        )
        fig_bar.update_xaxes(gridcolor="#232c40")
        fig_bar.update_yaxes(gridcolor="#232c40")
        st.plotly_chart(fig_bar, use_container_width=True)

    # Full probability breakdown table
    st.markdown('<div class="card"><h3>Detailed Probability Breakdown</h3>', unsafe_allow_html=True)
    breakdown = pd.DataFrame({
        "Risk Level": TARGET_NAMES,
        "Neural Network": [f"{p*100:.2f}%" for p in nn_probs],
        "XGBoost": [f"{p*100:.2f}%" for p in xgb_probs],
        "Ensemble": [f"{p*100:.2f}%" for p in (nn_probs + xgb_probs) / 2],
    })
    st.dataframe(breakdown, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.info("Fill in the patient profile above across all tabs, then click **Analyze Diabetes Risk**.")