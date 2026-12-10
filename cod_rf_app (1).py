# COD Removal Efficiency Predictor — Milestone 13 (Streamlit)
# ------------------------------------------------------------------
# Model: tuned Random Forest from Milestones 7-8 and 11
#   (RandomizedSearchCV, n_estimators=50, max_depth=10,
#    min_samples_leaf=3, min_samples_split=2, max_features=0.7,
#    25 features, random 64/16/20 split, seed 42)
# Inputs: 15 raw plant measurements. The 10 engineered features are
#   computed inside the app, exactly as in Milestone 5, so the user
#   only ever types in real plant readings.
# Run in Colab with:  !streamlit run cod_rf_app.py
# The file tuned_random_forest.joblib must sit in the same folder.

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="COD Removal Predictor", layout="wide")
st.title("COD Removal Efficiency Predictor")
st.caption("Milestone 13 prototype — tuned Random Forest (25 features) "
           "for the dock mixed-sewage plant.")

# ------------------------------------------------------------------
# 1. Inputs: labels, dataset ranges (min, median, max) and test row
# ------------------------------------------------------------------
RAW_INPUTS = ['COD_mg_L', 'BOD_mg_L', 'Total_Nitrogen_mg_L',
              'Total_Phosphorus_mg_L', 'Suspended_Solids_mg_L',
              'Oil_Grease_mg_L', 'Turbidity_NTU', 'Dissolved_Oxygen_mg_L',
              'Influent_Flow_m3_h', 'Aeration_Rate_m3_min',
              'Equalization_Tank_Level_pct', 'Chemical_Dosing_L_h',
              'Hydraulic_Retention_Time_h', 'Temperature_C', 'Month']

LABELS = {
    'COD_mg_L': 'Influent COD (mg/L)',
    'BOD_mg_L': 'BOD (mg/L)',
    'Total_Nitrogen_mg_L': 'Total Nitrogen (mg/L)',
    'Total_Phosphorus_mg_L': 'Total Phosphorus (mg/L)',
    'Suspended_Solids_mg_L': 'Suspended Solids (mg/L)',
    'Oil_Grease_mg_L': 'Oil and Grease (mg/L)',
    'Turbidity_NTU': 'Turbidity (NTU)',
    'Dissolved_Oxygen_mg_L': 'Dissolved Oxygen (mg/L)',
    'Influent_Flow_m3_h': 'Influent Flow (m3/h)',
    'Aeration_Rate_m3_min': 'Aeration Rate (m3/min)',
    'Equalization_Tank_Level_pct': 'Equalization Tank Level (%)',
    'Chemical_Dosing_L_h': 'Chemical Dosing (L/h)',
    'Hydraulic_Retention_Time_h': 'Hydraulic Retention Time (h)',
    'Temperature_C': 'Temperature (degree C)',
    'Month': 'Month (1-12)',
}

# (min, median, max) over the full 12,000-row dataset.
BOUNDS = {
    'COD_mg_L': (35.04, 210.18, 559.97),
    'BOD_mg_L': (8.03, 98.75, 309.96),
    'Total_Nitrogen_mg_L': (5.0, 31.39, 79.99),
    'Total_Phosphorus_mg_L': (0.5, 5.95, 18.0),
    'Suspended_Solids_mg_L': (12.06, 119.65, 420.0),
    'Oil_Grease_mg_L': (0.5, 17.76, 74.99),
    'Turbidity_NTU': (6.85, 102.51, 520.0),
    'Dissolved_Oxygen_mg_L': (0.8, 4.28, 7.2),
    'Influent_Flow_m3_h': (180.01, 557.6, 1099.49),
    'Aeration_Rate_m3_min': (5.0, 33.61, 74.7),
    'Equalization_Tank_Level_pct': (10.0, 61.16, 98.0),
    'Chemical_Dosing_L_h': (1.11, 9.01, 38.0),
    'Hydraulic_Retention_Time_h': (2.0, 11.69, 19.96),
    'Temperature_C': (12.0, 27.0, 40.0),
    'Month': (1, 5, 12),
}

# Dataset row 100 — the built-in test case (actual removal 58.68%).
ROW100 = {
    'COD_mg_L': 282.95, 'BOD_mg_L': 124.33, 'Total_Nitrogen_mg_L': 35.36,
    'Total_Phosphorus_mg_L': 8.66, 'Suspended_Solids_mg_L': 119.4,
    'Oil_Grease_mg_L': 23.38, 'Turbidity_NTU': 75.27,
    'Dissolved_Oxygen_mg_L': 4.79, 'Influent_Flow_m3_h': 694.08,
    'Aeration_Rate_m3_min': 30.61, 'Equalization_Tank_Level_pct': 77.24,
    'Chemical_Dosing_L_h': 19.61, 'Hydraulic_Retention_Time_h': 8.89,
    'Temperature_C': 30.15, 'Month': 11,
}

# ------------------------------------------------------------------
# 2. Load the tuned model (cached so it loads once per session)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    # Path relative to this file, not the working directory.
    model_path = Path(__file__).parent / "tuned_random_forest.joblib"
    return joblib.load(model_path)

try:
    model = load_model()
except FileNotFoundError:
    st.error("tuned_random_forest.joblib not found — upload it to the same "
             "folder as this app file and re-run.")
    st.stop()
except Exception as e:
    st.error("The saved model could not be loaded: " + str(e))
    st.info("This usually means the scikit-learn version on the server does "
            "not match the version that saved the model. Make sure "
            "requirements.txt pins scikit-learn==1.6.1 and the app runs on "
            "Python 3.12 (runtime.txt), then reboot the app.")
    st.stop()

# The model itself fixes the feature order (same as the M13 code:
# SELECTED is replaced by the model's own feature_names_in_).
SELECTED = list(model.feature_names_in_)


def build_features(raw):
    # Build the 25 model features from the 15 raw inputs.
    d = raw[RAW_INPUTS].copy()
    cod_load = d['COD_mg_L'] * d['Influent_Flow_m3_h'] / 1000.0
    d['BOD_COD_Ratio'] = d['BOD_mg_L'] / d['COD_mg_L']
    d['COD_to_N_Ratio'] = d['COD_mg_L'] / d['Total_Nitrogen_mg_L']
    d['COD_to_P_Ratio'] = d['COD_mg_L'] / d['Total_Phosphorus_mg_L']
    d['Air_to_Water_Ratio'] = d['Aeration_Rate_m3_min'] * 60.0 / d['Influent_Flow_m3_h']
    d['Aeration_per_COD_Load'] = d['Aeration_Rate_m3_min'] / cod_load
    d['Specific_Dosing_L_m3'] = d['Chemical_Dosing_L_h'] / d['Influent_Flow_m3_h']
    d['Dosing_per_COD_Load'] = d['Chemical_Dosing_L_h'] / cod_load
    d['HRT_to_COD_Ratio'] = d['Hydraulic_Retention_Time_h'] / d['COD_mg_L']
    d['Effective_HRT_h'] = d['Hydraulic_Retention_Time_h'] * (1.024 ** (d['Temperature_C'] - 20))
    d['Month_sin'] = np.sin(2 * np.pi * d['Month'] / 12.0)
    d['Month_cos'] = np.cos(2 * np.pi * d['Month'] / 12.0)
    return d[SELECTED]


# ------------------------------------------------------------------
# 3. Inputs (defaults = dataset medians; sliders stay in range)
# ------------------------------------------------------------------
st.subheader("Plant inputs")
# Defaults (dataset medians) on the first run.
if "in_COD_mg_L" not in st.session_state:
    for k in RAW_INPUTS:
        st.session_state[f"in_{k}"] = BOUNDS[k][1]

c1, c2 = st.columns(2)
with c1:
    load_clicked = st.button(
        "Load test row 100",
        help="Fills all inputs with dataset row 100 (actual removal 58.68%).")
with c2:
    reset_clicked = st.button(
        "Reset to median values",
        help="Fills all inputs with the dataset medians.")

if load_clicked:
    for k, v in ROW100.items():
        st.session_state[f"in_{k}"] = v
if reset_clicked:
    for k in RAW_INPUTS:
        st.session_state[f"in_{k}"] = BOUNDS[k][1]

left, right = st.columns(2)
for i, name in enumerate(RAW_INPUTS):
    lo, med, hi = BOUNDS[name]
    with left if i % 2 == 0 else right:
        if name == 'Month':
            st.slider(LABELS[name], 1, 12,
                      value=int(st.session_state[f"in_{name}"]),
                      key=f"in_{name}")
        else:
            st.number_input(LABELS[name], min_value=float(lo),
                            max_value=float(hi),
                            value=float(st.session_state[f"in_{name}"]),
                            key=f"in_{name}", format="%.2f")

# ------------------------------------------------------------------
# 4. Predict (updates live whenever an input changes)
# ------------------------------------------------------------------
raw = pd.DataFrame([{c: st.session_state[f"in_{c}"] for c in RAW_INPUTS}])
feats = build_features(raw)
eff = float(np.clip(model.predict(feats)[0], 45, 98))
cod_in = float(raw['COD_mg_L'].iloc[0])
eff_cod = cod_in * (1 - eff / 100.0)
removed = cod_in - eff_cod

st.subheader("Prediction")
m1, m2, m3 = st.columns(3)
m1.metric("Predicted removal efficiency", f"{eff:.2f} %")
m2.metric("Effluent COD", f"{eff_cod:.2f} mg/L")
m3.metric("COD removed", f"{removed:.2f} mg/L")

if eff <= 45.0:
    st.warning("Prediction is at the 45% floor — the lowest efficiency "
               "seen in the training data. The true value may be lower.")

result = pd.DataFrame({
    "Quantity": ["Influent COD (mg/L)", "Predicted removal efficiency (%)",
                 "Effluent COD (mg/L)", "COD removed (mg/L)"],
    "Value": [round(cod_in, 2), round(eff, 2), round(eff_cod, 2),
              round(removed, 2)],
})
st.dataframe(result, hide_index=True)

fig1, ax1 = plt.subplots()
ax1.bar(["Influent COD", "Effluent COD"], [cod_in, eff_cod])
ax1.set_ylabel("COD (mg/L)")
ax1.set_title("Influent vs Effluent COD")
fig2, ax2 = plt.subplots()
ax2.pie([removed, eff_cod], labels=["COD removed", "COD remaining"],
        autopct="%1.1f%%")
ax2.set_title("COD Removal")
p1, p2 = st.columns(2)
with p1:
    st.pyplot(fig1)
with p2:
    st.pyplot(fig2)

# ------------------------------------------------------------------
# 5. What the model actually saw (for the report)
# ------------------------------------------------------------------
with st.expander("Show the 10 engineered features (computed inside the app)"):
    eng = feats[[c for c in SELECTED if c not in RAW_INPUTS]].T
    eng.columns = ["Value"]
    st.dataframe(eng)

with st.expander("Model details"):
    st.write("**Model:** Random Forest Regressor (tuned, Milestone 11)")
    st.write("**Hyperparameters:** n_estimators = 50, max_depth = 10, "
             "min_samples_leaf = 3, min_samples_split = 2, "
             "max_features = 0.7, random_state = 42")
    st.write("**Features:** 25 (15 raw inputs + 10 engineered)")
    st.write("**Training split:** random 64% train / 16% validation / "
             "20% test, seed 42")
    st.write("**Prediction clipped to [45, 98]%** — the range of the "
             "training target. Inputs are limited to the dataset "
             "min-max range, so predictions stay inside what the "
             "model was trained on.")
