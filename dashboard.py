import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Reservoir Outflow Predictor", layout="centered")
model = joblib.load('random_forest_model.pkl')
data = pd.read_csv('Dataset.csv')

st.title("💧 Reservoir Outflow Predictor")
st.caption("Monthly estimate for Bhakra reservoir from 1989-2009 data. "
           "Research demo only: typical error is large (RMSE about 793 MCM), "
           "so do not use it for dam operation.")

col1, col2 = st.columns(2)
inputs = {}
for col, name, label in [(col1, 'INFLOW', 'Inflow (MCM)'),
                         (col1, 'EVAPORATION', 'Evaporation (MCM)'),
                         (col2, 'RESERVOIR LEVEL', 'Reservoir level (m)'),
                         (col2, 'RESERVOIR STORAGE', 'Reservoir storage (BCM)')]:
    low, high = float(data[name].min()), float(data[name].max())
    inputs[name] = col.number_input(label, min_value=low, max_value=high,
                                    value=float(data[name].median()),
                                    help=f"Range in the training data: {low} to {high}")

if st.button("Predict Outflow"):
    outflow = model.predict(pd.DataFrame([inputs]))[0]
    st.success(f"Predicted monthly outflow: **{outflow:,.0f} MCM**")

st.subheader("Sample data")
st.dataframe(data.head())
