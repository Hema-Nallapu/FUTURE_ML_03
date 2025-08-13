# dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px

st.set_page_config(page_title="🚀 Futuristic Customer Segmentation", layout="wide")

MODEL_FILE = "kmeans_model.pkl"
SCALER_FILE = "scaler.pkl"
COLUMNS_FILE = "model_columns.pkl"

# Load artifacts
@st.cache_resource
def load_artifacts():
    model = pickle.load(open(MODEL_FILE, "rb"))
    scaler = pickle.load(open(SCALER_FILE, "rb"))
    model_cols = pickle.load(open(COLUMNS_FILE, "rb"))
    return model, scaler, model_cols

model, scaler, model_cols = load_artifacts()

# Futuristic styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700&display=swap');

    html, body, [class*="css"] {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%) !important;
        color: white;
        font-family: 'Orbitron', sans-serif;
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 18px;
        box-shadow: 0 8px 32px rgba(31,38,135,0.37);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<div class='glass-card'><h1>🚀 AI-Powered Customer Segmentation</h1><p>Identify customer groups using K-Means clustering</p></div>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔮 Predict Single Customer", "📊 Batch Upload & Visualization"])

with tab1:
    st.subheader("🔍 Single Prediction")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=10, max_value=100, value=30)
    with col2:
        income = st.number_input("Annual Income (k$)", min_value=10, max_value=150, value=60)
    with col3:
        spend = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=50)

    if st.button("✨ Predict Segment"):
        row = pd.DataFrame([[age, income, spend]], columns=model_cols)
        row_scaled = scaler.transform(row)
        label = int(model.predict(row_scaled)[0])
        st.success(f"Predicted Segment: {label}")

with tab2:
    st.subheader("📂 Upload CSV for Batch Segmentation")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if all(col in df.columns for col in model_cols):
            clean = df[model_cols].fillna(df[model_cols].median(numeric_only=True))
            clean_scaled = scaler.transform(clean)
            df["Segment"] = model.predict(clean_scaled)

            st.dataframe(df.head())

            fig = px.scatter(df, x="Annual Income (k$)", y="Spending Score (1-100)",
                             color="Segment", hover_data=["Age"],
                             title="Customer Segments")
            st.plotly_chart(fig, use_container_width=True)

            st.download_button("⬇️ Download Segmented Data",
                               data=df.to_csv(index=False).encode('utf-8'),
                               file_name="segmented_customers.csv",
                               mime="text/csv")
        else:
            st.error(f"CSV must contain columns: {model_cols}")
