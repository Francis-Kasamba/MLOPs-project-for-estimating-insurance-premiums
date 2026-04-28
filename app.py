"""
Streamlit app for insurance premium prediction with dashboard.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.pipelines.inference_pipeline import run_inference_pipeline
from src.data.load_data import load_data
from src.features.build_features import build_features


st.set_page_config(page_title="Insurance Premium Predictor", layout="wide")

# Sidebar branding
with st.sidebar:
    st.title("🏥 Premium Predictor")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        options=["🔮 Predict Premium", "📊 Dashboard"],
        help="Choose a section to explore"
    )

# Load data and model
@st.cache_resource
def load_artifacts():
    """Load trained model and dataset."""
    model_path = Path("models") / "premium_model.joblib"
    metrics_path = Path("models") / "training_metrics.json"
    data_path = Path("data") / "raw" / "medical_insurance.csv"
    
    with open(metrics_path) as f:
        metrics = json.load(f)
    
    df = load_data(data_path)
    return metrics, df


metrics, raw_df = load_artifacts()

if page == "🔮 Predict Premium":
    st.title("Premium Prediction Engine")
    st.markdown(
        "Enter customer details below to get an estimated insurance premium."
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider(
            "Age",
            min_value=18,
            max_value=80,
            value=35,
            help="Customer age in years"
        )
        bmi = st.slider(
            "BMI (Body Mass Index)",
            min_value=15.0,
            max_value=55.0,
            value=25.5,
            step=0.1,
            help="BMI value (weight in kg / height in m²)"
        )
        children = st.slider(
            "Number of Children",
            min_value=0,
            max_value=10,
            value=1,
            help="Number of dependent children"
        )
    
    with col2:
        gender = st.selectbox(
            "Gender",
            options=["male", "female"],
            help="Customer gender"
        )
        discount_eligibility = st.selectbox(
            "Discount Eligibility",
            options=["yes", "no"],
            help="Eligible for company discount?"
        )
        region = st.selectbox(
            "Region",
            options=["northeast", "northwest", "southeast", "southwest"],
            help="Geographic region"
        )
    
    if st.button("🎯 Predict Premium", use_container_width=True):
        customer_data = {
            "age": age,
            "bmi": bmi,
            "children": children,
            "gender": gender,
            "discount_eligibility": discount_eligibility,
            "region": region,
        }
        
        with st.spinner("Calculating premium..."):
            prediction = run_inference_pipeline([customer_data])[0]
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Estimated Monthly Premium",
                f"${prediction:.2f}",
                help="Predicted insurance premium per month"
            )
        
        with col2:
            annual = prediction * 12
            st.metric(
                "Estimated Annual Premium",
                f"${annual:.2f}",
                help="Predicted annual premium"
            )
        
        # Summary
        st.markdown("### Customer Profile")
        summary_df = pd.DataFrame([customer_data])
        st.dataframe(summary_df, use_container_width=True)


elif page == "📊 Dashboard":
    st.title("Model Dashboard")
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("R² Score", f"{metrics['r2']:.4f}", help="Model accuracy (1.0 = perfect)")
    with col2:
        st.metric("RMSE", f"${metrics['rmse']:.2f}", help="Root Mean Squared Error")
    with col3:
        st.metric("MAE", f"${metrics['mae']:.2f}", help="Mean Absolute Error")
    with col4:
        st.metric("MSE", f"${metrics['mse']:.2f}", help="Mean Squared Error")
    
    st.markdown("---")
    
    # EDA section
    st.header("Exploratory Data Analysis")
    
    features, target = build_features(raw_df)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Premium Distribution")
        fig = px.histogram(
            raw_df,
            x="premium",
            nbins=40,
            labels={"premium": "Monthly Premium ($)", "count": "Frequency"}
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Premium by Gender")
        fig = px.box(
            raw_df,
            x="gender",
            y="premium",
            title="Premium Distribution by Gender",
            labels={"premium": "Monthly Premium ($)", "gender": "Gender"}
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Age vs Premium")
        fig = px.scatter(
            raw_df,
            x="age",
            y="premium",
            color="gender",
            title="Age vs Premium (colored by gender)",
            labels={"age": "Age (years)", "premium": "Monthly Premium ($)"},
            opacity=0.6
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("BMI vs Premium")
        fig = px.scatter(
            raw_df,
            x="bmi",
            y="premium",
            color="discount_eligibility",
            title="BMI vs Premium (colored by discount eligibility)",
            labels={"bmi": "BMI", "premium": "Monthly Premium ($)"},
            opacity=0.6
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Regional analysis
    st.subheader("Premium by Region")
    region_avg = raw_df.groupby("region")["premium"].agg(["mean", "count"]).reset_index()
    region_avg.columns = ["Region", "Avg Premium", "Count"]
    
    fig = px.bar(
        region_avg,
        x="Region",
        y="Avg Premium",
        title="Average Premium by Region",
        labels={"Avg Premium": "Average Monthly Premium ($)", "Region": "Region"},
        color="Avg Premium",
        color_continuous_scale="Blues"
    )
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Data overview
    st.markdown("---")
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(raw_df))
    with col2:
        st.metric("Features Used", features.shape[1])
    with col3:
        st.metric("Premium Range", f"${raw_df['premium'].min():.2f} - ${raw_df['premium'].max():.2f}")
    
    st.dataframe(raw_df.describe().T, use_container_width=True)


st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; font-size: 0.8em; color: #888;'>
    
    </div>
    """,
    unsafe_allow_html=True
)
