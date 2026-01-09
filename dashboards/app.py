import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os
import sys

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_data, clean_data
from src.visualization import plot_capacity_fade, plot_resistance_growth, plot_feature_importance

st.set_page_config(page_title="Battery Manufacturing Quality Platform", layout="wide")

st.title("🔋 Battery Cell Manufacturing Quality Prediction")

@st.cache_data
def get_data():
    df = load_data('Battery_Data_Cleaned.csv') # Path relative to root execution
    return clean_data(df)

@st.cache_resource
def get_model():
    if os.path.exists('models/best_quality_model.pkl'):
        return joblib.load('models/best_quality_model.pkl')
    return None

try:
    df = get_data()
    model = get_model()
except Exception as e:
    st.error(f"Error loading data or model: {e}")
    st.stop()

# Sidebar
st.sidebar.header("Controls")
battery_ids = sorted(df['battery_id'].unique())
selected_battery = st.sidebar.selectbox("Select Battery ID", battery_ids)

# Main Dashboard
col1, col2 = st.columns(2)

with col1:
    st.subheader("Capacity Degradation")
    fig_cap = plot_capacity_fade(df, selected_battery)
    st.plotly_chart(fig_cap, use_container_width=True)

with col2:
    st.subheader("Internal Resistance Growth")
    fig_res = plot_resistance_growth(df, selected_battery)
    st.plotly_chart(fig_res, use_container_width=True)

# Prediction Section
st.markdown("---")
st.subheader("Quality Risk Assessment")

if model:
    # We need to extract features for this single battery on the fly
    # In prod, this would be computed or cached. Here we re-compute for demo.
    from src.feature_engineering import extract_features
    
    feature_row = extract_features(df[df['battery_id'] == selected_battery], n_early_cycles=100)
    
    if not feature_row.empty:
        # Predict
        prob = model.predict_proba(feature_row.drop(columns=['battery_id']))[0][1]
        decision = "High Risk" if prob > 0.5 else "Pass"
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Risk Score", f"{prob:.2%}")
        c2.metric("Quality Decision", decision)
        
        if decision == "High Risk":
            st.error(f"⚠️ Battery {selected_battery} is predicted to fail early based on early-cycle data.")
        else:
            st.success(f"✅ Battery {selected_battery} looks healthy.")
            
        # Explainability (Feature Importance)
        if hasattr(model, 'feature_importances_'):
            st.markdown("### Key Risk Drivers")
            features = feature_row.drop(columns=['battery_id']).columns
            fig_imp = plot_feature_importance(model, features)
            if fig_imp:
                st.plotly_chart(fig_imp)
    else:
        st.warning("Not enough data to generate prediction (Need > 5 cycles).")

else:
    st.info("Model not found. Please run `python main.py` to train the model.")
