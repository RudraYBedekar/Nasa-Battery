import sys
import os
import pandas as pd
from src.data_loader import load_data, clean_data
from src.feature_engineering import extract_features
from src.labeling import generate_labels
from src.modeling import train_and_evaluate
import warnings

warnings.filterwarnings('ignore')

def main():
    print("Starting Battery Quality Prediction Pipeline...")
    
    # 1. Load Data
    data_path = 'Battery_Data_Cleaned.csv'
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
        
    print("Loading data...")
    df = load_data(data_path)
    df = clean_data(df)
    print(f"Data loaded: {len(df)} records, {df['battery_id'].nunique()} batteries.")
    
    # 2. Feature Engineering
    print("Extracting features (first 100 cycles)...")
    features_df = extract_features(df, n_early_cycles=100)
    print(f"Features extracted for {len(features_df)} batteries.")
    
    if features_df.empty:
        print("No features extracted. Exiting.")
        return

    # 3. Labeling
    print("Generating quality labels...")
    labels_df = generate_labels(df)
    print(f"Labels generated. High Risk Count: {labels_df['is_high_risk'].sum()} / {len(labels_df)}")
    
    # 4. Modeling (Classification)
    print("Training Classification models...")
    results, best_model, X_test, y_test = train_and_evaluate(features_df, labels_df)
    
    # 5. Advanced Modeling (RUL & Anomaly)
    from src.advanced_modeling import train_rul_model, train_anomaly_model
    rul_model, mae = train_rul_model(features_df, labels_df)
    anomaly_model = train_anomaly_model(features_df)
    
    print("\nPipeline Complete.")
    print("Run `python dashboards/dash_app.py` to view the dashboard.")

if __name__ == "__main__":
    main()
