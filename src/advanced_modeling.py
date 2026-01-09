import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

def train_rul_model(features_df, labels_df):
    """
    Train a Regression model to predict Total Battery Life (Cycle Life).
    Input: Early cycle features.
    Target: 'eol_cycle' from labels.
    """
    print("\n--- Training RUL Regression Model ---")
    
    # Merge features with target
    data = pd.merge(features_df, labels_df[['battery_id', 'eol_cycle']], on='battery_id')
    
    X = data.drop(columns=['battery_id', 'eol_cycle'])
    y = data['eol_cycle']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"RUL Model Performance: MAE={mae:.2f} cycles, R2={r2:.3f}")
    
    # Save
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(model, 'models/rul_model.pkl')
    print("RUL Model saved to models/rul_model.pkl")
    
    return model, mae

def train_anomaly_model(features_df):
    """
    Train an Unsupervised Anomaly Detection model (Isolation Forest).
    Goal: Identify outlier batteries based on early performance.
    """
    print("\n--- Training Anomaly Detection Model ---")
    
    X = features_df.drop(columns=['battery_id'])
    
    # Contamination = expected % of outliers. Let's assume 5%.
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X)
    
    # Predict (-1 = outlier, 1 = inlier)
    preds = model.predict(X)
    n_outliers = (preds == -1).sum()
    
    print(f"Anomaly Detection: Identified {n_outliers} anomalies out of {len(X)} batteries.")
    
    # Save
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(model, 'models/anomaly_model.pkl')
    print("Anomaly Model saved to models/anomaly_model.pkl")
    
    return model
