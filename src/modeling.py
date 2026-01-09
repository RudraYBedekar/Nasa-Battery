import pandas as pd
import numpy as np
# import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
import joblib
import os

def train_and_evaluate(features_df, labels_df):
    """
    Train and evaluate models.
    """
    # Merge data
    data = pd.merge(features_df, labels_df[['battery_id', 'is_high_risk']], on='battery_id')
    
    # Drop IDs for training
    X = data.drop(columns=['battery_id', 'is_high_risk'])
    y = data['is_high_risk']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        # 'XGBoost': xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000)
    }
    
    results = {}
    best_model = None
    best_auc = 0
    
    print("\nModel Evaluation Results:")
    print("-" * 30)
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'AUC-ROC': auc
        }
        
        print(f"{name}: AUC={auc:.3f}, Precision={prec:.3f}, Recall={rec:.3f}")
        
        if auc > best_auc:
            best_auc = auc
            best_model = model
            
    # Save best model
    if not os.path.exists('models'):
        os.makedirs('models')
        
    joblib.dump(best_model, 'models/best_quality_model.pkl')
    print(f"\nBest Model saved: {best_model.__class__.__name__}")
    
    return results, best_model, X_test, y_test
