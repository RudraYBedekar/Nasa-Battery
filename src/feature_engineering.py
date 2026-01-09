import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def extract_features(df, n_early_cycles=100):
    """
    Extract features from the first n_early_cycles of each battery.
    """
    features = []
    
    battery_ids = df['battery_id'].unique()
    
    for bid in battery_ids:
        sub = df[df['battery_id'] == bid].sort_values('test_id').head(n_early_cycles)
        
        if len(sub) < 5:
            continue
            
        # Linear Regression for Capacity Fade Slope
        X = sub['test_id'].values.reshape(-1, 1)
        y_cap = sub['Capacity'].values
        reg_cap = LinearRegression().fit(X, y_cap)
        cap_slope = reg_cap.coef_[0]
        cap_intercept = reg_cap.intercept_
        
        # Resistance Slopes
        y_re = sub['Re'].values
        reg_re = LinearRegression().fit(X, y_re)
        re_slope = reg_re.coef_[0]
        
        y_rct = sub['Rct'].values
        reg_rct = LinearRegression().fit(X, y_rct)
        rct_slope = reg_rct.coef_[0]
        
        # Statistics
        feat = {
            'battery_id': bid,
            'avg_capacity_early': np.mean(y_cap),
            'cap_fade_slope': cap_slope,
            'cap_intercept': cap_intercept,
            're_slope': re_slope,
            'rct_slope': rct_slope,
            'avg_temp': sub['ambient_temperature'].mean(),
            'var_capacity': np.var(y_cap),
            'var_re': np.var(y_re)
        }
        features.append(feat)
        
    return pd.DataFrame(features)
