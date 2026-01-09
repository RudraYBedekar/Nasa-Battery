import pandas as pd
import numpy as np

def generate_labels(df, failure_threshold=0.8, cycle_limit=None):
    """
    Generate Pass/Fail labels based on battery life.
    
    Logic:
    1. Determine Initial Capacity (avg of first 5 cycles).
    2. Find the cycle number where Capacity drops below failure_threshold * Initial Capacity.
    3. If End-of-Life (EOL) Cycle < threshold (e.g., median of dataset), label as 'High Risk' (1), else 'Pass' (0).
    """
    labels = []
    battery_ids = df['battery_id'].unique()
    
    for bid in battery_ids:
        sub = df[df['battery_id'] == bid].sort_values('test_id')
        
        # Clean zeros if any sneak in
        sub = sub[sub['Capacity'] > 0.1]
        
        if len(sub) < 10:
            continue
            
        initial_cap = sub.head(5)['Capacity'].mean()
        eol_cap = initial_cap * failure_threshold
        
        # Find index where capacity < eol_cap
        failure_rows = sub[sub['Capacity'] < eol_cap]
        
        if len(failure_rows) > 0:
            eol_cycle = failure_rows['test_id'].min()
        else:
            eol_cycle = sub['test_id'].max() # Didn't fail in recorded history
            
        labels.append({
            'battery_id': bid,
            'eol_cycle': eol_cycle,
            'initial_capacity': initial_cap
        })
        
    label_df = pd.DataFrame(labels)
    
    # Define "High Risk" as bottom 25% of life (early failers)
    # Or strict threshold. Let's use quantile for "Production" justification.
    threshold_cycle = label_df['eol_cycle'].quantile(0.3) 
    
    label_df['is_high_risk'] = (label_df['eol_cycle'] < threshold_cycle).astype(int)
    
    return label_df
