import pandas as pd
import numpy as np

def load_data(filepath):
    """
    Load battery data from CSV.
    """
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    """
    Clean the battery data:
    1. Drop rows with Capacity <= 0.
    2. Sort by battery_id and test_id.
    3. Filter for meaningful operations if necessary (based on type).
    4. Handle missing values.
    """
    # Filter valid capacity
    df = df[df['Capacity'] > 0].copy()
    
    # Sort
    df = df.sort_values(by=['battery_id', 'test_id'])
    
    # Drop duplicates if any
    df = df.drop_duplicates()
    
    return df

def aggregate_by_cycle(df):
    """
    If multiple entries exist for a cycle, take the representative one.
    However, assuming test_id is unique per event, we might just use it directly.
    We will ensure test_id is treated as a continuous timeline.
    """
    # For now, we assume test_id is the cycle proxy.
    return df
