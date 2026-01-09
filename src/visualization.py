import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def plot_capacity_fade(df, battery_id=None):
    """
    Plot capacity degradation over cycles.
    """
    if battery_id:
        sub = df[df['battery_id'] == battery_id]
        title = f'Capacity Fade for Battery {battery_id}'
    else:
        sub = df
        title = 'Capacity Fade Overview'
        
    fig = px.scatter(sub, x='test_id', y='Capacity', color='battery_id', title=title)
    fig.update_layout(xaxis_title='Cycle (Test ID)', yaxis_title='Capacity (Ah)')
    return fig

def plot_resistance_growth(df, battery_id):
    """
    Plot resistance (Re) growth.
    """
    sub = df[df['battery_id'] == battery_id]
    fig = px.line(sub, x='test_id', y='Re', title=f'Internal Resistance Growth (Battery {battery_id})')
    fig.update_layout(xaxis_title='Cycle', yaxis_title='Resistance (Re)')
    return fig

def plot_feature_importance(model, feature_names):
    """
    Plot feature importance for tree-based models.
    """
    import pandas as pd
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        df_imp = df_imp.sort_values('Importance', ascending=True)
        
        fig = px.bar(df_imp, x='Importance', y='Feature', orientation='h', title='Feature Importance')
        return fig
    return None
