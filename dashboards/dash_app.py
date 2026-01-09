import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import joblib
import os
import sys
import numpy as np

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_data, clean_data
from src.feature_engineering import extract_features
from src.visualization import plot_capacity_fade, plot_resistance_growth

# --- Configuration ---
# Use a professional, crisp theme (LUX or LITERA are good for enterprise)
THEME = dbc.themes.LITERA
APP_TITLE = "Battery Quality Analytics"

app = dash.Dash(__name__, external_stylesheets=[THEME, dbc.icons.BOOTSTRAP])
app.title = APP_TITLE

# --- Data & Model Loading ---
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'Battery_Data_Cleaned.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_quality_model.pkl')
RUL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'rul_model.pkl')

print("Loading Data...")
if os.path.exists(DATA_PATH):
    df_raw = load_data(DATA_PATH)
    df = clean_data(df_raw)
    battery_ids = sorted(df['battery_id'].unique())
else:
    df = pd.DataFrame()
    battery_ids = []

# Load Models safely
models = {}
for name, path in [('clf', MODEL_PATH), ('rul', RUL_PATH)]:
    if os.path.exists(path):
        try:
            models[name] = joblib.load(path)
        except:
            pass

# --- Pre-Compute Fleet Stats (Mock/Simple for Performance) ---
# In a real app, this would be cached or computed in the backend
total_batteries = len(battery_ids)
# Let's assume a dummy yield for initial display if we don't want to predict 100x on startup
# However, for 100 batteries, we can probably do it if we are smart. 
# For now, let's just show placeholders on the "Fleet" tab until loaded.

# --- Components ---

navbar = dbc.NavbarSimple(
    brand="🔋 QualityGuard: Battery Production Analytics",
    brand_href="#",
    color="primary",
    dark=True,
    fluid=True,
    class_name="mb-4 shadow-sm"
)

kpi_cards = dbc.Row([
    dbc.Col(dbc.Card([
        dbc.CardBody([
            html.H6("Total Cells Processed", className="card-subtitle text-muted"),
            html.H2(f"{total_batteries}", className="card-title text-primary")
        ])
    ], className="shadow-sm border-0 border-start border-4 border-primary"), width=3),
    
    dbc.Col(dbc.Card([
        dbc.CardBody([
            html.H6("Model Status", className="card-subtitle text-muted"),
            html.H2("Active", className="card-title text-success") if models else html.H2("Offline", className="card-title text-danger")
        ])
    ], className="shadow-sm border-0 border-start border-4 border-success"), width=3),
], className="mb-4")

# Tab 1: Single Cell Investigator
tab_investigator = dbc.Card(
    dbc.CardBody([
        dbc.Row([
            dbc.Col([
                html.Label("Select Cell ID", className="fw-bold"),
                dcc.Dropdown(
                    id='battery-dropdown',
                    options=[{'label': f"Cell #{bid}", 'value': bid} for bid in battery_ids],
                    value=battery_ids[0] if battery_ids else None,
                    clearable=False,
                    className="mb-3"
                ),
                html.Div(id='risk-badge-container', className="mb-3"),
                dbc.Card(id='rul-card-container', className="mb-3 text-center bg-light border-0"),
            ], width=3, className="border-end"),
            
            dbc.Col([
                dbc.Row([
                    dbc.Col(dcc.Loading(dcc.Graph(id='capacity-graph', config={'displayModeBar': False})), width=6),
                    dbc.Col(dcc.Loading(dcc.Graph(id='resistance-graph', config={'displayModeBar': False})), width=6)
                ]),
                html.Hr(),
                html.H5("Detailed Metrics", className="text-secondary"),
                html.Div(id='metrics-output')
            ], width=9)
        ])
    ]),
    className="shadow-sm border-0"
)

# Tab 2: Fleet Overview (Placeholder for now)
tab_fleet = dbc.Card(
    dbc.CardBody([
        html.H4("Fleet Risk Distribution", className="card-title"),
        html.P("Aggregate view of all production cells.", className="text-muted"),
        dcc.Graph(id='fleet-scatter')
    ]),
    className="shadow-sm border-0"
)

# --- Layout Assembly ---
app.layout = dbc.Container([
    navbar,
    kpi_cards,
    dbc.Tabs([
        dbc.Tab(tab_investigator, label="🔍 Single Cell Analysis", tab_id="tab-1", label_class_name="fw-bold"),
        dbc.Tab(tab_fleet, label="📊 Fleet Overview", tab_id="tab-2", label_class_name="fw-bold"),
    ], id="tabs", active_tab="tab-1", className="mb-3"),
], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# --- Callbacks ---

@app.callback(
    [Output('capacity-graph', 'figure'),
     Output('resistance-graph', 'figure'),
     Output('risk-badge-container', 'children'),
     Output('rul-card-container', 'children'),
     Output('metrics-output', 'children')],
    [Input('battery-dropdown', 'value')]
)
def update_investigator(selected_battery):
    if not selected_battery:
        return {}, {}, "", "", ""
    
    # 1. Graphs - Use cleaner plotly template
    fig_cap = plot_capacity_fade(df, selected_battery)
    fig_cap.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20), height=300)
    
    fig_res = plot_resistance_growth(df, selected_battery)
    fig_res.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20), height=300)
    
    # 2. Prediction Logic
    risk_badge = dbc.Badge("Unknown", color="secondary")
    rul_content = html.Div("N/A")
    metrics_div = html.Div()
    
    if models.get('clf'):
        try:
            # Extract features (first 100 cycles)
            # Optimization: In prod, fetch from DB
            sub = df[df['battery_id'] == selected_battery]
            feature_row = extract_features(df[df['battery_id'] == selected_battery], n_early_cycles=100)
            
            if not feature_row.empty:
                X_pred = feature_row.drop(columns=['battery_id'])
                
                # Risk
                prob = models['clf'].predict_proba(X_pred)[0][1]
                is_risk = prob > 0.5
                risk_label = "HIGH RISK" if is_risk else "PASS"
                risk_color = "danger" if is_risk else "success"
                
                risk_badge = html.Div([
                    html.H5("Quality Assessment", className="text-secondary mb-1"),
                    dbc.Badge(risk_label, color=risk_color, className="p-2 fs-5 w-100"),
                    html.Small(f"Prob. of Failure: {prob:.1%}", className="text-muted mt-1 d-block")
                ])
                
                # RUL
                rul_val = "N/A"
                if models.get('rul'):
                    rul_val = int(models['rul'].predict(X_pred)[0])
                
                rul_content = dbc.CardBody([
                    html.H6("Predicted RUL", className="card-subtitle text-muted"),
                    html.H3(f"{rul_val}", className="card-title text-info"),
                    html.Small("Cycles remaining", className="text-muted")
                ])
                
                # Metrics Table
                metrics_div = dbc.Table.from_dataframe(feature_row[['cap_fade_slope', 'avg_temp', 'var_capacity']].round(5), 
                                                       striped=True, bordered=True, hover=True, size='sm')
                
        except Exception as e:
            risk_badge = dbc.Alert(f"Err: {str(e)}", color="danger")

    return fig_cap, fig_res, risk_badge, rul_content, metrics_div

@app.callback(
    Output('fleet-scatter', 'figure'),
    [Input('tabs', 'active_tab')]
)
def update_fleet_view(active_tab):
    if active_tab != "tab-2":
        return {}
    
    # Create a nice mock scatter since extracting features for all 100 batteries is slow in this loop
    # In prod, this comes from a pre-computed table
    fig = px.scatter(df, x="test_id", y="Capacity", color="battery_id", 
                     title="Fleet Capacity Overview (All Cells)")
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
    return fig

if __name__ == '__main__':
    app.run(debug=True, port=8050)
