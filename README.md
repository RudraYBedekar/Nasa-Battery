# 🔋 QualityGuard: Battery Manufacturing Prediction Platform

A production-ready data science system for early battery quality detection. This platform leverages Random Forest and Isolation Forests to predict **Cycle Life** and **Manufacturing Defects** using only the first 100 cycles of charge/discharge data.

---

## 📸 Dashboard Preview

### 🔍 Deep Dive: Single Cell Analysis
The investigator view allows engineers to drill down into specific cells.
- **Pass Scenario**: Healthy fade curve with low resistance growth.
![Single Cell Pass](assets/screenshots/dashboard_pass.png)

- **High Risk Scenario**: Early degradation detected (Model Risk > 90%).
![Single Cell Fail](assets/screenshots/dashboard_fail.png)

### 📊 Fleet Overview
Visualize the entire production line's capacity distribution to spot trends and outliers.
![Fleet Overview](assets/screenshots/dashboard_fleet.png)

---

## 🚀 Key Features

| Feature | Description | Tech Stack |
| :--- | :--- | :--- |
| **Early Quality Prediction** | Classifies cells as "High Risk" vs "Pass" using early-cycle slopes. | `RandomForestClassifier` |
| **RUL Estimation** | Predicts total **Remaining Useful Life (Cycles)**. | `RandomForestRegressor` |
| **Anomaly Detection** | Unsupervised detection of 5% most deviant cells. | `IsolationForest` |
| **Interactive Dashboard** | Professional UI for Engineering & Quality Teams. | `Dash`, `Bootstrap`, `Plotly` |

---

## 🛠️ Project Structure

```bash
battery/
├── assets/                  # Dashboard assets (CSS, Images)
├── data/                    # Processed Parquet/CSV data
├── src/
│   ├── data_loader.py       # Data ingetion & cleaning
│   ├── feature_engineering.py # Degradation slope extraction
│   ├── labeling.py          # Quality ground-truth generation
│   ├── modeling.py          # Classification pipelines
│   └── advanced_modeling.py # RUL & Anomaly pipelines
├── dashboards/
│   └── dash_app.py          # Main Analytics Application
├── models/                  # Serialized ML models (.pkl)
└── main.py                  # CLI Entry point
```

## ⚡ Quick Start

### 1. Installation
Ensure you have Python 3.8+ installed.
```bash
pip install -r requirements.txt
```

### 2. Train the Models
Run the full ETL and Training pipeline. This processes the NASA dataset and saves models to `/models`.
```bash
python main.py
```

### 3. Launch the Dashboard
Start the local server to view analytics.
```bash
python dashboards/dash_app.py
```
> Access at: **http://127.0.0.1:8050**

---

## 🧠 Methodology

### Data Engineering
- **Source**: NASA Lithium-Ion Battery Aging Dataset.
- **Preprocessing**: 
    - Filtered invalid capacity measurements.
    - Normalized cycle indices across varying test IDs.
- **Feature Extraction**: Calculated linear slopes of **Capacity Fade** and **Resistance (Re)** growth over the first 100 cycles.

### Modeling Approach
1.  **Labeling**: Cells failing in the bottom 30% of the population are labeled `High_Risk`.
2.  **Training**: 
    - Stratified specific battery IDs to prevent data leakage.
    - Optimized for **Recall** to minimize missed defective units.
3.  **Advanced**: Added RUL Regression to provide specific cycle-life estimates for "High Risk" units.

---

*Built with Python, Dash, and Scikit-Learn.*
