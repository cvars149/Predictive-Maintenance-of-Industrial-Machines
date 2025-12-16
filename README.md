# Predictive Maintenance of Industrial Machines

A hybrid approach combining supervised regression and unsupervised anomaly detection for predictive maintenance of algae cultivation systems, demonstrating how machine learning can identify operational anomalies before equipment failure.

## 📖 Table of Contents

- [Overview](#overview)
- [Methodology](#methodology)
- [Implementation](#implementation)
- [Results & Interpretation](#results--interpretation)
- [Usage](#usage)
- [Requirements](#requirements)

---

## 🎯 Overview

This project implements a **dual-method anomaly detection system** for predictive maintenance:

1. **Supervised Approach**: Trains regression models to predict chlorophyll-a concentration, then flags points with high prediction errors as anomalies
2. **Unsupervised Approach**: Uses Isolation Forest to detect multivariate outliers in sensor readings without relying on target predictions

**Use Case**: Algae cultivation raceways where sensor data (irradiance, temperature, pH, oxygen, nutrients) is continuously monitored. Anomalies may indicate equipment malfunction, contamination, or process drift requiring intervention.

**Key Innovation**: Compares supervised vs unsupervised anomaly detection to understand:
- Which anomalies are predictable from normal patterns (high residuals)
- Which anomalies represent truly novel system states (isolation outliers)

---

## 📐 Methodology

### Data Structure

**Input**: `algae.mat` containing multiple raceway time series with 13 variables:
- **Environmental**: `irradiance`, `temperature`, `salinity`
- **Chemical**: `pH`, `oxygen`, `DIC`, `nitrate`, `phosphate`
- **Biological**: `chlorophyll_a` (target), `density`
- **Fluorescence**: `PAM0`, `PAM8`, `PAM16`

**Target**: Predict `chlorophyll_a` concentration (indicator of algae health/productivity)

### Approach 1: Supervised Anomaly Detection

**Rationale**: If a regression model trained on normal operation fails to predict a point accurately, that point may represent abnormal conditions.

**Pipeline**:
```
Data → StandardScaler → Train/Test Split → Regression Models → Residual Analysis → Top 5% Flagged
```

**Models Tested**:
- **Linear Regression**: Baseline, assumes linear relationships
- **Lasso (L1)**: Feature selection via sparsity
- **Ridge (L2)**: Handles multicollinearity via regularization
- **ElasticNet**: Combines L1 and L2 penalties

**Hyperparameter Tuning**: GridSearchCV with 5-fold CV optimizing MSE

**Anomaly Definition**:
```
residual = |y_true - y_pred|
anomalies = top 5% largest residuals (train + test)
```

**Interpretation**: High-residual points indicate the model failed to predict chlorophyll-a from sensor readings, suggesting unusual operating conditions.

### Approach 2: Unsupervised Anomaly Detection

**Rationale**: Isolation Forest detects multivariate outliers by measuring how easily points can be isolated in feature space—no target variable needed.

**Algorithm**: Isolation Forest
- Builds random decision trees that split feature space
- Outliers require fewer splits to isolate (shorter path length)
- Contamination parameter controls anomaly fraction

**Tuning Grid**:
```python
contamination: [0.1, 0.15, 0.2]     # Expected anomaly fraction
n_estimators:  [500, 750, 1000]     # Number of trees
max_samples:   ['auto', 0.75]       # Subsampling ratio
```

**Selection Criterion**: Maximize separation between normal and anomalous decision scores:
```
separation = mean(scores_normal) - mean(scores_anomalous)
```

**Interpretation**: Flagged points are multivariate outliers—combinations of sensor readings rarely observed together, regardless of chlorophyll-a predictability.

### Method Comparison

**Jaccard Similarity**:
```
J = |supervised ∩ unsupervised| / |supervised ∪ unsupervised|
```

**Interpretation**:
- **High overlap (J → 1)**: Both methods agree; anomalies are both unpredictable and unusual
- **Low overlap (J → 0)**: Methods capture different types of anomalies:
  - **Supervised-only**: Predictable sensor patterns but surprising chlorophyll-a (biological anomalies)
  - **Unsupervised-only**: Unusual sensor combinations but expected chlorophyll-a (operational anomalies)

---

## 💻 Implementation

### Project Structure
```
├── algae.mat              # MATLAB data file (time series from raceways)
├── code.py                # Main analysis script
├── req                    # Requirements file
└── README.md              # This file
```

### Key Functions

#### `load_raceways(mat_path)`
Loads MATLAB struct array containing raceway data.

**Returns**: Array of raceway objects with time series for each variable.

#### `simple_extract(rw)`
Extracts aligned time series from a single raceway object.

**Handles**: Variable-length arrays by truncating to minimum length across all variables.

**Returns**: Pandas DataFrame with time-aligned sensor readings.

#### Main Pipeline

**1. Data Loading & Preprocessing**
```python
raceways = load_raceways('algae.mat')
df = pd.concat([simple_extract(rw) for rw in raceways], ignore_index=True).dropna()
X, y = df[features], df['chlorophyll_a']
X_scaled = StandardScaler().fit_transform(X)
```

**2. Supervised Regression**
```python
models = {
    "Linear": LinearRegression(),
    "Lasso": GridSearchCV(Lasso(), param_grid, cv=5),
    "Ridge": GridSearchCV(Ridge(), param_grid, cv=5),
    "ElasticNet": GridSearchCV(ElasticNet(), param_grid, cv=5)
}
best_model = max(models, key=lambda m: r2_score(y_test, models[m].predict(X_test)))
```

**3. Residual-Based Anomalies**
```python
residuals = |y_true - best_model.predict(X)|
top_5_percent = argsort(residuals)[-k:]  # k = 5% of dataset
```

**4. Isolation Forest Tuning**
```python
best_params = grid_search_IF(X_scaled, param_grid)
iso_model = IsolationForest(**best_params).fit(X_scaled)
unsup_anomalies = iso_model.predict(X_scaled) == -1
```

**5. Comparison & Visualization**
```python
jaccard = len(sup_anom ∩ unsup_anom) / len(sup_anom ∪ unsup_anom)
# Plot residuals over time with anomalies highlighted
# Plot each feature time series with IF anomalies marked
```

---

## 📊 Results & Interpretation

### Regression Performance

**Typical Output**:
```
=== Supervised Regression Results ===
Linear      R²=0.7234  MSE=12.4531
Lasso       R²=0.7189  MSE=12.6542
Ridge       R²=0.7241  MSE=12.4219
ElasticNet  R²=0.7198  MSE=12.5987

>>> Best model: Ridge <<<
```

**Interpretation**:
- R² ≈ 0.72 indicates ~72% of chlorophyll-a variance explained by sensor readings
- Ridge typically wins due to multicollinearity among sensors (temperature/irradiance/oxygen correlated)
- Remaining 28% variance may include biological stochasticity or measurement noise

### Anomaly Detection Results

**Typical Output**:
```
=== Tuning IsolationForest ===
Best IF params: {'contamination': 0.15, 'n_estimators': 750, 'max_samples': 0.75}
Separation: 0.342

Detected 245 unsupervised anomalies (IsolationForest)

=== Comparison of Anomaly Methods ===
Supervised anomalies:   82 points
Unsupervised anomalies: 245 points
Intersection:           31 points
Jaccard similarity:     0.105
```

**Interpretation**:

**Low Jaccard (0.10-0.20)**: Methods capture complementary anomaly types:

1. **Supervised-only (51 points)**: 
   - Chlorophyll-a behaves unexpectedly given sensor readings
   - Possible causes: Biological stress, contamination, species shift
   - Example: Normal temperature/nutrients but sudden chlorophyll crash

2. **Unsupervised-only (214 points)**:
   - Unusual sensor combinations but expected chlorophyll-a
   - Possible causes: Equipment drift, calibration issues, edge-case operations
   - Example: Abnormally high pH + low oxygen (rare but non-problematic)

3. **Intersection (31 points)**:
   - Both unpredictable and unusual—highest priority for investigation
   - Likely represents true system failures or critical events
   - Example: Sensor malfunction coinciding with biological crash

### Visualizations

**1. Residuals vs Time with Supervised Anomalies**
- X-axis: Time (days)
- Y-axis: |y_true - y_pred|
- Red points: Top 5% residuals (supervised anomalies)
- **Pattern to look for**: Clusters of anomalies may indicate sustained periods of abnormal operation

**2. Feature Time Series with Unsupervised Anomalies**
- One plot per feature (12 total)
- Red scatter: Points flagged by Isolation Forest
- **Pattern to look for**: Which features drive anomaly detection (e.g., if pH anomalies dominate, focus on pH control)

**3. Composite Abnormality Score**
```python
composite = ∏|z_i|  # Product of absolute standardized features
```
- Captures joint extremity across all dimensions
- High composite but not flagged → Edge case within normal range
- Low composite but flagged → Unusual feature interaction

---

## 🚀 Usage

### Basic Execution

```bash
python code.py
```

**Expected Runtime**: 2-5 minutes depending on dataset size and grid search.

### Output

**Console**:
- Regression model R² and MSE for all models
- Best model selection
- Isolation Forest best parameters
- Anomaly counts and Jaccard similarity
- Sample overlapping anomaly timestamps

**Plots** (displayed interactively):
1. Residuals vs time with supervised anomalies
2. 12 feature time series with unsupervised anomalies highlighted

### Customization

**Adjust anomaly threshold**:
```python
k_train = int(0.05 * len(resid_train))  # Change 0.05 to 0.01, 0.10, etc.
```

**Modify Isolation Forest tuning**:
```python
param_grid = {
    'contamination': [0.05, 0.10, 0.15],  # Expected anomaly fraction
    'n_estimators':  [100, 500, 1000],     # More trees = slower but stable
    'max_samples':   ['auto', 0.5, 0.75]   # Subsampling for speed
}
```

**Add more regression models**:
```python
from sklearn.ensemble import RandomForestRegressor
models['RandomForest'] = RandomForestRegressor(n_estimators=100).fit(X_train, y_train)
```

---

## 📦 Requirements

```
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
```

**Install**:
```bash
pip install -r req
```

**Python Version**: 3.8+

---

## 🧠 Key Takeaways

### When to Use Each Method

**Supervised (Residual-Based)**:
- ✅ When you have a clear prediction target (equipment output, quality metric)
- ✅ For detecting performance degradation (what should happen vs what happened)
- ✅ When anomalies manifest as prediction failures
- ❌ Requires labeled training data and assumes model captures normal behavior

**Unsupervised (Isolation Forest)**:
- ✅ When no clear target variable exists
- ✅ For detecting novel operating conditions (not seen during training)
- ✅ When anomalies are multivariate interactions (no single feature extreme)
- ❌ Harder to interpret why a point is anomalous
- ❌ Sensitive to contamination parameter choice

**Hybrid (This Project)**:
- ✅ **Best practice**: Combine both for comprehensive coverage
- ✅ Supervised finds "surprising outcomes," unsupervised finds "surprising inputs"
- ✅ Intersection highlights critical anomalies requiring immediate attention
- ✅ Differences reveal whether issues are operational vs biological

### Practical Deployment

**Real-Time Monitoring**:
1. Train models on historical normal operation data
2. Compute residuals and IF scores for incoming data streams
3. Trigger alerts when either method flags anomalies
4. Prioritize intersection points for immediate investigation

**Threshold Tuning**:
- Start conservative (top 1-2% residuals, low contamination)
- Increase sensitivity based on false positive tolerance
- Use domain expertise to validate flagged points

**Model Updating**:
- Retrain periodically as system evolves (seasonal patterns, equipment aging)
- Consider online learning for adaptive thresholds

---

## 📚 References

**Isolation Forest**:
- Liu, F.T., Ting, K.M., & Zhou, Z.H. (2008). "Isolation Forest." *IEEE ICDM*

**Predictive Maintenance**:
- Carvalho, T.P., et al. (2019). "A systematic literature review of machine learning methods applied to predictive maintenance." *Computers & Industrial Engineering*

**Anomaly Detection**:
- Chandola, V., Banerjee, A., & Kumar, V. (2009). "Anomaly detection: A survey." *ACM Computing Surveys*

---

## ⚠️ Limitations

1. **Time Series Structure**: Current implementation ignores temporal dependencies (treats points as i.i.d.)
   - **Solution**: Consider LSTM autoencoders or ARIMA residuals for sequential anomaly detection

2. **Threshold Sensitivity**: 5% and contamination parameters are arbitrary
   - **Solution**: Use statistical tests (e.g., Grubbs' test) or domain-specific thresholds

3. **Feature Engineering**: Uses raw sensor readings only
   - **Solution**: Add derived features (rolling means, rate of change, feature interactions)

4. **Interpretability**: Isolation Forest doesn't explain *why* a point is anomalous
   - **Solution**: Use SHAP values or feature contribution analysis post-hoc

5. **Class Imbalance**: Anomalies are rare, evaluation metrics may be optimistic
   - **Solution**: Use precision-recall curves instead of accuracy

---

## 🔮 Future Extensions

- [ ] LSTM autoencoder for temporal anomaly detection
- [ ] Multi-step ahead prediction with uncertainty quantification
- [ ] Root cause analysis: Which sensors contribute most to anomalies?
- [ ] Real-time dashboard with alerting system
- [ ] Transfer learning across different raceway facilities
- [ ] Integration with maintenance logs for validation
- [ ] Cost-sensitive anomaly detection (weight by maintenance cost)

---

## 📧 Contact

For questions or contributions, please open an issue or contact the maintainer.

---

## 📄 License

This project is available for educational and research purposes.

---

**Dataset**: Algae cultivation raceway time series (temperature, pH, nutrients, chlorophyll, PAM fluorescence)  
**Domain**: Industrial biotechnology, aquaculture, predictive maintenance
