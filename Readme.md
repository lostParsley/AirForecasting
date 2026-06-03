# ✈️ Air Passenger Forecasting using ARIMA, SARIMA and SARIMAX

## Overview

This project implements and compares three classical time-series forecasting models:

1. **ARIMA (AutoRegressive Integrated Moving Average)**
2. **SARIMA (Seasonal ARIMA)**
3. **SARIMAX (Seasonal ARIMA with Exogenous Variables)**

The objective is to forecast future airline passenger traffic using historical passenger data from the **AirPassengers dataset**. The project demonstrates the complete forecasting pipeline including:

* Time-series visualization
* Stationarity testing
* Trend analysis
* Seasonal decomposition through SARIMA
* Model diagnostics
* Confidence interval estimation
* Multi-step forecasting
* Comparative analysis of forecasting models

---

# Dataset

The project uses the **AirPassengers Dataset**, which contains monthly totals of international airline passengers from:

**January 1949 – December 1960**

### Features

| Feature     | Description                  |
| ----------- | ---------------------------- |
| Month       | Observation month            |
| #Passengers | Number of airline passengers |

Example:

| Month   | Passengers |
| ------- | ---------- |
| 1949-01 | 112        |
| 1949-02 | 118        |
| 1949-03 | 132        |

---

# Problem Statement

Forecast future passenger demand for airlines using historical passenger traffic data.

The forecasting system should:

* Identify underlying trends
* Detect seasonality
* Model temporal dependencies
* Predict future passenger counts
* Estimate uncertainty through confidence intervals

---

# Project Workflow

```text
Data Collection
        │
        ▼
Data Preprocessing
        │
        ▼
Visualization
        │
        ▼
Stationarity Testing
        │
        ▼
ARIMA Model
        │
        ▼
SARIMA Model
        │
        ▼
SARIMAX Model
        │
        ▼
Forecast Generation
        │
        ▼
Model Comparison
```

---

# Libraries Used

```python
numpy
pandas
matplotlib
statsmodels
pmdarima
datetime
```

Installation:

```bash
pip install pandas numpy matplotlib statsmodels pmdarima
```

---

# Data Preprocessing

## Load Dataset

```python
df = pd.read_csv('AirPassengers.csv')
```

## Convert Date Column

```python
df['Month'] = pd.to_datetime(df['Month'])
df = df.set_index(['Month'])
```

Output:

```python
            #Passengers
Month
1949-01-01          112
1949-02-01          118
1949-03-01          132
```

---

# Exploratory Data Analysis

## Time Series Visualization

```python
plt.plot(df)
```

### Observations

* Strong upward trend
* Passenger volume increases over time
* Seasonal fluctuations repeat yearly
* Variance increases with time

This indicates that the series is:

❌ Non-stationary

---

# Rolling Statistics

To validate stationarity:

```python
df["rolling_avg"] = df["#Passengers"].rolling(window=12).mean()

df["rolling_std"] = df["#Passengers"].rolling(window=12).std()
```

### Why Rolling Statistics?

A stationary series should have:

* Constant mean
* Constant variance
* Constant covariance

The rolling plots reveal:

* Increasing mean
* Increasing variance

Thus:

```text
Series is NOT stationary
```

---

# Augmented Dickey-Fuller Test

The project uses the ADF test.

## Hypothesis

### Null Hypothesis (H0)

Series is non-stationary.

### Alternative Hypothesis (H1)

Series is stationary.

Implementation:

```python
from statsmodels.tsa.stattools import adfuller

dftest = adfuller(df['#Passengers'])
```

Decision Rule:

```text
p-value < 0.05
        ↓
Reject H0
```

Result:

```text
p-value > 0.05
```

Therefore:

```text
Series is non-stationary
```

---

# ARIMA Model

## What is ARIMA?

ARIMA combines:

```text
AR → Auto Regression
I  → Integrated (Differencing)
MA → Moving Average
```

Notation:

```text
ARIMA(p,d,q)
```

Where:

| Parameter | Meaning            |
| --------- | ------------------ |
| p         | AR Order           |
| d         | Differencing Order |
| q         | MA Order           |

---

## Automatic Parameter Selection

```python
ARIMA_model = pm.auto_arima(
    df['#Passengers'],
    start_p=1,
    start_q=1,
    test='adf',
    max_p=3,
    max_q=3,
    seasonal=False
)
```

### Auto ARIMA Performs

* Stationarity checks
* Differencing selection
* Grid search
* AIC minimization

---

# ARIMA Forecasting

```python
fitted, confint = ARIMA_model.predict(
    n_periods=24,
    return_conf_int=True
)
```

Forecast horizon:

```text
24 Months
```

Output:

```text
Predicted Passenger Counts
+
95% Confidence Intervals
```

---

# SARIMA Model

## Why SARIMA?

ARIMA assumes:

```text
No seasonality
```

However airline traffic exhibits strong yearly seasonal patterns.

SARIMA introduces seasonal components.

Notation:

```text
SARIMA(p,d,q)(P,D,Q,m)
```

Where:

| Parameter | Meaning               |
| --------- | --------------------- |
| P         | Seasonal AR           |
| D         | Seasonal Differencing |
| Q         | Seasonal MA           |
| m         | Seasonal Period       |

---

## Model Training

```python
SARIMA_model = pm.auto_arima(
    df["#Passengers"],
    seasonal=True,
    m=12,
    D=1
)
```

### Seasonal Period

```python
m = 12
```

because:

```text
12 Months = 1 Seasonal Cycle
```

---

# SARIMA Forecasting

```python
SARIMA_model.predict(
    n_periods=24
)
```

Benefits:

✔ Captures yearly trends

✔ Captures seasonal peaks

✔ Better long-term forecasting

✔ Reduced forecasting error

---

# SARIMAX Model

## What is SARIMAX?

SARIMAX extends SARIMA by incorporating external variables.

General Equation:

```text
Target = Trend + Seasonality + Exogenous Factors
```

---

## Exogenous Variable

Month number is used:

```python
df['month_index'] = df.index.month
```

Example:

| Month    | month_index |
| -------- | ----------- |
| January  | 1           |
| February | 2           |
| March    | 3           |

---

## Model Training

```python
SARIMAX_model = pm.auto_arima(
    df[['#Passengers']],
    exogenous=df[['month_index']],
    seasonal=True,
    m=12
)
```

---

# Forecast Generation

Future exogenous values are generated:

```python
forecast_df = pd.DataFrame(
{
"month_index":
pd.date_range(
    df.index[-1],
    periods=n_periods,
    freq='MS'
).month
})
```

Prediction:

```python
SARIMAX_model.predict(
    exogenous=forecast_df[['month_index']]
)
```

---

# Model Diagnostics

The project visualizes:

```python
ARIMA_model.plot_diagnostics()
SARIMA_model.plot_diagnostics()
```

Diagnostic plots evaluate:

### Residual Distribution

Residuals should be:

```text
Normally Distributed
```

### Q-Q Plot

Checks normality.

### Correlogram

Checks residual autocorrelation.

### Standardized Residuals

Detects anomalies and model bias.

---

# Comparative Analysis

| Feature             | ARIMA  | SARIMA | SARIMAX |
| ------------------- | ------ | ------ | ------- |
| Trend Capture       | ✓      | ✓      | ✓       |
| Seasonality Capture | ✗      | ✓      | ✓       |
| Exogenous Variables | ✗      | ✗      | ✓       |
| Forecast Accuracy   | Medium | High   | Highest |
| Complexity          | Low    | Medium | High    |

---

# ARIMA vs SARIMA Comparison

The project includes a combined visualization.

```python
plt.plot(arima_series,
         linestyle='--',
         marker='o')

plt.plot(sarima_series,
         linestyle='-.',
         marker='s')
```

### Interpretation

#### ARIMA

* Produces smoother forecasts
* Ignores yearly seasonal fluctuations
* Underfits seasonal data

#### SARIMA

* Captures recurring seasonal peaks
* More realistic airline demand forecasts
* Better long-range prediction

---

# Results

### ARIMA

Pros:

* Simple
* Fast
* Good baseline

Cons:

* Ignores seasonality

---

### SARIMA

Pros:

* Captures seasonal patterns
* Better forecast stability
* Lower forecasting error

Cons:

* Higher complexity

---

### SARIMAX

Pros:

* Uses external predictors
* Highest predictive capability
* Better real-world applicability

Cons:

* Requires exogenous variables

---

# Key Learnings

This project demonstrates:

* Time-series preprocessing
* Stationarity testing
* Rolling statistics
* Dickey-Fuller testing
* ARIMA forecasting
* Seasonal forecasting with SARIMA
* Exogenous forecasting with SARIMAX
* Confidence interval estimation
* Forecast visualization
* Comparative model evaluation

---

# Future Improvements

Possible enhancements include:

* Prophet Forecasting
* Holt-Winters Exponential Smoothing
* LSTM Forecasting
* GRU Forecasting
* Transformer-based Time Series Models
* Hyperparameter Optimization
* Cross-validation based model selection
* Real airline demand datasets

---

# Conclusion

The AirPassengers dataset contains strong yearly seasonality and a long-term upward trend. While ARIMA provides a reasonable baseline forecast, SARIMA significantly improves performance by modeling seasonal behavior. SARIMAX further enhances forecasting by incorporating exogenous variables, making it the most comprehensive model in this project.

For seasonal airline passenger forecasting:

```text
SARIMAX > SARIMA > ARIMA
```

in terms of predictive capability and real-world applicability.
