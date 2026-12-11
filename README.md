# Forecasting US E-commerce Sales: ARIMA vs Random Forest

MSc dissertation code. It compares ARIMA-based models with Random Forest for forecasting quarterly US e-commerce sales using public US government data (US Census Bureau, Bureau of Labor Statistics and the Federal Reserve's FRED-MD database).

## How to run
```
pip install -r requirements.txt
python forecasting.py
python eda.py
```
`forecasting.py` downloads the data, runs the five models and saves everything in the `results` folder (about 10–20 minutes). `eda.py` then produces the exploratory analysis of the 2001–2019 training data (descriptive statistics, trend–seasonal decomposition and correlations).

In this repository, the downloaded data files (dated 2026-12-05) and all result files from the run are stored in the main folder.

## What the code does
1. Downloads e-commerce sales, unemployment, CPI and FRED-MD (dated copies saved in `data/`).
2. Removes non-government FRED-MD series, averages monthly data to quarters and lags it by one quarter.
3. Runs five models: seasonal naïve, ARIMA, ARIMAX, Random Forest with two indicators (RF-2) and Random Forest with FRED-MD (RF-MD).
4. Uses rolling-origin evaluation: training from 2001 Q1, 20 forecasts for 2020 Q1 – 2024 Q4.
5. Converts Random Forest growth forecasts back to dollars and measures MAE, RMSE and MASE.
6. Tests hypotheses H1–H3 with Diebold–Mariano and Wilcoxon tests (Holm-adjusted).
7. Checks Random Forest across ten seeds and reports variable importance.

Random Forest settings are set explicitly (not scikit-learn defaults): 500 trees, max_features = 1/3, min_samples_leaf = 5.
