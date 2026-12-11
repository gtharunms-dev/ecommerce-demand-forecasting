# Forecasting US e-commerce sales: ARIMA vs Random Forest
# MSc dissertation - Tharun Gnanprakash
# All results are saved in the "results" folder.

# ## Libraries
import os
import warnings
from datetime import date
import numpy as np
from pandas import read_csv, to_datetime, to_numeric, DataFrame, Series, concat
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
today = date.today().isoformat()


# ## Settings (Methodology 3.5 and 3.9)
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
FREDMD = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2026-09-md.csv"
START = "2001-01-01"        # 2001 Q1
END = "2024-10-01"          # 2024 Q4
TEST_START = "2020-01-01"   # test period: 2020 Q1 to 2024 Q4 (20 quarters)
MODELS = ["Seasonal naive", "ARIMA", "ARIMAX", "RF-2", "RF-MD"]


# ## Data Reading (Methodology 3.6)

# e-commerce sales (quarterly), unemployment and CPI (monthly) from FRED
series = {}
for name in ["ECOMNSA", "UNRATE", "CPIAUCSL"]:
    data1 = read_csv(FRED + name)
    data1.to_csv("data/" + name + "_" + today + ".csv", index=False)   # save a dated copy
    data1.columns = ["date", name]
    data1["date"] = to_datetime(data1["date"])
    data1[name] = to_numeric(data1[name], errors="coerce")
    series[name] = data1.set_index("date")[name]
    print(name, data1.shape)

sales = series["ECOMNSA"]
unemployment = series["UNRATE"]
inflation = series["CPIAUCSL"].pct_change(12) * 100     # yearly inflation (%)

# FRED-MD (monthly)
data2 = read_csv(FREDMD)
data2.to_csv("data/FRED-MD_" + today + ".csv", index=False)       # save a dated copy
codes = data2.iloc[0, 1:]          # first row = transformation codes
data2 = data2.iloc[1:]
data2 = data2.dropna(subset=["sasdate"])
data2["sasdate"] = to_datetime(data2["sasdate"], format="%m/%d/%Y")
data2 = data2.set_index("sasdate")
data2 = data2.apply(to_numeric, errors="coerce")
print("FRED-MD", data2.shape)


# ## Data Cleaning (Methodology 3.7)

# keep only government series and transform them with the FRED-MD codes
md_monthly = DataFrame()
for col in data2.columns:
    if col.startswith(("S&P", "VIX", "UMCSENT", "HWI")):   # not government data
        continue
    x = data2[col]
    code = int(codes[col])
    if code == 1:
        md_monthly[col] = x
    elif code == 2:
        md_monthly[col] = x.diff()
    elif code == 3:
        md_monthly[col] = x.diff().diff()
    elif code == 4:
        md_monthly[col] = np.log(x)
    elif code == 5:
        md_monthly[col] = np.log(x).diff()
    elif code == 6:
        md_monthly[col] = np.log(x).diff().diff()
    elif code == 7:
        md_monthly[col] = (x / x.shift(1) - 1).diff()


# ## Feature Engineering (Methodology 3.7)

# monthly -> quarterly average, then lag by one quarter (only past data is used)
data = DataFrame()
data["sales"] = sales.resample("QS").first()
data["log_sales"] = np.log(data["sales"])
data["growth"] = data["log_sales"] - data["log_sales"].shift(4)   # growth on same quarter last year
data["growth_lag1"] = data["growth"].shift(1)
data["sales_lag4"] = data["sales"].shift(4)                       # sales in same quarter last year
data["unemployment_lag1"] = unemployment.resample("QS").mean().shift(1)
data["inflation_lag1"] = inflation.resample("QS").mean().shift(1)
data["Q2"] = (data.index.quarter == 2).astype(int)                # quarter dummies
data["Q3"] = (data.index.quarter == 3).astype(int)
data["Q4"] = (data.index.quarter == 4).astype(int)

md = md_monthly.resample("QS").mean().shift(1).add_prefix("md_")
data = data.loc[START:END]
md = md.loc[START:END].dropna(axis=1)      # drop FRED-MD series with missing values
data = data.join(md)
data.to_csv("results/dataset.csv")
print("Dataset", data.shape)

# inputs for each model
INDICATORS = ["unemployment_lag1", "inflation_lag1"]
RF2_INPUTS = ["growth_lag1", "unemployment_lag1", "inflation_lag1", "Q2", "Q3", "Q4"]
RFMD_INPUTS = ["growth_lag1", "Q2", "Q3", "Q4"] + list(md.columns)


# #Rolling Forecasts (Methodology 3.8 and 3.9)
# Each quarter in 2020-2024: train on all earlier quarters, forecast one quarter ahead.
# (A random train_test_split is not used, because the model must not learn from the future.)

test_quarters = data.loc[TEST_START:].index
results = []
for t in test_quarters:
    train = data.loc[:t].iloc[:-1]       # all quarters before t
    test = data.loc[[t]]                 # the quarter to forecast
    row = {"quarter": t.date(), "actual": test["sales"].iloc[0]}

    # ##Seasonal naive: same quarter last year
    row["Seasonal naive"] = test["sales_lag4"].iloc[0]

    # ##ARIMA and ARIMAX on log sales (best model chosen by AIC)
    for model_name, exog_cols in [["ARIMA", None], ["ARIMAX", INDICATORS]]:
        y = train["log_sales"]
        if adfuller(y.diff(4).dropna())[1] < 0.05:     # ADF test
            d = 0
        else:
            d = 1
        X = None
        X_new = None
        if exog_cols:
            X = train[exog_cols]
            X_new = test[exog_cols]

        best_model = None
        best_aic = np.inf
        for p in range(3):
            for q in range(3):
                for P in range(2):
                    for Q in range(2):
                        try:
                            model = SARIMAX(y, exog=X, order=(p, d, q), seasonal_order=(P, 1, Q, 4))   # building
                            fit = model.fit(disp=False)                                              # training
                            if fit.aic < best_aic:
                                best_aic = fit.aic
                                best_model = fit
                        except Exception:
                            pass
        if best_model is None:      # if no model worked, use the simplest one
            best_model = SARIMAX(y, exog=X, order=(0, 1, 0), seasonal_order=(0, 1, 0, 4)).fit(disp=False)
        y_pred1 = best_model.forecast(1, exog=X_new).iloc[0]        # testing
        row[model_name] = np.exp(y_pred1)                           # back to dollars

    # ##Random Forest Regressor (settings set by hand, not the defaults)
    for model_name, inputs in [["RF-2", RF2_INPUTS], ["RF-MD", RFMD_INPUTS]]:
        x_train = train[inputs]
        y_train = train["growth"]
        x_test = test[inputs]
        RF_Regressor1 = RandomForestRegressor(n_estimators=500, max_features=1/3,
                                              min_samples_leaf=5, random_state=42)   # building
        RF_Regressor1.fit(x_train, y_train)                                          # training
        y_pred1 = RF_Regressor1.predict(x_test)[0]                                   # testing
        row[model_name] = test["sales_lag4"].iloc[0] * np.exp(y_pred1)   # growth -> dollars

    results.append(row)
    print(t.date(), "done")

forecasts = DataFrame(results).set_index("quarter")
forecasts.round(1).to_csv("results/forecasts.csv")

errors = DataFrame()
for m in MODELS:
    errors[m] = forecasts["actual"] - forecasts[m]      # error = actual - forecast


# #Evaluation: MAE, RMSE, MASE (Methodology 3.11)

# MASE scale = average error of the seasonal naive forecast over 2001-2019
train_sales = data.loc[:TEST_START, "sales"].iloc[:-1]
mase_scale = train_sales.diff(4).abs().mean()

tables = {}
for period, err in [["full", errors], ["2020-2021", errors.iloc[:8]], ["2022-2024", errors.iloc[8:]]]:
    table = DataFrame()
    table["MAE"] = err.abs().mean()
    table["RMSE"] = np.sqrt((err ** 2).mean())
    table["MASE"] = err.abs().mean() / mase_scale
    tables[period] = table

accuracy = tables["full"]
accuracy.round(3).to_csv("results/accuracy.csv")
sub_periods = concat({"2020-2021": tables["2020-2021"], "2022-2024": tables["2022-2024"]})
sub_periods.round(3).to_csv("results/accuracy_sub_periods.csv")
print(accuracy.round(2))


# #Significance Tests for H1-H3 (Methodology 3.3 and 3.11)
# Diebold-Mariano test with small-sample correction (positive = second model better)
# Wilcoxon signed-rank test as an extra check, Holm correction for three tests

hypotheses = [
    ["H1", "ARIMA", "ARIMAX"],   # does government data help ARIMA?
    ["H2", "ARIMAX", "RF-2"],    # is Random Forest better with the same data?
    ["H3", "RF-2", "RF-MD"],     # does more government data help Random Forest?
]

tests = []
for loss, power in [["absolute", 1], ["squared", 2]]:
    rows = []
    for h, base, alt in hypotheses:
        d = np.abs(errors[base]) ** power - np.abs(errors[alt]) ** power
        n = len(d)
        dm = d.mean() / np.sqrt(d.var(ddof=0) / n) * np.sqrt((n - 1) / n)
        dm_p = 2 * stats.t.sf(abs(dm), df=n - 1)
        wilcoxon_p = stats.wilcoxon(errors[base].abs() - errors[alt].abs()).pvalue
        rows.append({"hypothesis": h, "comparison": alt + " vs " + base, "loss": loss,
                     "DM": dm, "DM_p": dm_p, "Wilcoxon_p": wilcoxon_p})

    dm_holm = multipletests([r["DM_p"] for r in rows], method="holm")[1]
    wilcoxon_holm = multipletests([r["Wilcoxon_p"] for r in rows], method="holm")[1]
    for i in range(len(rows)):
        rows[i]["DM_p_Holm"] = dm_holm[i]
        rows[i]["Wilcoxon_p_Holm"] = wilcoxon_holm[i]
        rows[i]["supported"] = bool(rows[i]["DM"] > 0 and dm_holm[i] < 0.05)
    tests = tests + rows

tests = DataFrame(tests)
tests.round(4).to_csv("results/hypothesis_tests.csv", index=False)
print(tests[["hypothesis", "comparison", "loss", "DM", "DM_p_Holm", "supported"]].round(3))


# #Extra Checks for Random Forest (Methodology 3.9 and 3.11)

# ##Run Random Forest with ten different seeds
stability = []
for seed in range(10):
    for model_name, inputs in [["RF-2", RF2_INPUTS], ["RF-MD", RFMD_INPUTS]]:
        preds = []
        for t in test_quarters:
            train = data.loc[:t].iloc[:-1]
            test = data.loc[[t]]
            RF_Regressor2 = RandomForestRegressor(n_estimators=500, max_features=1/3,
                                                  min_samples_leaf=5, random_state=seed)   # building
            RF_Regressor2.fit(train[inputs], train["growth"])                              # training
            y_pred2 = RF_Regressor2.predict(test[inputs])[0]                               # testing
            preds.append(test["sales_lag4"].iloc[0] * np.exp(y_pred2))
        mae = np.mean(np.abs(forecasts["actual"].values - np.array(preds)))
        stability.append({"seed": seed, "model": model_name, "MAE": mae})

DataFrame(stability).round(2).to_csv("results/rf_seed_stability.csv", index=False)

# ##Which inputs matter most (permutation importance)
train = data.loc[:TEST_START].iloc[:-1]      # 2001-2019
test = data.loc[TEST_START:]                 # 2020-2024
for model_name, inputs in [["RF-2", RF2_INPUTS], ["RF-MD", RFMD_INPUTS]]:
    RF_Regressor3 = RandomForestRegressor(n_estimators=500, max_features=1/3,
                                          min_samples_leaf=5, random_state=42)   # building
    RF_Regressor3.fit(train[inputs], train["growth"])                            # training
    imp = permutation_importance(RF_Regressor3, test[inputs], test["growth"], n_repeats=30,
                                 random_state=42, scoring="neg_mean_absolute_error")
    importance = Series(imp.importances_mean, index=inputs).sort_values(ascending=False)
    importance.round(5).to_csv("results/importance_" + model_name + ".csv", header=["importance"])


# #Chart
chart = forecasts[["actual"] + MODELS] / 1000
chart.plot(figsize=(9, 5))
plt.ylabel("E-commerce sales (US$ billion)")
plt.title("Actual vs forecast sales, 2020 Q1 - 2024 Q4")
plt.tight_layout()
plt.savefig("results/forecasts_chart.png", dpi=200)

print("Done - all results are in the results folder.")
