# Exploratory data analysis (Methodology 3.7)
# Run this after forecasting.py, because it uses results/dataset.csv

# ## Data Reading
from pandas import read_csv
from matplotlib import pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

data1 = read_csv("results/dataset.csv", index_col=0, parse_dates=True)
train = data1.loc[:"2019-12-31"]          # training years only (2001-2019)
print(train.shape)

# ## Descriptive Statistics
stats = train[["sales", "growth", "unemployment_lag1", "inflation_lag1"]].describe()
print(stats)
stats.to_csv("results/eda_descriptive_statistics.csv")

# ## Trend and Seasonal Parts of Log Sales
decomp = seasonal_decompose(train["log_sales"], period=4)
decomp.plot()
plt.savefig("results/eda_decomposition.png")

# ## Correlations
corr = train[["growth", "growth_lag1", "unemployment_lag1", "inflation_lag1"]].corr()
print(corr)
corr.to_csv("results/eda_correlations.csv")
