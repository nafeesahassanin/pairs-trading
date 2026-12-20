# import modules
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

WINDOW = 504  # trading days (~2 years)
STEP = 21   # re-test monthly (~21 trading days)

prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
train = prices.loc[:"2021-12-31"]  # training data 
logp = np.log(train)

def half_life(spread):
    lagged = spread.shift(1).dropna()
    delta = (spread - spread.shift(1)).dropna()
    b = sm.OLS(delta, sm.add_constant(lagged)).fit().params.iloc[1]
    return -np.log(2) / b if b < 0 else np.inf

rows = []
for a, b in itertools.combinations(logp.columns, 2):
    for end in range(WINDOW, len(logp)+ 1, STEP):
        w = logp.iloc[end-WINDOW:end]
        y, x = w[a], w[b]
        _, pval, _ = coint(y, x)
        ols = sm.OLS(y, sm.add_constant(x)).fit()
        rows.append({
            "pair": f"{a}-{b}",
            "end": w.index[-1],
            "pval": pval,
            "hedge_ratio": ols.params.iloc[1],
            "half_life": half_life(y - ols.predict(sm.add_constant(x))),
        })

windows = pd.DataFrame(rows)
windows.to_csv("data/rolling_coint.csv", index=False)

summary = windows.groupby("pair").agg(
    n_windows=("pval", "size"),
    pct_sig=("pval", lambda s: (s < 0.05).mean()*100),
    median_p=("pval", "median"),
    median_half_life=("half_life", "median"),
    hr_mean=("hedge_ratio", "mean"),
    hr_std=("hedge_ratio", "std"),
).sort_values("pct_sig", ascending=False)

pd.set_option("display.width", 100)
print(summary.head(12).round(3))

# Plot rolling p-values for the top 3 pairs
fig, ax = plt.subplots(figsize=(10, 4))
for pair in summary.index[:3]:
    d = windows[windows.pair == pair]
    ax.plot(d.end, d.pval, label=pair)
ax.axhline(0.05, color="red", linestyle="--", label="p = 0.05")
ax.set_ylabel("Cointegration p-value")
ax.set_title("Rolling {WINDOW}-day Cointegration p-value")
ax.legend
plt.tight_layout()
plt.show()

