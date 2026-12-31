import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

spy = yf.Ticker("SPY").history(start="1993-02-01", end="2026-12-01")
close = spy["Close"].dropna()
returns = close.pct_change()

month = close.index.to_period("M")
from_start = close.groupby(month).cumcount() + 1
from_end = close.groupby(month).cumcount(ascending=False) + 1

in_sample = returns.index.year <= 2018
labels = ["-3", "-2", "-1", "+1", "+2", "+3", "+4", "+5"]
values = [returns[in_sample & (from_end == n)].mean() * 100 for n in (3, 2, 1)]
values += [returns[in_sample & (from_start == n)].mean() * 100 for n in (1, 2, 3, 4, 5)]
colours = ["tab:blue" if day in ("-1", "+1", "+2", "+3") else "grey" for day in labels]
average = returns[in_sample].mean() * 100

for day, value in zip(labels, values):
    print(f"Day {day}: {value:.3f}%")
print(f"Average of all days: {average:.3f}%")

plt.figure(figsize=(8, 4))
plt.bar(labels, values, color=colours)
plt.axhline(average, color="black", linestyle="--", label=f"Average of all days ({average:.3f}%)")
plt.title("SPY average return by trading day (blue = days we hold, in-sample)")
plt.xlabel("Trading day (-1 = last of month, +1 = first of next)")
plt.ylabel("Average daily return (%)")
plt.legend()
plt.tight_layout()
plt.savefig("day_of_month.png", dpi=200)
plt.show()