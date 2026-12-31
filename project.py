import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
# ---- 0. Report function for results ----
def report(r, name):
    days = r.count()
    ann_return = (1 + r).prod() ** (252 / days) - 1
    vol = r.std() * 252 ** 0.5
    sharpe = (r.mean() * 252) / vol
    equity = (1 + r).cumprod()
    max_dd = (equity / equity.cummax() - 1).min()
    print(f"{name}: return {ann_return*100:.1f}% | vol {vol*100:.1f}% | Sharpe {sharpe:.2f} | max DD {max_dd*100:.1f}%")

def drawdown(r):
    equity = (1+r).cumprod()
    return equity / equity.cummax() - 1

def sharpe(r):
    vol = r.std() * 252 ** 0.5
    return (r.mean() * 252) / vol

# ---- 1. Data: SPY from Feb 1993 to Nov 2026 (end date not included), so every month is complete ----
spy = yf.Ticker("SPY").history(start="1993-02-01", end="2026-12-01")
close = spy["Close"].dropna()
returns = close.pct_change()

# ---- 2. Number each trading day inside its month ----
month = close.index.to_period("M")
from_start = close.groupby(month).cumcount() + 1                 # 1 = first trading day of the month
from_end = close.groupby(month).cumcount(ascending=False) + 1    # 1 = last trading day of the month

# ---- 3. Turn-of-month rule: last trading day, or first 3 trading days ----
holds = (from_start <= 3) | (from_end == 1)
strategy = holds * returns
# No look-ahead: whether a day is turn-of-month depends only on the trading calendar,
# which is known in advance. The position is bought at the previous day's close.

# ---- 4. Totals ----
total_growth = (1 + strategy).prod() - 1
bh_growth = (1 + returns).prod() - 1
time_in_market = holds.mean()

print(f"Total growth: {total_growth*100:.1f}%")
print(f"Buy and hold growth: {bh_growth*100:.1f}%")
print(f"Time in market: {time_in_market*100:.1f}%")

# ---- 5. Transaction costs (0.05% per trade) ----

trades = holds.astype(int).diff().abs()
trades_total = trades.sum()
print(f"Total trades: {trades_total:.0f}")
cost_per_trade = 0.0005
strategy_net = strategy - trades * cost_per_trade
net_growth = (1 + strategy_net).prod() - 1
print(f"Total net_growth: {net_growth * 100:.2f}%")

# ---- 6. Results ----
report(strategy, "Strategy (before costs)")
report(strategy_net, "Strategy (after costs)")
report(returns, "Buy-and-hold")

# ---- 7. In-sample (1993-2018) vs out-of-sample (2019-2026) ----
report(strategy.loc[:"2018"], "Strategy before costs, IN-sample")
report(strategy_net.loc[:"2018"], "Strategy after costs, IN-sample")
report(returns.loc[:"2018"], "Buy-and-hold IN-sample")
report(strategy.loc["2019":"2026"], "Strategy before costs, OUT-of-sample")
report(strategy_net.loc["2019":"2026"], "Strategy after costs, OUT-of-sample")
report(returns.loc["2019":"2026"], "Buy-and-hold Out-of-sample")
print(f"Average return on day -1: {returns[from_end ==1].mean() * 100:.3f}%") # check: average return on the last trading day (day -1)

# ---- 8. The robustness check (different windows/day-of-month) ----
windows = [(0,2), (0,3), (1,2), (1,3), (2,3), (1,5)]
for last_day, first_day in windows:
    holds_w = (from_end <= last_day) | (from_start <= first_day)
    strategy_w = holds_w * returns
    trades_w = holds_w.astype(int).diff().abs()
    strat_w_net = strategy_w - trades_w * cost_per_trade
    report(strat_w_net, f"Window -{last_day} to +{first_day}, after costs")


# ---- 9. Graphing data ----
# ---- 1.Chart 1: equity curve ----
plt.figure(figsize=(10,5))
plt.plot((1+returns).cumprod(), label="Buy and hold growth", color="#257de0",linewidth=2)
plt.plot((1+strategy).cumprod(), label = "Strategy growth", color="green", linewidth=2)
plt.plot((1+strategy_net).cumprod(), label="Strategy after costs growth", color="#f47230", linewidth=2)
plt.yscale("log")
plt.title("Turn-of-month strategy vs buy-and-hold (SPY, 1993-2026)")
plt.ylabel("$1 growth on logarithmic scale")
plt.legend()
plt.savefig("equity_curve.png", dpi=200)
plt.show()

# ---- 2. Chart 2: drawdown ----
bh_dd = drawdown(returns)
strat_dd = drawdown(strategy)

plt.figure(figsize=(10,5))
plt.plot(bh_dd * 100, label="Buy and hold drawdown", color="#257de0",linewidth=1)
plt.plot(strat_dd * 100, label = "Strategy drawdown (before costs)", color="green", linewidth=1)
plt.title("Turn-of-month drawdown vs buy-and-hold (SPY, 1993-2026)")
plt.ylabel("Drawdown percentage")
plt.legend()
plt.savefig("drawdown.png", dpi=200)
plt.show()

# ---- 3. Chart 3: sharpe ----
window_names = []
window_sharpes = []
for last_day, first_day in windows:
    holds_w = (from_end <= last_day) | (from_start <= first_day)
    strategy_w = holds_w * returns
    trades_w = holds_w.astype(int).diff().abs()
    strat_w_net = strategy_w - trades_w * cost_per_trade
    window_names.append(f"-{last_day} to +{first_day}")
    window_sharpes.append(sharpe(strat_w_net))
plt.figure(figsize=(10,5))
plt.bar(window_names, window_sharpes)
plt.axhline(sharpe(returns), color="grey", linestyle="--", label="Buy-and-hold")
plt.title("Sharpe ratio by window, after costs (SPY, 1993-2026)")
plt.ylabel("Sharpe (return per unit of risk)")
plt.legend()
plt.savefig("robustness.png", dpi=200)
plt.show()

# ---- 10. The mid-month payday test ----
day = close.index.day
mid = (day >= 15) & (day <= 18)
ordinary = (~holds) & (~mid)
combined = holds | mid    # turn-of-month days OR mid-month days

print(f"Turn-of-month days (last trading day + first 3 trading days): {returns[holds].mean()*100:.3f}%")  
print(f"Mid-month days (15th-18th): {returns[mid].mean()*100:.3f}%")
print(f"Ordinary days (not turn-of-month or mid-month): {returns[ordinary].mean()*100:.3f}%")
print(f"Both paydays combined: {returns[combined].mean()*100:.3f}%")   

# Strategy holding at both paydays, after costs
strategy_both = combined * returns                                   
trades_both = combined.astype(int).diff().abs()                      
strategy_both_net = strategy_both - trades_both * cost_per_trade     
report(strategy_both_net, "Both paydays (after costs)")              
print(f"Trades, both paydays: {trades_both.sum():.0f}")

# ---- 11. Holding in bonds between trades instead of cash ---- 
tlt = yf.Ticker("TLT").history(start="2002-08-01", end="2026-12-01")
tlt_close = tlt["Close"].dropna()
tlt_returns = tlt_close.pct_change()
rotation = holds * returns + (~holds) * tlt_returns
rotation_net = rotation - (trades * 2) * cost_per_trade     

# Same period for all three (TLT starts Aug 2002), so the comparison is fair
report(rotation_net.loc["2002-08":], "SPY at turn-of-month + bonds otherwise (after costs)")  
report(strategy_net.loc["2002-08":], "SPY at turn-of-month + cash otherwise (after costs)")
report(returns.loc["2002-08":], "Buy-and-hold SPY")

# ---- 12. Payday and bonds: in-sample (to 2018) vs out-of-sample (2019 on) ----
in_sample = returns.index.year <= 2018
out_sample = returns.index.year >= 2019
print(f"Mid-month days, IN-sample: {returns[mid & in_sample].mean()*100:.3f}%")
print(f"Ordinary days, IN-sample: {returns[ordinary & in_sample].mean()*100:.3f}%")
print(f"Mid-month days, OUT-of-sample: {returns[mid & out_sample].mean()*100:.3f}%")
print(f"Ordinary days, OUT-of-sample: {returns[ordinary & out_sample].mean()*100:.3f}%")

report(strategy_both_net.loc["2002-08":"2018"], "Both paydays (after costs), IN-sample from Aug 2002")
report(strategy_both_net.loc["2019":], "Both paydays (after costs), OUT-of-sample")
report(rotation_net.loc["2002-08":"2018"], "Bonds otherwise (after costs), IN-sample from Aug 2002")
report(rotation_net.loc["2019":], "Bonds otherwise (after costs), OUT-of-sample")
report(strategy_net.loc["2002-08":"2018"], "Cash otherwise (after costs), IN-sample from Aug 2002")
report(returns.loc["2002-08":"2018"], "Buy-and-hold, IN-sample from Aug 2002")


# t-stat: turn-of-month days vs other days
returns_in = returns.loc[:"2018"]                               # in-sample only (1993 to 2018)
holds_in = holds.loc[:"2018"]
tom = returns_in[holds_in].dropna()                             # returns on turn-of-month days
other = returns_in[~holds_in].dropna()                          # returns on all other days
gap = tom.mean() - other.mean()
noise = np.sqrt(tom.var() / len(tom) + other.var() / len(other))  # standard error of the gap
t_stat = gap / noise
# A t-stat smaller than 2 in size, ignoring its sign, means the gap could easily be luck.
print(f"Average return, turn-of-month days, IN-sample: {tom.mean()*100:.3f}%")
print(f"Average return, other days, IN-sample: {other.mean()*100:.3f}%")
print(f"t-stat, IN-sample: {t_stat:.2f}")

# Yearly consistency
year = returns_in.index.year
tom_avg = returns_in[holds_in].groupby(year[holds_in]).mean()
other_avg = returns_in[~holds_in].groupby(year[~holds_in]).mean()
yearly_gap = (tom_avg - other_avg) * 100                        # gap for each year, in percentage points

wins = (yearly_gap > 0).sum()                                   # years where turn-of-month days did better
print(f"Turn-of-month days beat other days in {wins} of {len(yearly_gap)} years "
      f"({wins / len(yearly_gap) * 100:.0f}%)")

# Yearly consistency chart
colours = ["green" if g > 0 else "red" for g in yearly_gap]    # green = better year, red = worse year
plt.figure(figsize=(12, 5))
plt.bar(yearly_gap.index, yearly_gap, color=colours)
plt.axhline(0, color="black", linewidth=0.8)
plt.title("SPY: turn-of-month days minus other days, by year (1993-2018)")
plt.xlabel("Year")
plt.ylabel("Gap in average daily return (percentage points)")
plt.savefig("yearly_consistency.png", dpi=200)
plt.show()

# Random days test, 1000 tries
returns_rd = returns_in.dropna()
month_rd = returns_rd.index.to_period("M")
real = returns_rd[holds_in.loc[returns_rd.index]].mean()        # our real turn-of-month average

TRIES = 1000
random_results = []
for i in range(TRIES):
    picked = returns_rd.groupby(month_rd).sample(n=4, random_state=i)  # 4 random days in every month
    random_results.append(picked.mean())
random_results = np.array(random_results)

p_value = (random_results >= real).mean()
# Share of random tries that did as well or better. Below 0.05 means the effect looks real.
print(f"Random days average, IN-sample: {random_results.mean()*100:.3f}% a day")
print(f"Random tries that did as well or better: {(random_results >= real).sum()} of {TRIES}")
print(f"Random days p-value: {p_value:.3f}")

# Random days chart
plt.figure(figsize=(10, 5))
plt.hist(random_results * 100, bins=40, color="grey", edgecolor="white")
plt.axvline(real * 100, color="red", linewidth=2, label="Our turn-of-month days")
plt.title("SPY: 1000 random sets of 4 days a month vs turn-of-month days (1993-2018)")
plt.xlabel("Average daily return (%)")
plt.ylabel("Number of random tries")
plt.legend()
plt.savefig("random_days.png", dpi=200)
plt.show()

# Placebo test: same rule on gold and bonds
# All three use Dec 2004 to Dec 2018, because GLD only starts in Nov 2004.
funds = {"SPY": "Stocks (SPY)", "GLD": "Gold (GLD)", "TLT": "Bonds (TLT)"}
placebo_names = []
placebo_tstats = []
for ticker, name in funds.items():                              # same steps as the data, day numbering and t-stat parts above, for each fund
    p_close = yf.Ticker(ticker).history(start="2004-12-01", end="2019-01-01")["Close"].dropna()
    p_returns = p_close.pct_change()
    p_month = p_close.index.to_period("M")
    p_from_start = p_close.groupby(p_month).cumcount() + 1
    p_from_end = p_close.groupby(p_month).cumcount(ascending=False) + 1
    p_holds = (p_from_start <= 3) | (p_from_end == 1)

    p_tom = p_returns[p_holds].dropna()
    p_other = p_returns[~p_holds].dropna()
    p_gap = p_tom.mean() - p_other.mean()
    p_noise = np.sqrt(p_tom.var() / len(p_tom) + p_other.var() / len(p_other))
    p_t = p_gap / p_noise
    print(f"{name}: turn-of-month {p_tom.mean()*100:.3f}% | other {p_other.mean()*100:.3f}% | t-stat {p_t:.2f}")

    placebo_names.append(name)
    placebo_tstats.append(p_t)

# Placebo chart
plt.figure(figsize=(8, 5))
plt.bar(placebo_names, placebo_tstats)
plt.axhline(2, color="grey", linestyle="--")                    # above 2 = probably a real effect
plt.axhline(-2, color="grey", linestyle="--")
plt.title("Placebo test: turn-of-month t-stat, Dec 2004 to Dec 2018")
plt.ylabel("t-stat")
plt.savefig("placebo.png", dpi=200)
plt.show()

# Same strategy on stocks, gold and bonds over the same years (Dec 2004 to Dec 2018)
compare = {}
for ticker, name in funds.items():
    c_close = yf.Ticker(ticker).history(start="2004-12-01", end="2019-01-01")["Close"].dropna()
    c_returns = c_close.pct_change()
    c_month = c_close.index.to_period("M")
    c_from_start = c_close.groupby(c_month).cumcount() + 1
    c_from_end = c_close.groupby(c_month).cumcount(ascending=False) + 1
    c_holds = (c_from_start <= 3) | (c_from_end == 1)
    c_trades = c_holds.astype(int).diff().abs()
    c_strategy_net = c_holds * c_returns - c_trades * cost_per_trade      # after costs, same as the SPY strategy

    report(c_strategy_net, f"{name} strategy after costs, Dec 2004 to Dec 2018")
    report(c_returns, f"{name} buy-and-hold, Dec 2004 to Dec 2018")

    c_year = c_close.index.year
    c_gap = (c_returns[c_holds].groupby(c_year[c_holds]).mean()
             - c_returns[~c_holds].groupby(c_year[~c_holds]).mean()) * 100   # yearly gap, percentage points
    print(f"{name}: turn-of-month days beat other days in {(c_gap > 0).sum()} of {len(c_gap)} years")

    compare[name] = {"returns": c_returns, "strategy_net": c_strategy_net, "gap": c_gap}

# Equity curve chart for all three
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, (name, d) in zip(axes, compare.items()):
    ax.plot((1 + d["returns"]).cumprod(), label="Buy and hold", color="#257de0", linewidth=1.5)
    ax.plot((1 + d["strategy_net"]).cumprod(), label="Strategy after costs", color="#f47230", linewidth=1.5)
    ax.set_title(name)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("Growth of $1")
axes[0].legend()
fig.suptitle("Turn-of-month strategy vs buy-and-hold, Dec 2004 to Dec 2018")
fig.tight_layout()
fig.savefig("compare_equity.png", dpi=200)
plt.show()

# Drawdown chart for all three
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, (name, d) in zip(axes, compare.items()):
    ax.plot(drawdown(d["returns"]) * 100, label="Buy and hold", color="#257de0", linewidth=1)
    ax.plot(drawdown(d["strategy_net"]) * 100, label="Strategy after costs", color="#f47230", linewidth=1)
    ax.set_title(name)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("Drawdown percentage")
axes[0].legend()
fig.suptitle("Drawdown, Dec 2004 to Dec 2018")
fig.tight_layout()
fig.savefig("compare_drawdown.png", dpi=200)
plt.show()

# Yearly consistency chart for all three
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, (name, d) in zip(axes, compare.items()):
    colours = ["green" if g > 0 else "red" for g in d["gap"]]                # green = better year, red = worse year
    ax.bar(d["gap"].index, d["gap"], color=colours)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(name)
axes[0].set_ylabel("Gap in average daily return (percentage points)")
fig.suptitle("Turn-of-month days minus other days, by year, Dec 2004 to Dec 2018")
fig.tight_layout()
fig.savefig("compare_yearly.png", dpi=200)
plt.show()