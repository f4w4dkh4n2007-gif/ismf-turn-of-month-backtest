# Turn-of-Month Effect: ISMF Algo Mini-Project

Do US stocks rise more at the turn of the month? This project backtests
holding SPY on the last trading day of each month and the first 3
trading days of the next, and cash otherwise. It is compared with
buy-and-hold, before and after 0.05% trading costs, with an
in-sample (1993-2018) / out-of-sample (2019-2026) split.

Team 5 (Wolfs of Paul Street): Fawad Khan, Allen Fosso, Zak O Sullivan.

![Turn-of-month strategy vs buy-and-hold](charts/equity_curve.png)

## Main results (after costs)

|                       | Strategy, in-sample | Buy-and-hold, in-sample | Strategy, out-of-sample | Buy-and-hold, out-of-sample |
|-----------------------|---------------------|-------------------------|-------------------------|-----------------------------|
| Annual return         | 2.1%                | 9.0%                    | 3.1%                    | 16.3%                       |
| Sharpe ratio          | 0.31                | 0.56                    | 0.42                    | 0.88                        |
| Worst fall (drawdown) | 19.3%               | 55.2%                   | 10.6%                   | 33.7%                       |

The pattern points the right way, but it is weak: 96 of 1,000 random
sets of days did as well (p = 0.096), and buy-and-hold won on a
risk-adjusted basis in both periods. A mid-month payday extension and a
bonds-instead-of-cash extension looked good in-sample but failed
out-of-sample.

Full write-up: [ISMF_Team05_Report.pdf](ISMF_Team05_Report.pdf) ·
Slides: [ISMF_Team05_Slides.pdf](ISMF_Team05_Slides.pdf)

## How to run
Needs Python 3.10+ and an internet connection (data downloads each run).

    pip install -r requirements.txt
    python project.py
    python day_of_month.py

Each chart opens in a window. Close it to let the script carry on.

## Output
project.py prints every number in the report and saves
equity_curve.png, drawdown.png, robustness.png, yearly_consistency.png,
random_days.png, placebo.png, compare_equity.png, compare_drawdown.png
and compare_yearly.png. day_of_month.py saves day_of_month.png.
Copies of all ten charts are in the `charts` folder.

## Data
Daily adjusted prices from Yahoo Finance (yfinance): SPY Feb 1993 -
Nov 2026, TLT from Aug 2002, GLD from Dec 2004.
