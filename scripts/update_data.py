"""
Downloads 10 years of daily prices for Maybank, Gamuda, CIMB and the FBM KLCI,
estimates expected return, volatility and correlations, and writes data.json
for the dashboard (index.html) to load.

Run locally:  python scripts/update_data.py
Run on a schedule: see .github/workflows/update-data.yml
"""

import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS = {"Maybank": "1155.KL", "Gamuda": "5398.KL", "CIMB": "1023.KL", "KLCI": "^KLSE"}
NAMES = list(TICKERS)
YEARS = 10
TRADING_DAYS = 252
OUT = Path(__file__).resolve().parent.parent / "data.json"


def download() -> pd.DataFrame:
    import yfinance as yf

    last_err = None
    for attempt in range(1, 4):
        try:
            end = pd.Timestamp.today().normalize()
            start = end - pd.DateOffset(years=YEARS)
            raw = yf.download(list(TICKERS.values()), start=start, end=end + pd.Timedelta(days=1),
                              auto_adjust=True, progress=False)
            prices = raw["Close"].dropna()
            inv = {v: k for k, v in TICKERS.items()}
            prices = prices.rename(columns=inv)[NAMES]
            if len(prices) > 0:
                return prices
            last_err = "empty download"
        except Exception as e:  # noqa: BLE001
            last_err = repr(e)
        print(f"Attempt {attempt} failed: {last_err}", file=sys.stderr)
        time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download prices: {last_err}")


def compute(prices: pd.DataFrame) -> dict:
    log_ret = np.log(prices / prices.shift(1)).dropna()
    mean = log_ret.mean().values
    cov = log_ret.cov().values
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    return {
        "annRet": [float(np.exp(m * TRADING_DAYS) - 1) for m in mean],
        "vol": [float(s * np.sqrt(TRADING_DAYS)) for s in sd],
        "corr": [[float(x) for x in row] for row in corr],
    }


def validate(stats: dict, prices: pd.DataFrame) -> None:
    problems = []
    if len(prices) < 1500:
        problems.append(f"only {len(prices)} price rows (expected about 2,400)")
    age = (date.today() - prices.index[-1].date()).days
    if age > 10:
        problems.append(f"latest price is {age} days old")
    for n, r, v in zip(NAMES, stats["annRet"], stats["vol"]):
        if not -0.5 < r < 1.0:
            problems.append(f"{n} annual return {r:.1%} looks wrong")
        if not 0.05 < v < 1.0:
            problems.append(f"{n} volatility {v:.1%} looks wrong")
    try:
        np.linalg.cholesky(np.array(stats["corr"]))
    except np.linalg.LinAlgError:
        problems.append("correlation matrix is not valid")
    if problems:
        raise RuntimeError("Data check failed, keeping the previous data.json: " + "; ".join(problems))


def main() -> None:
    prices = download()
    stats = compute(prices)
    validate(stats, prices)
    out = {
        "asOf": prices.index[-1].strftime("%Y-%m-%d"),
        "start": prices.index[0].strftime("%Y-%m-%d"),
        "days": int(len(prices)),
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Yahoo Finance via yfinance, adjusted close",
        "names": NAMES,
        **stats,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT} ({out['days']} days, {out['start']} to {out['asOf']})")
    for n, r, v in zip(NAMES, stats["annRet"], stats["vol"]):
        print(f"  {n:8s} return {r:7.2%}  vol {v:6.2%}")


if __name__ == "__main__":
    main()
