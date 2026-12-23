"""
Build data.json for the S&P 500 portfolio simulator.

Fetches the current S&P 500 constituent list and 10 years of adjusted daily
prices from Yahoo Finance. Writes annualized returns, volatilities, and a
correlation matrix for all downloaded stocks plus the S&P 500 index.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CONSTITUENTS_URL = (
    "https://raw.githubusercontent.com/datasets/"
    "s-and-p-500-companies/main/data/constituents.csv"
)
BENCHMARK_NAME = "S&P 500 Index"
BENCHMARK_TICKER = "^GSPC"
YEARS = 10
TRADING_DAYS = 252
BATCH_SIZE = 25
MIN_HISTORY_DAYS = 126
MIN_STOCK_COUNT = 450
OUT = Path(__file__).resolve().parent.parent / "data.json"


def current_constituents() -> list[tuple[str, str]]:
    table = pd.read_csv(CONSTITUENTS_URL)

    if not {"Symbol", "Security"}.issubset(table.columns):
        raise RuntimeError("Constituents CSV is missing Symbol or Security columns.")

    stocks = []
    seen = set()

    for _, row in table.iterrows():
        symbol = str(row["Symbol"]).strip().replace(".", "-")
        name = str(row["Security"]).strip()

        if not symbol or symbol == "nan" or symbol in seen:
            continue

        seen.add(symbol)
        stocks.append((name, symbol))

    if len(stocks) < MIN_STOCK_COUNT:
        raise RuntimeError(
            f"Constituents source returned only {len(stocks)} stocks."
        )

    return stocks


def extract_close(raw: pd.DataFrame, batch: list[str]) -> pd.DataFrame:
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned an empty price response.")

    if isinstance(raw.columns, pd.MultiIndex):
        close = None

        for level in range(raw.columns.nlevels):
            if "Close" in raw.columns.get_level_values(level):
                close = raw.xs("Close", axis=1, level=level, drop_level=True)
                break

        if close is None:
            raise RuntimeError("No Close prices were found in Yahoo's response.")

        if isinstance(close, pd.Series):
            close = close.to_frame(name=batch[0])

        return close

    if "Close" not in raw.columns:
        raise RuntimeError("No Close prices were found in Yahoo's response.")

    close = raw[["Close"]].copy()
    if len(batch) == 1:
        close.columns = [batch[0]]
    return close


def download_prices(symbols: list[str]) -> dict[str, pd.Series]:
    import yfinance as yf

    prices: dict[str, pd.Series] = {}
    end = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start = end - pd.DateOffset(years=YEARS)

    for offset in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[offset:offset + BATCH_SIZE]
        last_error = None

        for attempt in range(1, 4):
            try:
                raw = yf.download(
                    tickers=batch,
                    start=start,
                    end=end,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                    group_by="column",
                )
                close = extract_close(raw, batch)

                for ticker in batch:
                    if ticker not in close.columns:
                        continue

                    series = close[ticker].dropna()
                    if len(series) >= MIN_HISTORY_DAYS:
                        prices[ticker] = series

                last_error = None
                break

            except Exception as exc:  # noqa: BLE001
                last_error = repr(exc)
                print(
                    f"Batch {offset // BATCH_SIZE + 1}, attempt {attempt} failed: "
                    f"{last_error}",
                    file=sys.stderr,
                )
                time.sleep(3 * attempt)

        if last_error:
            print(
                f"Skipping batch beginning at {batch[0]} after retries.",
                file=sys.stderr,
            )

        time.sleep(1)

    return prices


def nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Repair pairwise correlations into a positive definite matrix."""
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 1.0)

    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, 1e-8)
    fixed = vectors @ np.diag(values) @ vectors.T

    scale = np.sqrt(np.maximum(np.diag(fixed), 1e-12))
    fixed = fixed / np.outer(scale, scale)
    fixed = np.clip((fixed + fixed.T) / 2, -0.999, 0.999)
    np.fill_diagonal(fixed, 1.0)
    return fixed


def build_dataset(
    stocks: list[tuple[str, str]],
    downloaded: dict[str, pd.Series],
) -> dict:
    usable_stocks = [
        (name, symbol)
        for name, symbol in stocks
        if symbol in downloaded
    ]

    if len(usable_stocks) < MIN_STOCK_COUNT:
        raise RuntimeError(
            f"Only {len(usable_stocks)} stock histories downloaded; "
            f"at least {MIN_STOCK_COUNT} are required."
        )

    if BENCHMARK_TICKER not in downloaded:
        raise RuntimeError(
            f"Could not download benchmark history for {BENCHMARK_TICKER}."
        )

    stock_names = [name for name, _ in usable_stocks]
    stock_symbols = [symbol for _, symbol in usable_stocks]
    all_symbols = stock_symbols + [BENCHMARK_TICKER]
    names = stock_names + [BENCHMARK_NAME]
    tickers = all_symbols

    prices = pd.concat(
        {symbol: downloaded[symbol] for symbol in all_symbols},
        axis=1,
    ).sort_index()

    log_returns = np.log(prices / prices.shift(1))

    ann_ret = []
    vol = []
    for symbol in all_symbols:
        series = log_returns[symbol].dropna()
        ann_ret.append(float(np.exp(series.mean() * TRADING_DAYS) - 1))
        vol.append(float(series.std(ddof=1) * np.sqrt(TRADING_DAYS)))

    corr = log_returns.corr(min_periods=MIN_HISTORY_DAYS).to_numpy(dtype=float)
    corr = nearest_correlation(corr)

    benchmark_prices = prices[BENCHMARK_TICKER].dropna()

    return {
        "asOf": benchmark_prices.index[-1].strftime("%Y-%m-%d"),
        "start": benchmark_prices.index[0].strftime("%Y-%m-%d"),
        "days": int(len(benchmark_prices)),
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Yahoo Finance via yfinance, adjusted close",
        "benchmarkIndex": len(stock_names),
        "names": names,
        "tickers": tickers,
        "annRet": ann_ret,
        "vol": vol,
        "corr": corr.tolist(),
    }


def main() -> None:
    stocks = current_constituents()
    symbols = [symbol for _, symbol in stocks] + [BENCHMARK_TICKER]

    print(f"Downloading prices for {len(stocks)} S&P 500 constituents and benchmark…")
    downloaded = download_prices(symbols)
    dataset = build_dataset(stocks, downloaded)

    OUT.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT}: {dataset['benchmarkIndex']} stocks plus benchmark, "
        f"prices through {dataset['asOf']}."
    )


if __name__ == "__main__":
    main()
