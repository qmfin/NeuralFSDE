"""
Option datasets of Section 4.3: the columns each input file must contain, the filters of the paper, the
quadrant and maturity-bin labels, and the paths of the per-run results.

The option data are not distributed with the code. Each instrument is one end-of-day file in option/data/,
named after the instrument (SPXW for the European S&P 500 weekly index options, SPY for the American options on
the SPDR S&P 500 ETF) in gzipped CSV or CSV format (SPXW.csv.gz or SPXW.csv; the first one found is read). It
holds one row per trading day and option contract with the columns

    date         trading day, YYYY-MM-DD
    expiration   expiration date, YYYY-MM-DD
    option_type  C for a call, P for a put
    strike       strike price
    price        end-of-day option price
    volume       number of contracts traded on the day
    forward      forward price of the underlying for the expiration
    rate         risk-free rate to the expiration, continuously compounded, as a decimal
    implied_vol  market implied volatility, as a decimal: Black-Scholes on the forward for European options;
                 for American options, Bjerksund-Stensland 2002 with the day's spot and carry from the
                 least-squares fit of the log forward on the maturity (pricer_lsm.fit_forward_curve) and the
                 quote's rate

The loader derives days (calendar days from date to expiration), tau = days / 365 (years),
k = log(strike / forward) and is_call (+1 for a call, -1 for a put), and keeps the quotes with
    7 <= days <= 365,  0.03 <= implied_vol <= 1.5,  |k| <= 0.30,  price >= 0.10,
    out of the money (calls with k >= 0, puts with k <= 0).
Every quote is labelled with its quadrant (split_q): short (days <= 60) or long maturity, near-money (|k| <= 0.05)
or far-money. The cleaned frame is cached in option/data/<SYMBOL>_clean.pkl and rebuilt whenever the input file
changes.

    python data.py [SYMBOL ...]

builds the caches and prints the dataset sizes of Section 4.3 (default: SPXW and SPY).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

OPT_DIR = Path(__file__).resolve().parent
DATA_DIR = OPT_DIR / "data"
RESULTS_DIR = OPT_DIR / "results"

INPUT_COLUMNS = ("date", "expiration", "option_type", "strike", "price", "volume", "forward", "rate",
                 "implied_vol")
INPUT_SUFFIXES = (".csv.gz", ".csv")

# Filters of Section 4.3.
DAYS_MIN, DAYS_MAX = 7, 365
IV_MIN, IV_MAX = 0.03, 1.5
K_MAX = 0.30
PRICE_MIN = 0.10

# Quadrants: short maturity (days <= 60) or long, near-money (|k| <= 0.05) or far-money.
SHORT_DAYS = 60
K_NEAR = 0.05
QUADRANTS = ("short_near", "short_far", "long_near", "long_far")

# Maturity bins of the log xi_0 knots (Appendix D.5): under 30, 30 to 90, 90 to 180, and 180 days and over.
MATURITY_BIN_EDGES = (30, 90, 180)


def input_path(symbol: str) -> Path:
    """The input file of one instrument: option/data/<SYMBOL>.csv.gz or <SYMBOL>.csv."""
    for suffix in INPUT_SUFFIXES:
        p = DATA_DIR / f"{symbol}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no input file for {symbol}: expected one of "
                            + ", ".join(str(DATA_DIR / f"{symbol}{s}") for s in INPUT_SUFFIXES))


def read_input(path: Path) -> pd.DataFrame:
    """The required columns of an input file, checked for presence and missing values."""
    raw = pd.read_csv(path, usecols=lambda c: c in INPUT_COLUMNS,
                      dtype={"date": str, "expiration": str, "option_type": str})
    missing = [c for c in INPUT_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}; required: {list(INPUT_COLUMNS)}")
    raw = raw[list(INPUT_COLUMNS)]
    incomplete = [c for c in INPUT_COLUMNS if raw[c].isna().any()]
    if incomplete:
        raise ValueError(f"{path} has missing values in {incomplete}")
    return raw


def _dates(col: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(col):
        return col.dt.normalize()
    return pd.to_datetime(col.astype(str), format="%Y-%m-%d")


def maturity_bins(days) -> np.ndarray:
    """Maturity bin of the log xi_0 knots (0: under 30 days, 1: 30 to 90, 2: 90 to 180, 3: 180 and over)."""
    return np.searchsorted(np.asarray(MATURITY_BIN_EDGES), np.asarray(days), side="right")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Derived columns, the filters of Section 4.3 and the quadrant labels. Rows are sorted by trading day,
    expiration, strike and type."""
    date, expiration = _dates(raw["date"]), _dates(raw["expiration"])
    option_type = raw["option_type"].astype(str).str.strip().str.upper()
    if not option_type.isin(["C", "P"]).all():
        raise ValueError("option_type must be C or P")
    df = pd.DataFrame({
        "date": date.dt.strftime("%Y-%m-%d"),
        "expiration": expiration.dt.strftime("%Y-%m-%d"),
        "strike": raw["strike"].to_numpy(np.float64),
        "price": raw["price"].to_numpy(np.float64),
        "volume": raw["volume"].to_numpy(np.float64),
        "forward": raw["forward"].to_numpy(np.float64),
        "rate": raw["rate"].to_numpy(np.float64),
        "implied_vol": raw["implied_vol"].to_numpy(np.float64),
        "days": (expiration - date).dt.days.to_numpy(np.int64),
        "is_call": np.where(option_type == "C", 1, -1).astype(np.int64),
    })
    df["tau"] = df["days"] / 365.0
    df["k"] = np.log(df["strike"] / df["forward"])
    keep = ((df["days"] >= DAYS_MIN) & (df["days"] <= DAYS_MAX)
            & (df["implied_vol"] >= IV_MIN) & (df["implied_vol"] <= IV_MAX)
            & (df["k"].abs() <= K_MAX)
            & (df["price"] >= PRICE_MIN)
            & (((df["is_call"] == 1) & (df["k"] >= 0.0)) | ((df["is_call"] == -1) & (df["k"] <= 0.0))))
    df = df[keep].copy()
    short = df["days"] <= SHORT_DAYS
    near = df["k"].abs() <= K_NEAR
    df["split_q"] = np.select([short & near, short & ~near, ~short & near],
                              ["short_near", "short_far", "long_near"], default="long_far")
    df = df.sort_values(["date", "expiration", "strike", "is_call"], kind="mergesort")
    return df.reset_index(drop=True)


def _source_key(path: Path) -> dict:
    st = path.stat()
    return {"input": str(path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "filters": (DAYS_MIN, DAYS_MAX, IV_MIN, IV_MAX, K_MAX, PRICE_MIN, SHORT_DAYS, K_NEAR)}


def cache_path(symbol: str) -> Path:
    return DATA_DIR / f"{symbol}_clean.pkl"


def get_clean(symbol: str, *, force: bool = False) -> pd.DataFrame:
    """The cleaned quotes of one instrument, from the cache when it was built from the current input file."""
    path = input_path(symbol)
    key = _source_key(path)
    cache = cache_path(symbol)
    if cache.exists() and not force:
        with open(cache, "rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, dict) and payload.get("source") == key:
            return payload["frame"]
    df = clean(read_input(path))
    tmp = cache.with_name(cache.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"source": key, "frame": df}, f)
    tmp.replace(cache)
    return df


def trading_days(df: pd.DataFrame) -> list[str]:
    """The trading days of a cleaned frame, in order (YYYY-MM-DD)."""
    return sorted(df["date"].unique())


def day_frames(df: pd.DataFrame) -> dict[str, dict]:
    """{day: {column: values}} for every trading day, the form in which a day is sent to a worker process."""
    return {d: {c: g[c].to_numpy() for c in g.columns} for d, g in df.groupby("date", sort=True)}


def result_path(symbol: str, schedule: str, name: str, day: str) -> Path:
    """results/<SYMBOL>/<schedule>/<name>__<day>.pkl, the output of one calibration or re-pricing."""
    return RESULTS_DIR / symbol / schedule / f"{name}__{day}.pkl"


def main():
    p = argparse.ArgumentParser(description="Build the cleaned option datasets and print their sizes (Section 4.3).")
    p.add_argument("symbols", nargs="*", default=["SPXW", "SPY"], metavar="SYMBOL")
    for symbol in p.parse_args().symbols:
        path = input_path(symbol)
        raw = read_input(path)
        df = get_clean(symbol, force=True)
        days_raw = (_dates(raw["expiration"]) - _dates(raw["date"])).dt.days
        days = trading_days(df)
        print(f"{symbol} ({path.name}): {len(raw):,} input rows, longest maturity "
              f"{days_raw.max() / 365.0:.2f} years; after the filters {len(df):,} quotes on {len(days)} trading "
              f"days ({days[0]} to {days[-1]}), {df['expiration'].nunique()} expirations")


if __name__ == "__main__":
    main()
