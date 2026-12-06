"""Write the four data slices of the COVID-19 study (Section 4.2).

Input: a CSV table in long format, one row per region and day, with columns

    region               country or region name, matched against the
                         region of each slice in ``protocol.SLICES``
    date                 calendar day, YYYY-MM-DD
    cases_per_million    new confirmed cases per million people on that day
    deaths_per_million   new deaths per million people on that day

``--columns`` maps other column names onto these, for example
``--columns region=country date=day``. Rows of other regions or outside the
slices are ignored.

Every slice must have exactly one row for each of its days, with finite,
non-negative values; otherwise the script stops with an error. Each slice
is written to ``data/real/<name>.npz`` with

    t                     day index 0, 1, ..., T-1 (float32)
    cases_pm, deaths_pm   cases and deaths per million per day (float32)
    country               region name
    tag                   epidemic wave
    start_date, end_date  first and last day, YYYY-MM-DD

    python preprocess.py --input table.csv
    python preprocess.py --input table.csv --columns region=country date=day
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from protocol import SLICES  # noqa: E402

OUT_DIR = CODE_DIR / "data" / "real"
FIELDS = ("region", "date", "cases_per_million", "deaths_per_million")


def parse_columns(pairs: list[str]) -> dict[str, str]:
    """``FIELD=COLUMN`` pairs -> {field: column name in the input table}."""
    columns = {f: f for f in FIELDS}
    for pair in pairs:
        field, sep, column = pair.partition("=")
        if not sep or field not in FIELDS or not column:
            raise SystemExit(f"--columns: expected FIELD=COLUMN with FIELD in "
                             f"{', '.join(FIELDS)}; got {pair!r}")
        columns[field] = column
    return columns


def to_float(text: str) -> float:
    text = text.strip()
    return float(text) if text else math.nan


def read_table(path: Path, columns: dict[str, str]) -> dict:
    """Rows of the slice regions within the slice periods, as
    {(region, day): (cases_per_million, deaths_per_million)}."""
    periods: dict[str, list[tuple[date, date]]] = {}
    for s in SLICES:
        periods.setdefault(s.region, []).append(
            (date.fromisoformat(s.start), date.fromisoformat(s.end)))
    rows = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        absent = [c for c in columns.values() if c not in (reader.fieldnames or [])]
        if absent:
            raise SystemExit(f"{path}: no column(s) {', '.join(absent)}")
        for r in reader:
            region = r[columns["region"]]
            if region not in periods:
                continue
            day = date.fromisoformat(r[columns["date"]].strip())
            if not any(a <= day <= b for a, b in periods[region]):
                continue
            if (region, day) in rows:
                raise SystemExit(f"{path}: more than one row for {region} "
                                 f"on {day}")
            rows[(region, day)] = (to_float(r[columns["cases_per_million"]]),
                                   to_float(r[columns["deaths_per_million"]]))
    return rows


def write_slices(rows: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in SLICES:
        first, last = date.fromisoformat(s.start), date.fromisoformat(s.end)
        days = [first + timedelta(days=k) for k in range((last - first).days + 1)]
        missing = [d for d in days if (s.region, d) not in rows]
        if missing:
            raise SystemExit(f"{s.name}: no row for {len(missing)} day(s) of "
                             f"{s.region}, the first on {missing[0]}")
        cases = np.array([rows[(s.region, d)][0] for d in days], dtype=np.float32)
        deaths = np.array([rows[(s.region, d)][1] for d in days], dtype=np.float32)
        for field, x in (("cases_per_million", cases),
                         ("deaths_per_million", deaths)):
            bad = np.flatnonzero(~np.isfinite(x) | (x < 0))
            if bad.size:
                raise SystemExit(f"{s.name}: {field} is missing, not finite or "
                                 f"negative on {len(bad)} day(s), the first on "
                                 f"{days[bad[0]]}")
        np.savez(out_dir / f"{s.name}.npz",
                 t=np.arange(len(days), dtype=np.float32),
                 cases_pm=cases, deaths_pm=deaths,
                 country=s.region, tag=s.tag,
                 start_date=s.start, end_date=s.end)
        print(f"{s.name}: {len(days)} days, {s.start} to {s.end}")


def main():
    p = argparse.ArgumentParser(
        description="Write the four COVID-19 data slices to data/real/ from a "
                    "long table of daily cases and deaths per million.")
    p.add_argument("--input", type=Path, required=True,
                   help="CSV table, one row per region and day")
    p.add_argument("--columns", nargs="+", default=[], metavar="FIELD=COLUMN",
                   help=f"input column holding each of {', '.join(FIELDS)} "
                        f"when it has another name")
    args = p.parse_args()
    write_slices(read_table(args.input, parse_columns(args.columns)), OUT_DIR)


if __name__ == "__main__":
    main()
