"""The rolling-origin protocol of the COVID-19 study (Section 4.2): the four
data slices, the forecast origins, the seeds, the window and the horizons.

Each slice is one epidemic wave in one country. ``preprocess.py`` writes it
to ``data/real/<name>.npz``; the sweep drivers and ``significance.py`` read
the slices from this registry.
"""
from __future__ import annotations

from typing import NamedTuple


class Slice(NamedTuple):
    name: str    # file stem: data/real/<name>.npz
    region: str  # value of the region column of the input table
    tag: str     # epidemic wave
    label: str   # short label for printed tables
    start: str   # first day, YYYY-MM-DD
    end: str     # last day, YYYY-MM-DD


SLICES = (
    Slice("United_Kingdom_alpha", "United Kingdom", "alpha", "UK Alpha",
          "2020-09-01", "2021-02-28"),
    Slice("United_Kingdom_delta", "United Kingdom", "delta", "UK Delta",
          "2021-07-01", "2021-12-31"),
    Slice("United_States_winter", "United States", "winter", "US Winter",
          "2020-09-01", "2021-02-28"),
    Slice("United_States_delta", "United States", "delta", "US Delta",
          "2021-07-01", "2021-12-31"),
)
SLICE_NAMES = [s.name for s in SLICES]
SLICE_LABELS = {s.name: s.label for s in SLICES}

ORIGINS = list(range(60, 166, 7))  # forecast origins t0 = 60, 67, ..., 165
SEEDS = [0, 1, 2]
WINDOW_DAYS = 60    # N, the calibration window ending at the origin
INNER_VAL_DAYS = 7  # last days of the window, used to select the checkpoint
# Forecast horizons written to every metrics.json: h = 7 is the reported
# horizon; h = 14 enters the count of anomalous forecasts (Appendix C.1).
FORECAST_H = (7, 14)
