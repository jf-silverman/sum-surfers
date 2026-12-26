"""
fill_missing_forecasts.py
-------------------------
Gives a day with no night-before forecast the most recent advance forecast
that covered it (pipeline step 9b, added 2026-12-26).

Why: when the laptop is put away the nightly run is skipped, and those nights'
forecasts were simply missing (12-24, 12-25, 12-26). But each run also saves a
7-day outlook (`week_<made>.csv`) with the inputs it had, so the last run
before a gap has already forecast the skipped days, 2 or more days ahead.
Older inputs can only make such a forecast worse, never better (Joel), unlike
a reconstruction from Surfline's history, which sits close to what happened.

For each recent day without `forecast_<date>.csv`, the newest week file made
BEFORE that day that covers it is written out as the day's forecast, with its
`lead_days` (how many days ahead it was made) and `promoted_from` (the week
file). Days that already have a forecast are never touched (forecast files are
write-once). The scored record keeps `lead_days`, so promoted days can be told
from night-before ones (see `accuracy_by_lead`).

Usage:
    python code/fill_missing_forecasts.py            # the last LOOKBACK_DAYS days
    python code/fill_missing_forecasts.py --report   # accuracy by lead, from the scored record
"""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FORECASTS_DIR = ROOT / "data" / "forecasts"
LOG = FORECASTS_DIR / "forecast_log.csv"
LOOKBACK_DAYS = 7


def week_files(forecasts_dir=FORECASTS_DIR):
    """{made date: path} for every week outlook."""
    out = {}
    for p in forecasts_dir.glob("week_20*.csv"):
        try:
            out[date.fromisoformat(p.stem.split("_")[1])] = p
        except ValueError:
            continue
    return out


def fill(days, forecasts_dir=FORECASTS_DIR):
    """Write a promoted forecast for each day in `days` that has none.
    Returns [(day, lead_days, week file name)] for what was written."""
    weeks = week_files(forecasts_dir)
    written = []
    for day in days:
        out = forecasts_dir / f"forecast_{day.isoformat()}.csv"
        if out.exists():
            continue
        for made in sorted((m for m in weeks if m < day), reverse=True):
            w = pd.read_csv(weeks[made])
            rows = w[w["date"] == day.isoformat()].copy()
            if rows.empty:
                continue
            if "lead_days" not in rows:
                rows["lead_days"] = (day - made).days
            rows["promoted_from"] = weeks[made].name
            rows.to_csv(out, index=False)
            written.append((day, int(rows["lead_days"].iloc[0]), weeks[made].name))
            break
    return written


def accuracy_by_lead(log_path=LOG, band_lower_q=0.15):
    """Mean miss by how many days ahead the forecast was made, from the week
    outlooks' scored rows (every lead, every day), for the current band."""
    s = pd.read_csv(log_path, low_memory=False)
    s = s[(s["forecast_kind"] == "week") & s["actual"].notna() & s["lead_days"].notna()]
    if "band_lower_q" in s:
        s = s[s["band_lower_q"] == band_lower_q]
    s = s.assign(err=(s["predicted"] - s["actual"]).abs(),
                 inside=(s["actual"] >= s["lower_q10"]) & (s["actual"] <= s["upper_q90"]))
    return s.groupby(s["lead_days"].astype(int)).agg(
        hours=("err", "size"), days=("date", "nunique"), mae=("err", "mean"), in_band=("inside", "mean"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        print(accuracy_by_lead().round(2).to_string())
        return
    today = date.today()
    days = [today - timedelta(days=k) for k in range(LOOKBACK_DAYS, -1, -1)]
    done = fill(days)
    for day, lead, src in done:
        print(f"  {day}: no night-before forecast; used {src} ({lead} days ahead)")
    print(f"{len(done)} missing forecast(s) filled from week outlooks.")


if __name__ == "__main__":
    sys.exit(main())
