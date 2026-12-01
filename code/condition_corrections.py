"""
condition_corrections.py
------------------------
A scale-down for hours the model cannot learn yet: Surfline rating POOR or
worse with 14+ mph wind (added 2026-12-01).

Why: such hours are near-empty (training mean 0.8 surfers over 28 hours), but
too rare for the trees to split on; as a model feature they changed nothing
(December check 3d, 2026-11-30). In the scored record 15 such hours on 3 days
(11-13, 11-18, 11-29) were forecast 3.7 on average and came in at 0.8.

Method: every night, from the day-ahead rows of forecast_log.csv scored in the
last WINDOW_DAYS days that meet the condition, factor = total actual / total
forecast, clipped to [MIN_FACTOR, 1] (it only ever scales down), applied to
the hour's median and both band edges. It fits on the forecast before this
correction (`predicted_before_condition`, written beside the published one),
so it never fits on its own output. Needs MIN_HOURS hours on MIN_DAYS days,
else no change. Thin evidence on purpose kept conservative: rerun the check
as winter adds such hours.
"""

from datetime import timedelta

import numpy as np
import pandas as pd

POOR_MAX_RATING = 1          # Surfline rating_value: 0 VERY POOR, 1 POOR
WIND_MIN_MPH = 14.0
WINDOW_DAYS = 120
MIN_HOURS = 10
MIN_DAYS = 3
MIN_FACTOR = 0.1


def applies(rating, wind):
    """True for an hour rated POOR or worse with 14+ mph wind (raw values)."""
    try:
        return float(rating) <= POOR_MAX_RATING and float(wind) >= WIND_MIN_MPH
    except (TypeError, ValueError):
        return False


def fit(log, today, window_days=WINDOW_DAYS):
    """{'factor', 'n_hours', 'n_days', 'applied', 'reason'}."""
    out = dict(factor=1.0, n_hours=0, n_days=0, applied=False, reason="")
    need = {"raw_rating_value", "raw_wind_speed_mph", "actual", "predicted", "date"}
    if log is None or log.empty or not need <= set(log.columns):
        out["reason"] = "no scored record with raw rating and wind"
        return out
    s = log[(log.get("forecast_kind", "day_ahead") == "day_ahead") & log["actual"].notna()].copy()
    d = pd.to_datetime(s["date"]).dt.date
    s = s[(d >= today - timedelta(days=window_days)) & (d < today)]
    s = s[[applies(r, w) for r, w in zip(s["raw_rating_value"], s["raw_wind_speed_mph"])]]
    out["n_hours"], out["n_days"] = len(s), s["date"].nunique()
    if len(s) < MIN_HOURS or out["n_days"] < MIN_DAYS:
        out["reason"] = f"{len(s)} matching hours on {out['n_days']} days (need {MIN_HOURS} on {MIN_DAYS})"
        return out
    pred = (pd.to_numeric(s["predicted_before_condition"], errors="coerce").fillna(s["predicted"])
            if "predicted_before_condition" in s else s["predicted"]).astype(float)
    total = float(pred.sum())
    if total <= 0:
        out["reason"] = "matching hours were forecast at zero"
        return out
    out["factor"] = float(np.clip(float(s["actual"].sum()) / total, MIN_FACTOR, 1.0))
    out["applied"] = out["factor"] < 1.0
    out["reason"] = (f"{len(s)} hours on {out['n_days']} days: forecast {pred.mean():.1f}, "
                     f"actual {s['actual'].mean():.1f}")
    return out


def load_and_fit(log_path, today):
    try:
        log = pd.read_csv(log_path)
    except (OSError, ValueError) as e:
        out = fit(None, today)
        out["reason"] = f"could not read the forecast log ({type(e).__name__})"
        return out
    return fit(log, today)
