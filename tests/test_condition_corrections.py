"""condition_corrections (2026-12-01): POOR rating with 14+ mph wind scales the
forecast down by the ratio seen in the scored record."""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import condition_corrections as cc  # noqa: E402

TODAY = date(2026, 12, 1)


def log(n_days=3, per_day=5, pred=4.0, actual=1.0, **extra):
    rows = [dict(date=f"2026-11-{10 + d:02d}", forecast_kind="day_ahead", predicted=pred, actual=actual,
                 raw_rating_value=1, raw_wind_speed_mph=16.0, **extra)
            for d in range(n_days) for _ in range(per_day)]
    rows += [dict(date="2026-11-20", forecast_kind="day_ahead", predicted=20.0, actual=30.0,
                  raw_rating_value=3, raw_wind_speed_mph=5.0)] * 20   # not matching; ignored
    return pd.DataFrame(rows)


def test_matching_hours_set_the_ratio():
    """Regression: 15 such hours on 3 days were forecast 3.7 and came in at 0.8."""
    f = cc.fit(log(), TODAY)
    assert f["applied"] and abs(f["factor"] - 0.25) < 1e-9 and f["n_hours"] == 15


def test_only_scales_down():
    assert cc.fit(log(actual=8.0), TODAY)["factor"] == 1.0


def test_needs_three_days():
    f = cc.fit(log(n_days=2, per_day=10), TODAY)
    assert not f["applied"] and f["factor"] == 1.0


def test_fits_on_the_forecast_before_the_correction():
    f = cc.fit(log(pred=1.0, predicted_before_condition=4.0), TODAY)
    assert abs(f["factor"] - 0.25) < 1e-9


def test_condition():
    assert cc.applies(1, 14) and cc.applies(0, 20) and cc.applies("1", "14.5")
    assert not cc.applies(2, 20) and not cc.applies(1, 13.9) and not cc.applies(None, 20)
