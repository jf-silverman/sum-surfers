"""fill_missing_forecasts (2026-12-26): a skipped night's forecast comes from
the newest week outlook made before the day, marked with how far ahead."""

import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import fill_missing_forecasts as fmf  # noqa: E402


def week(tmp, made, days):
    rows = [dict(date=d, hour_local="10:00", predicted=p, lower_q10=1, upper_q90=20, lead_days=(date.fromisoformat(d) - date.fromisoformat(made)).days,
                 forecast_made_at=f"{made}T20:40:00") for d, p in days]
    pd.DataFrame(rows).to_csv(tmp / f"week_{made}.csv", index=False)


def test_uses_the_newest_outlook_made_before_the_day(tmp_path):
    week(tmp_path, "2026-12-20", [("2026-12-24", 5.0), ("2026-12-25", 6.0)])
    week(tmp_path, "2026-12-22", [("2026-12-24", 9.0), ("2026-12-25", 10.0)])
    done = fmf.fill([date(2026, 12, 24), date(2026, 12, 25)], tmp_path)
    assert done == [(date(2026, 12, 24), 2, "week_2026-12-22.csv"), (date(2026, 12, 25), 3, "week_2026-12-22.csv")]
    f = pd.read_csv(tmp_path / "forecast_2026-12-24.csv")
    assert f.predicted.iloc[0] == 9.0 and f.lead_days.iloc[0] == 2 and f.promoted_from.iloc[0] == "week_2026-12-22.csv"


def test_never_overwrites_a_real_forecast(tmp_path):
    week(tmp_path, "2026-12-22", [("2026-12-23", 9.0)])
    pd.DataFrame([dict(date="2026-12-23", predicted=1.0)]).to_csv(tmp_path / "forecast_2026-12-23.csv", index=False)
    assert fmf.fill([date(2026, 12, 23)], tmp_path) == []
    assert pd.read_csv(tmp_path / "forecast_2026-12-23.csv").predicted.iloc[0] == 1.0


def test_an_outlook_made_on_the_day_itself_is_not_used(tmp_path):
    week(tmp_path, "2026-12-24", [("2026-12-24", 3.0)])
    assert fmf.fill([date(2026, 12, 24)], tmp_path) == []


def test_email_labels_a_filled_forecast(tmp_path, monkeypatch):
    import email_daily_report as er
    week(tmp_path, "2026-12-22", [("2026-12-25", 9.0)])
    fmf.fill([date(2026, 12, 25)], tmp_path)
    monkeypatch.setattr(er.pdp, "FORECASTS_DIR", tmp_path)
    _rows, made = er.load_recorded_forecast(date(2026, 12, 25))
    assert "3 days ahead" in made and "week outlook" in made
