"""
Evening email: the day's forecast with the day's actual counts drawn over it.

Answers one question each night — how did today's forecast actually do? The
chart shows the forecast (median line and central band) with the real hourly
detection counts plotted on top, so the misses are visible rather than
summarized.

Where the forecast comes from matters, and the script is explicit about it:

- **Recorded** (`data/forecasts/forecast_<date>.csv`): written by
  `plot_daily_prediction.py` when the forecast was made, before the day
  happened. This is the real thing and is used whenever it exists.
- **Reconstructed** (`--allow-reconstruct`): no record exists, so a model is
  fit on rows strictly *before* the target date and asked to predict it. That
  is a re-enactment, not the original forecast — a model fit today has
  seen months the original had not. Charts and emails built this way say so.

Only days that already have detections are reported on, so an evening run after
the pipeline has counted the day works without special-casing.

Usage:
    python code/email_daily_report.py                  # most recent counted day
    python code/email_daily_report.py --date 2026-09-21
    python code/email_daily_report.py --no-send        # build the chart only
"""

import argparse
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_daily_prediction as pdp  # noqa: E402
import surfline_request_log as srl  # noqa: E402
import fetch_nws_alerts as nws  # noqa: E402
from send_email import send_email  # noqa: E402

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_CSV = _PROJECT_ROOT / "data" / "predictions" / "predictions.csv"
# Sub-hourly set counts (detect_subhourly.py, step 4b): two more per hour, 18
# and 36 min after the main clip. Shown on the chart and in the table; the
# headline accuracy numbers stay on the hourly counts the forecast is trained on.
SUBHOURLY_CSV = _PROJECT_ROOT / "data" / "predictions" / "subhourly_counts.csv"
# Dated report artefacts go to daily/ (pruned); the one published copy the
# README embeds goes to published/. See plot_daily_prediction.py for the split.
OUT_DIR = _PROJECT_ROOT / "data" / "charts" / "daily"
PUBLISHED_DIR = _PROJECT_ROOT / "data" / "charts" / "published"
for _d in (OUT_DIR, PUBLISHED_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def actual_counts(target_date):
    """Hourly detection counts for a date: [(datetime, count), ...]."""
    df = pd.read_csv(PREDICTIONS_CSV, float_precision="round_trip")
    df = df[(df["date"] == target_date.isoformat())
            & (df["quality_ok"].astype(str) == "True")
            & df["surfer_count"].notna()]
    out = []
    for _, r in df.iterrows():
        hh, mm = map(int, str(r["time_local"]).split(":")[:2])
        out.append((datetime(target_date.year, target_date.month, target_date.day, hh, mm),
                    float(r["surfer_count"])))
    return sorted(out)


def subhourly_counts(target_date):
    """Sub-hourly set counts for a date: [(datetime, count), ...]; [] if none."""
    if not SUBHOURLY_CSV.exists():
        return []
    df = pd.read_csv(SUBHOURLY_CSV)
    df = df[(df["date"] == target_date.isoformat())
            & (df["quality_ok"].astype(str) == "True") & df["set_count"].notna()]
    out = []
    for _, r in df.iterrows():
        hh, mm = map(int, str(r["time_local"]).split(":")[:2])
        out.append((datetime(target_date.year, target_date.month, target_date.day, hh, mm),
                    float(r["set_count"])))
    return sorted(out)


HOUR_CUT = 6  # same threshold as detect_surfers.HYBRID_CUT


HOURLY_FRAME_COLS = ["frame_count_t05", "frame_count_1", "frame_count_t15", "frame_count_2",
                     "frame_count_t35", "frame_count_3", "frame_count_t45"]


def frame_counts(target_date):
    """Every per-frame count behind each look, keyed by the look's time: the
    hourly clip's seven frames (0.5-4.5 s) and each between-hours set's ten."""
    out = {}
    day = (target_date.year, target_date.month, target_date.day)
    df = pd.read_csv(PREDICTIONS_CSV, float_precision="round_trip")
    df = df[(df["date"] == target_date.isoformat()) & (df["quality_ok"].astype(str) == "True")]
    for _, r in df.iterrows():
        hh, mm = map(int, str(r["time_local"]).split(":")[:2])
        out[datetime(*day, hh, mm)] = [float(r[c]) for c in HOURLY_FRAME_COLS
                                       if c in r and pd.notna(r[c])]
    if SUBHOURLY_CSV.exists():
        sdf = pd.read_csv(SUBHOURLY_CSV)
        sdf = sdf[(sdf["date"] == target_date.isoformat())
                  & (sdf["quality_ok"].astype(str) == "True")]
        for _, r in sdf.iterrows():
            hh, mm = map(int, str(r["time_local"]).split(":")[:2])
            out[datetime(*day, hh, mm)] = [float(r[f"count_f{i:02d}"]) for i in range(10)
                                           if pd.notna(r.get(f"count_f{i:02d}"))]
    return out


def hour_counts(actuals, subs, frames=None):
    """One count per hour from its three looks (Joel, 2026-11-01).

    The looks are the hourly clip's count and the between-hours sets after it,
    before the next hourly clip (normally two, at +18 and +36 min), each already
    reduced by the hourly rule (median of its frames below 6, max from 6). If
    most looks are 6+, the hour is the max of the looks, since on a busy,
    good-surf hour riders leave the frame behind the cliff during sets and the
    highest look is closest to the lineup. Otherwise it is the median of every
    frame count behind those looks (27 for a full hour: 7 hourly + 10 + 10),
    falling back to the median of the looks if the frame counts are missing.
    Returns [(hourly clip time, count, [looks]), ...]; with no between-hours
    sets the hourly count passes through unchanged.
    """
    frames = frames or {}
    out = []
    for i, (when, c) in enumerate(actuals):
        nxt = actuals[i + 1][0] if i + 1 < len(actuals) else datetime.max
        after = [(t, v) for t, v in subs if when < t < nxt]
        if not after:
            out.append((when, float(c), [c]))
            continue
        looks = [c] + [v for _t, v in after]
        if sum(v >= HOUR_CUT for v in looks) > len(looks) / 2:
            out.append((when, float(max(looks)), looks))
            continue
        pooled = [x for t in [when] + [t for t, _v in after] for x in frames.get(t, [])]
        out.append((when, float(np.median(pooled if pooled else looks)), looks))
    return out


def subhourly_between(actuals, subs):
    """{index of hourly actual: [sub-hourly counts after it, before the next]}."""
    out = {}
    for i, (when, _c) in enumerate(actuals):
        nxt = actuals[i + 1][0] if i + 1 < len(actuals) else datetime.max
        out[i] = [c for t, c in subs if when < t < nxt]
    return out


def most_recent_counted_day(lookback=30):
    df = pd.read_csv(PREDICTIONS_CSV, float_precision="round_trip")
    df = df[(df["quality_ok"].astype(str) == "True") & df["surfer_count"].notna()]
    if df.empty:
        return None
    today = datetime.now().date()
    dates = sorted({datetime.strptime(d, "%Y-%m-%d").date() for d in df["date"]}, reverse=True)
    for d in dates:
        if (today - d).days <= lookback:
            return d
    return dates[0]


def load_recorded_forecast(target_date):
    path = pdp.FORECASTS_DIR / f"forecast_{target_date.isoformat()}.csv"
    if not path.exists():
        return None
    fc = pd.read_csv(path)
    # The nominal band this file was written with. Forecast files from before
    # 2026-10-20 have no band_* columns and used q0.10/q0.90, so the label is
    # read off the file rather than off today's FAN_LEVELS: re-scoring an
    # August day must still call its band 80%, because that is what it was.
    lo_q = float(fc["band_lower_q"].iloc[0]) if "band_lower_q" in fc else 0.10
    hi_q = float(fc["band_upper_q"].iloc[0]) if "band_upper_q" in fc else 0.90
    band_label = f"{round((hi_q - lo_q) * 100)}%"
    rows = []
    for _, r in fc.iterrows():
        hh, mm = map(int, str(r["hour_local"]).split(":")[:2])
        rows.append(dict(
            hour=datetime(target_date.year, target_date.month, target_date.day, hh, mm),
            point=float(r["predicted"]), lower=float(r["lower_q10"]), upper=float(r["upper_q90"]),
            band_label=band_label))
    made_at = str(fc["forecast_made_at"].iloc[0]) if "forecast_made_at" in fc else "unknown"
    # A forecast filled in from an earlier week outlook (fill_missing_forecasts,
    # 2026-12-26) says how far ahead it was made, so a longer-range forecast is
    # never read as a night-before one.
    if "promoted_from" in fc and "lead_days" in fc and pd.notna(fc["lead_days"].iloc[0]):
        lead = int(fc["lead_days"].iloc[0])
        made_at += f", {lead} days ahead (from that night's week outlook; no run the night before)"
    return rows, made_at


def reconstruct_forecast(target_date):
    """Refit on rows strictly before target_date, then predict its hours.

    Deliberately excludes the target day so the reconstruction cannot score
    itself on data it trained on. It still is not the original forecast: this
    model has seen everything up to yesterday, where the original saw only up to
    its own run date. Used only when no recorded forecast exists.
    """
    import fit_surfer_count_model as fit  # noqa: PLC0415

    X, y, df, _numeric_cols = fit.load_and_prepare(tide_correction=fit.PUBLISH_TIDE_CORRECTION)
    mask = pd.to_datetime(df["date"]).dt.date < target_date
    if mask.sum() < 100:
        raise RuntimeError(f"Only {int(mask.sum())} rows before {target_date} — too few to refit.")

    X_train, y_train = X[mask], np.asarray(y[mask], dtype=float)
    models = {lv: fit.fit_quantile_model_robust(X_train, y_train, lv, allow_degenerate=True)[0]
              for lv in pdp.FAN_LEVELS}

    # Feature rows for the target day come from the same predictor map the chart
    # uses, so a reconstruction and a real forecast are built the same way.
    rows = []
    day_rows = df[pd.to_datetime(df["date"]).dt.date == target_date]
    if day_rows.empty:
        raise RuntimeError(f"No feature rows for {target_date}; cannot reconstruct.")
    Xd = X[pd.to_datetime(df["date"]).dt.date == target_date]
    for (_, frow), (_, xrow) in zip(day_rows.iterrows(), Xd.iterrows()):
        hour = int(frow["hour_local"])
        x1 = xrow.to_frame().T
        q = {}
        running = 0.0
        for lv in pdp.FAN_LEVELS:
            running = max(running, float(models[lv].predict(x1)[0]))
            q[lv] = running
        rows.append(dict(hour=datetime(target_date.year, target_date.month, target_date.day, hour, 0),
                         point=q[0.50], lower=q[pdp.FAN_LEVELS[0]],
                         upper=q[pdp.FAN_LEVELS[-1]], band_label=pdp.BAND_LABEL))
    return sorted(rows, key=lambda r: r["hour"]), None


FEATURES_CSV = _PROJECT_ROOT / "data" / "training_features.csv"

# Thresholds for band_health_note. 0.30 is the point agreed on 2026-10-20: the
# forecast's lower band edge moved q0.10 -> q0.15 that day because the 10th
# percentile of hourly surfer count had become exactly zero, and the share of
# empty hours is seasonal (7.6% in 2026-08, 19.5% in 2026-10, against 33.8%
# and 38.9% recorded in 2025-11 and 2025-12). Past roughly 30% the single
# quantile model is fighting the data hard enough that the hurdle model in
# code/eval_hurdle_model.py -- already measured 2026-09-22, better pinball on
# 5 of 5 seeds, left unadopted -- is worth the model-family swap. This note
# exists so that decision is prompted by the data rather than remembered.
EMPTY_SHARE_TRIGGER = 0.30   # retired 2026-11-14; kept for the history above
# Band coverage alarm (2026-11-14): targets are 15% below and 10% above.
COVERAGE_WINDOW_DAYS = 30
COVERAGE_MIN_HOURS = 100
BELOW_BAND_TRIGGER = 0.20
ABOVE_BAND_TRIGGER = 0.15
# A hurdle lower edge is legitimately zero on quiet hours (35 of 90 on the
# 2026-10-21 outlook), so only a near-total pin is a symptom. 0.80 sits above
# the worst legitimate share seen and below a genuine collapse, which is 1.00.
LOWER_EDGE_PINNED_SHARE_TRIGGER = 0.80
FLAT_EDGE_TOLERANCE = 0.01   # an edge this flat across a day is a constant
# Both edge tests look only at hours the forecast itself calls busy. A zero
# lower edge under a zero forecast is the hurdle saying "empty", which is what
# a stormy, high-tide day should look like; on 2026-11-13 (VERY_POOR, 15-23 mph
# wind, rain, midday tide 4.2-4.8 ft) 10 of 12 hours were that, and the check
# raised a false alarm. A collapse shows as zero edges under BUSY forecasts.
BUSY_FORECAST_MIN = 5.0
EMPTY_SHARE_WINDOW_DAYS = 30


GATE_REASONS = {
    "dark_or_night": "too dark",
    "foggy_or_blurred": "fog or blur",
    "night_sensor_noise": "night sensor noise",
    "too_dark_human_review": "too dark (hand review)",
}


def rejected_frames(target_date, preds_csv=None, sub_csv=None):
    """Frames the image-quality gate rejected on a date: [(time, file, reason), ...].

    Joel asked (2026-11-03) for the names in the email, so he can find and
    review them. Hourly frames are data/j_shore_cam/surf_crops/<file>; a
    between-hours set is judged on its middle frame, listed as
    data/j_shore_cam/subhourly_crops/<date>/<file>.
    """
    out = []
    preds = pd.read_csv(preds_csv or PREDICTIONS_CSV, usecols=["date", "time_local", "filename",
                                                               "quality_ok", "quality_reason"])
    preds = preds[(preds["date"] == target_date.isoformat())
                  & (preds["quality_ok"].astype(str) != "True")]
    for _, r in preds.iterrows():
        out.append((str(r["time_local"])[:5], r["filename"], str(r["quality_reason"])))
    sub_path = sub_csv or SUBHOURLY_CSV
    if Path(sub_path).exists():
        sub = pd.read_csv(sub_path)
        sub = sub[(sub["date"] == target_date.isoformat())
                  & (sub["quality_ok"].astype(str) != "True")]
        for _, r in sub.iterrows():
            hhmm = str(r["time_local"])[:5]
            out.append((hhmm, f"sub{target_date.isoformat()}_{hhmm.replace(':', '-')}_f05.jpg "
                              f"(between-hours set)", str(r["quality_reason"])))
    return sorted(out)


def rejected_frames_text(rows):
    if not rows:
        return ""
    lines = [f"  {t}  {f}  ({GATE_REASONS.get(why, why)})" for t, f, why in rows]
    return ("Frames the image-quality gate rejected (not counted), for review:\n"
            + "\n".join(lines))


SKIPPED_RUN_MARKER = Path(__file__).resolve().parent.parent / "data" / ".last_skipped_run"


def skipped_run_note(path=None):
    """One line when a nightly run was skipped by local_pipeline.sh's power and
    network gate (2026-11-28), else "". The pipeline writes the marker on a
    skip and removes it after this email goes out."""
    p = Path(path) if path else SKIPPED_RUN_MARKER
    try:
        day, state = p.read_text().strip().split("|", 1)
    except (OSError, ValueError):
        return ""
    when = datetime.strptime(day, "%Y-%m-%d").strftime("%a %b %d")
    return (f"The {when} run was skipped ({state} at the deadline). That night's forecast "
            f"was not made; its counts are backfilled by this run.")


def cloudflare_note(day=None, path=None):
    """One line naming tonight's Cloudflare refusals, or "" when there were none."""
    b = srl.blocks_on(day, path)
    if not b:
        return ""
    # By what was blocked (clips vs conditions) and why (2026-12-14): the two
    # are blocked separately, and a clip block costs nothing that tomorrow's
    # run cannot fetch, while a conditions block can cost the forecast.
    targets = b.get("by_target") or {k: {"unrecorded": n} for k, n in b["by_kind"].items()}
    parts = []
    for t in ("conditions", "clips", "other"):
        if t in targets:
            n = sum(targets[t].values())
            why = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(targets[t].items(), key=lambda kv: -kv[1]))
            parts.append(f"{t} {n} ({why})")
    return (f"Surfline refused {b['refused']} of {b['requests']} requests tonight, "
            f"{b['first']} to {b['last']}: {'; '.join(parts)}. "
            f"Per-request detail is in data/logs/surfline_requests.csv.")


def band_health_note():
    """Flags the two conditions that would reopen the forecast-band question.

    Cheap on purpose: one 2,000-row CSV read (~7ms) and one 13-row read, no
    model fitting. Refitting anything -- let alone re-running the hurdle
    comparison, which fits nine quantile models twice over several seeds --
    would be far too heavy for a nightly job, and is not needed to know
    WHETHER to look.

    Two signals, strongest first:

    1. The newest forecast's lower edges, tested for being CONSTANT rather
       than merely zero. A lower edge that cannot be missed from below hands
       the coverage metric free credit, which is what went unnoticed from
       2026-10-12 to 2026-10-19 and is the reason this check exists. But since
       2026-10-20 the edges come from a hurdle fit, and a hurdle returns a
       genuine zero whenever P(no surfers) exceeds the band's lower quantile --
       an informative answer about a quiet dawn hour, not a collapse. On the
       2026-10-21 outlook that is 35 of 90 hours. So a zero on its own is no
       longer a symptom; what is, is an edge that does not VARY, or one that
       is zero on nearly every hour.
    2. The band's live coverage over the last 30 days: misses below and above
       against the targets. (Until 2026-11-14 this was the share of empty
       hours, a reminder to adopt the hurdle model, which was done 2026-10-20.)

    Returns "" when both are fine, so the email stays quiet unless there is
    something to act on.
    """
    lines = []

    # 1. the band that was just written for tomorrow
    newest = sorted(pdp.FORECASTS_DIR.glob("forecast_20*.csv"))
    if newest:
        try:
            fc = pd.read_csv(newest[-1])
            lo_q = float(fc["band_lower_q"].iloc[0]) if "band_lower_q" in fc else 0.10
            busy = pd.to_numeric(fc["predicted"], errors="coerce") >= BUSY_FORECAST_MIN
            lower = pd.to_numeric(fc.loc[busy, "lower_q10"], errors="coerce").dropna()
            pinned = int((lower <= 0).sum())
            share = pinned / len(lower) if len(lower) else 0.0
            # A single hour cannot be "constant"; don't call one a collapse.
            flat = len(lower) > 1 and float(lower.max() - lower.min()) <= FLAT_EDGE_TOLERANCE
            if flat or share >= LOWER_EDGE_PINNED_SHARE_TRIGGER:
                why = (f"does not vary at all across hours forecast at "
                       f"{BUSY_FORECAST_MIN:g}+ (every one at {lower.iloc[0]:.2f})" if flat else
                       f"sits at zero on {pinned} of the {len(lower)} hours forecast at "
                       f"{BUSY_FORECAST_MIN:g}+ surfers")
                # Kept short on purpose (Joel, 2026-11-28: the old paragraph
                # was too long). The why is in PROJECT_HISTORY 2026-10-20.
                lines.append(
                    f"lower edge {why} in {newest[-1].name}. Check the chart step's "
                    f"'Degenerate quantile' and 'Hurdle band' lines.")
        except (OSError, ValueError, KeyError, IndexError) as e:
            lines.append(f"Could not read {newest[-1].name} to check the band "
                         f"({type(e).__name__}).")

    # 2. the band's live coverage over the last month (replaced the empty-hour
    # share trigger on 2026-11-14). That trigger asked for the hurdle model,
    # which has drawn the band's edges since 2026-10-20; with last winter's
    # empty share reaching 34-39% it would have fired every night until spring
    # with advice already taken. What can still go wrong is the band itself,
    # so this watches its misses against the scored record.
    try:
        log = (pd.read_csv(pdp.FORECAST_LOG_PATH) if Path(pdp.FORECAST_LOG_PATH).exists()
               else pd.DataFrame(columns=["forecast_kind", "actual", "date"]))
        log = log[(log["forecast_kind"] == "day_ahead") & log["actual"].notna()]
        cutoff = (datetime.now().date() - timedelta(days=COVERAGE_WINDOW_DAYS)).isoformat()
        recent = log[log["date"].astype(str) >= cutoff]
        if len(recent) >= COVERAGE_MIN_HOURS:
            below = float((recent["actual"] < recent["lower_q10"]).mean())
            above = float((recent["actual"] > recent["upper_q90"]).mean())
            lo_q = float(recent["band_lower_q"].iloc[-1]) if "band_lower_q" in recent else 0.15
            hi_q = float(recent["band_upper_q"].iloc[-1]) if "band_upper_q" in recent else 0.90
            if below > BELOW_BAND_TRIGGER or above > ABOVE_BAND_TRIGGER:
                lines.append(
                    f"last {COVERAGE_WINDOW_DAYS} days ({len(recent):,} hours): {below:.0%} of hours fell "
                    f"below the band (target {lo_q:.0%}), {above:.0%} above (target {1 - hi_q:.0%}). "
                    f"See the chart step's 'Band edge calibration' line.")
    except (OSError, ValueError, KeyError) as e:
        lines.append(f"Could not read the forecast log to check the band's coverage "
                     f"({type(e).__name__}).")

    return ("\n".join(f"Forecast band check: {ln}" for ln in lines) + "\n") if lines else ""


def tide_by_hour(target_date):
    """[(datetime, tide_ft), ...] for the day: the forecast record's hourly
    Surfline tide when there is one, else the training features table.

    The record covers every forecast hour (first light to last light), so the
    line spans the same x range as the forecast. The training table only has
    counted hours, which left the line starting and stopping an hour or two
    inside the forecast's (Joel, 2026-11-08). Both hold the same harmonic tide.
    """
    record = pdp.FORECASTS_DIR / f"forecast_{target_date.isoformat()}.csv"
    if record.exists():
        rec = pd.read_csv(record)
        if "tide_ft" in rec.columns and rec["tide_ft"].notna().any():
            out = []
            for _, r in rec[rec["tide_ft"].notna()].iterrows():
                hh, mm = map(int, str(r["hour_local"]).split(":")[:2])
                out.append((datetime(target_date.year, target_date.month, target_date.day, hh, mm),
                            float(r["tide_ft"])))
            return sorted(out)
    if not FEATURES_CSV.exists():
        return []
    df = pd.read_csv(FEATURES_CSV, float_precision="round_trip")
    df = df[(df["date"] == target_date.isoformat()) & df["tide_ft"].notna()]
    if df.empty:
        return []
    # One row per hour: duplicate hours (two clips in the same hour) carry the
    # same tide, so taking the first is enough.
    seen, out = set(), []
    for _, r in df.sort_values("hour_local").iterrows():
        hour = int(r["hour_local"])
        if hour in seen:
            continue
        seen.add(hour)
        out.append((datetime(target_date.year, target_date.month, target_date.day, hour, 0),
                    float(r["tide_ft"])))
    return out


SUBHOURLY_CROPS = _PROJECT_ROOT / "data" / "j_shore_cam" / "subhourly_crops"


def hour_frames(target_date):
    """One entry per counted hour, with the count the table shows and the frame
    that count came from: [{"hour", "count", "shot", "path"}, ...].

    Since 2026-11-01 the table and chart use each hour's three-look count
    (hour_counts), but extreme_frames kept choosing hours by the hourly clip
    alone, so the "busiest" and "biggest miss" frames could name a different
    hour from the table (11-11: the table's 3 pm hour counted 82 from its
    3:44 set; the frames picked 4:02 pm at 68). When an hour took the max of
    its looks and that max is a between-hours set's, the frame shown is that
    set's most crowded frame; otherwise (the hourly clip's own count, or a
    median) it is the hourly clip's primary crop.
    """
    preds = pd.read_csv(PREDICTIONS_CSV, float_precision="round_trip")
    preds = preds[(preds["date"] == target_date.isoformat())
                  & (preds["quality_ok"].astype(str) == "True") & preds["surfer_count"].notna()]
    day = (target_date.year, target_date.month, target_date.day)
    files = {datetime(*day, *map(int, str(r["time_local"]).split(":")[:2])): r["filename"]
             for _, r in preds.iterrows()}
    sub_rows = {}
    if SUBHOURLY_CSV.exists():
        sub = pd.read_csv(SUBHOURLY_CSV)
        sub = sub[(sub["date"] == target_date.isoformat())
                  & (sub["quality_ok"].astype(str) == "True") & sub["set_count"].notna()]
        sub_rows = {datetime(*day, *map(int, str(r["time_local"]).split(":")[:2])): r
                    for _, r in sub.iterrows()}
    actuals = actual_counts(target_date)
    subs = subhourly_counts(target_date)
    out = []
    for i, (when, count, looks) in enumerate(hour_counts(actuals, subs, frame_counts(target_date))):
        entry = {"hour": when, "count": count, "shot": when,
                 "path": pdp.ds.CROPS_DIR / files.get(when, "")}
        took_max = len(looks) > 1 and sum(v >= HOUR_CUT for v in looks) > len(looks) / 2
        if took_max and count != looks[0]:
            end = actuals[i + 1][0] if i + 1 < len(actuals) else datetime.max
            for t in sorted(sub_rows):
                r = sub_rows[t]
                if when < t < end and float(r["set_count"]) == count:
                    counts = [r.get(f"count_f{k:02d}") for k in range(10)]
                    best = max(range(10), key=lambda k: -1 if pd.isna(counts[k]) else counts[k])
                    name = f"sub{target_date.isoformat()}_{t.strftime('%H-%M')}_f{best:02d}.jpg"
                    entry.update(shot=t, path=SUBHOURLY_CROPS / target_date.isoformat() / name)
                    break
        out.append(entry)
    return out


def extreme_frames(target_date, model=None, forecast_rows=None):
    """Detector frames at the day's telling hours.

    Three are about where COUNTING is hardest to trust — the busiest hour, an
    empty hour, and the quietest non-empty one. The fourth, added 2026-09-28, is
    about where FORECASTING went wrong: the hour whose predicted count missed the
    counted one by the most. That is the frame worth actually looking at, because
    it is the one place a bad number and the picture behind it can be compared
    directly, which separates "the model was wrong" from "the detector was wrong".

    `forecast_rows` is optional; without it the divergence frame is simply
    omitted rather than failing, since some days have no recorded forecast.

    Returns [(label, path, visible_count, stamp), ...].
    """
    hours = hour_frames(target_date)
    if not hours:
        return []

    picks = []          # (label, hour entry, extra banner text)
    busiest = max(hours, key=lambda h: h["count"])
    picks.append(("Busiest hour", busiest, ""))
    zeros = [h for h in hours if h["count"] == 0]
    if zeros:
        picks.append(("Empty hour", zeros[0], ""))
    nonzero = [h for h in hours if h["count"] > 0]
    if nonzero:
        quietest = min(nonzero, key=lambda h: h["count"])
        if quietest["path"] != busiest["path"]:
            picks.append(("Quietest hour above zero", quietest, ""))

    if forecast_rows:
        by_hour = {r["hour"].hour: r for r in forecast_rows}
        best_gap, best_h, best_f = -1.0, None, None
        for h in hours:
            f = by_hour.get(h["hour"].hour)
            if f is None:
                continue
            gap = abs(f["point"] - h["count"])
            if gap > best_gap:
                best_gap, best_h, best_f = gap, h, f
        if best_h is not None and best_gap > 0:
            direction = "over" if best_f["point"] > best_h["count"] else "under"
            note = f"  |  forecast {best_f['point']:.1f}, {direction} by {best_gap:.1f}"
            dup = next((i for i, (_l, h, _e) in enumerate(picks) if h["path"] == best_h["path"]), None)
            if dup is None:
                picks.append(("Biggest forecast miss", best_h, note))
            else:
                label, h, _old = picks[dup]
                picks[dup] = (f"{label} (also the biggest forecast miss)", h, note)

    if model is None:
        model = pdp.ds.load_model()

    out = []
    for label, ent, extra in picks:
        img_path = ent["path"]
        if not img_path.exists():
            continue
        frame, visible = pdp.render_detection_frame(img_path, model)
        if frame is None:
            continue
        banner_h = 44
        h, w = frame.shape[:2]
        canvas = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
        canvas[:h] = frame
        stamp = ent["shot"].strftime("%-I:%M %p")
        where = ("" if ent["shot"] == ent["hour"]
                 else f" (between-hours set, {ent['hour'].strftime('%-I:%M %p')} hour)")
        caption = (f"{label}  |  {stamp}{where}  |  {visible} in this frame "
                   f"(hour counted {ent['count']:.0f}){extra}")
        # Shrink to fit rather than run off the edge. The caption grew variable
        # in length once a frame could carry two roles plus the forecast miss,
        # and at a fixed 0.9 the longest version was silently clipped -- losing
        # exactly the part worth reading.
        scale, thick = 0.9, 2
        while scale > 0.45:
            (tw, _th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            if tw <= w - 20:
                break
            scale -= 0.05
            thick = 2 if scale > 0.6 else 1
        cv2.putText(canvas, caption, (10, h + 31), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (235, 235, 235), thick, cv2.LINE_AA)
        slug = label.lower().split()[0]
        out_path = OUT_DIR / f"frame_{target_date.isoformat()}_{slug}.png"
        cv2.imwrite(str(out_path), canvas)
        out.append((label, out_path, visible, stamp))
    return out


def missing_predictor_note(target_date):
    """Names the predictor columns that are empty for a date, if any.

    Turns "cannot reconstruct" into something actionable: the reason is almost
    always that an upstream fetch failed for that day, and the columns say which.
    """
    if not FEATURES_CSV.exists():
        return ""
    df = pd.read_csv(FEATURES_CSV, float_precision="round_trip")
    day = df[df["date"] == target_date.isoformat()]
    if day.empty:
        return f"There are no rows at all in the training table for {target_date}."
    empty = [c for c in day.columns if day[c].isna().all()]
    if not empty:
        return ""
    return (f"Every value is missing for these predictors on {target_date}: "
            f"{', '.join(empty)}. Rows missing any predictor are dropped before "
            f"fitting, so this day currently cannot be forecast or trained on. "
            f"The usual cause is a failed forecast fetch during that day's run - "
            f"check the pipeline log for 403s.")


Y_TOP_MIN = 10   # the forecast-vs-actual count axis never tops out below this


def build_chart(target_date, forecast_rows, actuals, recorded_at, out_path, tide=None, subs=None):
    fig, ax = plt.subplots(figsize=(13, 6.2), facecolor=pdp.BG_COLOR)
    ax.set_facecolor(pdp.AXES_BG)

    if forecast_rows:
        fh = [r["hour"] for r in forecast_rows]
        ax.fill_between(fh, [r["lower"] for r in forecast_rows],
                        [r["upper"] for r in forecast_rows],
                        color=pdp.AQUA, alpha=0.22, linewidth=0,
                        label=f"Forecast {forecast_rows[0]['band_label']} range")
        ax.plot(fh, [r["point"] for r in forecast_rows], color=pdp.AQUA,
                linewidth=2.5, label="Forecast")

    if actuals:
        # Coral, not lime: lime is the tide line on the right-hand axis, and two
        # lime lines on one chart is exactly the confusion this chart exists to
        # avoid — the whole point is reading crowd against tide.
        # One point per hour at the hourly clip's time. With between-hours sets
        # it is the hour's three-look count (see hour_counts).
        label = ("Actual detected (3 looks per hour: max when most are 6+, else median of all frames)"
                 if subs else "Actual detected")
        ax.plot([a[0] for a in actuals], [a[1] for a in actuals], color=pdp.CORAL,
                linewidth=2.2, marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=0.8, label=label, zorder=5)

    if tide:
        # Second axis on the right, matching the daily chart's convention so the
        # two read the same way. Tide is the strongest single predictor in the
        # model, so a crowd peak sitting on a low tide is the first thing to
        # look for when the forecast misses a busy hour.
        ax2 = ax.twinx()
        ax2.set_facecolor(pdp.AXES_BG)
        ax2.plot([t[0] for t in tide], [t[1] for t in tide], color=pdp.LIME,
                 linestyle="--", linewidth=2, zorder=2, label="Tide (ft)")
        ax2.set_ylabel("Tide (ft)", color=pdp.LIME)
        ax2.tick_params(axis="y", colors=pdp.LIME)
        for spine in ax2.spines.values():
            spine.set_color(pdp.GRID_COLOR)

    fig.suptitle(f"Forecast vs. actual — {target_date.strftime('%A, %B %d, %Y')}",
                 color=pdp.TEXT_COLOR)
    # Never let the count axis top out below Y_TOP_MIN (Joel, 2026-12-30): on
    # a near-empty day autoscaling stretched 0-2 surfers to fill the chart.
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, Y_TOP_MIN))
    ax.set_xlabel("Time", color=pdp.TEXT_COLOR)
    ax.set_ylabel("Surfer count", color=pdp.TEXT_COLOR)
    ax.tick_params(axis="both", colors=pdp.TEXT_COLOR)
    ax.grid(alpha=0.25, color=pdp.GRID_COLOR)
    for spine in ax.spines.values():
        spine.set_color(pdp.GRID_COLOR)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%-I %p"))

    handles, labels = ax.get_legend_handles_labels()
    if tide:
        h2, l2 = ax2.get_legend_handles_labels()
        handles += h2
        labels += l2
    # Below the plot, above the footer, like the forecast and week charts
    # (2026-11-21; it sat above the plot before). Never on the plot, so it
    # cannot cover the tide line or the counts.
    legend = ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                       ncol=2, facecolor=pdp.AXES_BG, edgecolor=pdp.GRID_COLOR)
    for text in legend.get_texts():
        text.set_color(pdp.TEXT_COLOR)

    if not forecast_rows:
        provenance = ("No forecast available for this day — actual counts only "
                      "(see the email body for why)")
    elif recorded_at:
        provenance = f"Forecast recorded {recorded_at}"
    else:
        provenance = ("Forecast RECONSTRUCTED after the fact (no record existed for this "
                      "date) — refit on rows before this day, so not the original forecast")
    footer = fig.text(0.5, 0.01, provenance, fontsize=8, ha="center", va="bottom", color=pdp.MUTED_TEXT)

    legend.set_visible(False)            # laid out by stack_legend_and_footer, not tight_layout
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    legend.set_visible(True)
    pdp.stack_legend_and_footer(fig, ax, legend, footer)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def summarize(forecast_rows, actuals):
    """Per-hour comparison text, matching each actual to its nearest forecast hour."""
    if not actuals:
        return "No counted hours for this day.", None
    if not forecast_rows:
        lines = [f"  {when.strftime('%-I:%M %p'):>9}   actual {count:>5.0f}"
                 for when, count in actuals]
        return "\n".join(lines), None
    by_hour = {r["hour"].hour: r for r in forecast_rows}
    lines, errs, inside = [], [], 0
    for when, count in actuals:
        f = by_hour.get(when.hour)
        if f is None:
            lines.append(f"  {when.strftime('%-I:%M %p'):>9}   actual {count:>5.0f}   (no forecast for this hour)")
            continue
        err = f["point"] - count
        errs.append(err)
        pos = range_position(count, f["lower"], f["upper"])
        inside += int(pos == "in")
        lines.append(f"  {when.strftime('%-I:%M %p'):>9}   actual {count:>5.0f}   "
                     f"forecast {f['point']:>5.1f}   range {f['lower']:.0f}-{f['upper']:.0f}   "
                     f"{pos} range")
    stats = None
    if errs:
        stats = dict(mae=float(np.mean(np.abs(errs))), bias=float(np.mean(errs)),
                     inside=inside, n=len(errs))
    return "\n".join(lines), stats


# Where a counted hour fell against its forecast band (Joel, 2026-11-24: the
# table said only "in range" / "outside"). Word and symbol carry the meaning;
# the colour reinforces it, blue below and orange above so the pair stays
# apart for colour-blind readers.
RANGE_MARKS = {
    "below": ("&#9660; below range", "#1565c0"),
    "in": ("&#10003; in range", "#2e7d32"),
    "above": ("&#9650; above range", "#e65100"),
}


def range_position(count, lower, upper):
    """'below', 'in' or 'above' the forecast band."""
    if count < lower:
        return "below"
    if count > upper:
        return "above"
    return "in"


def hourly_table_html(forecast_rows, actuals, subs=None, looks=None, tide=None):
    """The hour-by-hour comparison as a real HTML table.

    The plain-text version of this is column-aligned with spaces, which only
    survives in a monospace font -- and Gmail renders text/plain proportionally,
    so it arrives as a jumble. This is the same content as a table the client
    will actually lay out. Styles are inline because email clients strip <style>
    blocks, and the palette is the aqua/lime pair used by the project's charts.
    """
    if not actuals:
        return "<p>No counted hours for this day.</p>"

    head = ("<tr>"
            + "".join(f'<th style="padding:6px 10px;text-align:{a};border-bottom:2px solid #444;'
                      f'font-family:system-ui,sans-serif;font-size:13px;">{h}</th>'
                      for h, a in [("Hour", "left"), ("Tide (ft)", "right"),
                                   ("Counted", "right"), ("Forecast", "right"),
                                   (f"{forecast_rows[0]['band_label']} range"
                                    if forecast_rows else "range", "right"),
                                   ("", "left")]
                      + ([("Looks (hourly, +18, +36 min)", "left")] if subs else []))
            + "</tr>")

    by_hour = {r["hour"].hour: r for r in forecast_rows} if forecast_rows else {}
    # The tide at the start of the clip's hour, the same hourly Surfline tide
    # the forecast used (tide_by_hour).
    tide_at = {t.hour: ft for t, ft in (tide or [])}
    looks = looks or []
    rows = []
    for i, (when, count) in enumerate(actuals):
        sub_cell = ""
        if subs:
            sub_txt = ", ".join(f"{c:g}" for c in looks[i]) or "&ndash;"
            sub_cell = (f'<td style="padding:5px 10px;border-bottom:1px solid #e8e8e8;'
                        f'font-family:system-ui,sans-serif;font-size:13px;color:#666;'
                        f'background:{"#fafafa" if i % 2 else "#ffffff"};">{sub_txt}</td>')
        bg = "#fafafa" if i % 2 else "#ffffff"
        cell = (f'padding:5px 10px;border-bottom:1px solid #e8e8e8;'
                f'font-family:system-ui,sans-serif;font-size:13px;background:{bg};')
        tide_ft = tide_at.get(when.hour)
        tide_cell = (f'<td style="{cell}text-align:right;color:#666;">'
                     f'{"&ndash;" if tide_ft is None else f"{tide_ft:.1f}"}</td>')
        f = by_hour.get(when.hour)
        if f is None:
            rows.append(f'<tr><td style="{cell}">{when.strftime("%-I:%M %p")}</td>{tide_cell}'
                        f'<td style="{cell}text-align:right;"><b>{count:.0f}</b></td>'
                        f'<td style="{cell}text-align:right;color:#999;" colspan="3">no forecast for this hour</td>'
                        f'{sub_cell}</tr>')
            continue
        text, colour = RANGE_MARKS[range_position(count, f["lower"], f["upper"])]
        mark = f'<span style="color:{colour};">{text}</span>'
        rows.append(
            f'<tr><td style="{cell}">{when.strftime("%-I:%M %p")}</td>{tide_cell}'
            f'<td style="{cell}text-align:right;"><b>{count:.0f}</b></td>'
            f'<td style="{cell}text-align:right;">{f["point"]:.1f}</td>'
            f'<td style="{cell}text-align:right;color:#666;">{f["lower"]:.0f}&ndash;{f["upper"]:.0f}</td>'
            f'<td style="{cell}font-size:12px;">{mark}</td>{sub_cell}</tr>')

    return ('<table cellspacing="0" cellpadding="0" '
            'style="border-collapse:collapse;margin:4px 0 2px 0;">'
            + head + "".join(rows) + "</table>")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", help="YYYY-MM-DD (default: most recent counted day)")
    p.add_argument("--no-send", action="store_true", help="build the chart, do not email")
    p.add_argument("--allow-reconstruct", action="store_true", default=True,
                   help="refit if no recorded forecast exists (default on)")
    p.add_argument("--attach", action="append", default=[],
                   help="extra file to attach; repeatable")
    return p.parse_args()


def report_day(counted_day, now=None, last_light=None):
    """The day the evening report covers (2026-12-30, F61). Normally the most
    recent counted day. If that is today and today's last light has not yet
    passed (a daytime catch-up run), today is incomplete, so report the day
    before instead; tonight's run reports today in full."""
    from datetime import timedelta
    now = now or datetime.now()
    if counted_day is None or counted_day != now.date():
        return counted_day
    if last_light is None:
        import pytz
        import get_clips as gc
        _first, last_light = gc.get_light_window(counted_day, pytz.timezone(gc.LOCATION["timezone"]))
    ll = last_light.replace(tzinfo=None) if getattr(last_light, "tzinfo", None) else last_light
    return counted_day if now >= ll else counted_day - timedelta(days=1)


def main():
    args = parse_args()
    target_date = (datetime.strptime(args.date, "%Y-%m-%d").date() if args.date
                   else report_day(most_recent_counted_day()))
    if target_date is None:
        print("No counted days found — nothing to report.")
        return 0
    print(f"Reporting on {target_date}")

    actuals = actual_counts(target_date)
    subs = subhourly_counts(target_date)
    print(f"  {len(actuals)} counted hours, {len(subs)} sub-hourly sets")
    # From here on, each hour's actual is its three-look count, so the chart,
    # the table and the day's accuracy numbers all read the same value.
    # forecast_log.csv (and the README's accuracy) still score the hourly clip.
    combined = hour_counts(actuals, subs, frame_counts(target_date))
    actuals = [(w, c) for w, c, _l in combined]
    looks = [l for _w, _c, l in combined]

    recorded = load_recorded_forecast(target_date)
    forecast_note = ""
    if recorded:
        forecast_rows, made_at = recorded
        print(f"  Using the recorded forecast (made {made_at})")
    elif args.allow_reconstruct:
        print("  No recorded forecast for this date — reconstructing from rows before it.")
        try:
            forecast_rows, made_at = reconstruct_forecast(target_date)
        except RuntimeError as e:
            # A missing forecast must not cost the whole report. The counts, the
            # tide and the detector frames are all still worth sending, and the
            # usual cause is an upstream predictor gap that says something in
            # itself — a Surfline endpoint 403 nulls the weather and energy
            # columns for the day, which drops those rows before any model sees
            # them.
            print(f"  Cannot reconstruct a forecast: {e}")
            forecast_rows, made_at = [], None
            forecast_note = (f"No forecast is shown for this day. {e}\n"
                             f"{missing_predictor_note(target_date)}")
    else:
        print("  No recorded forecast and reconstruction disabled — nothing to send.")
        return 1

    tide = tide_by_hour(target_date)
    out_path = OUT_DIR / f"forecast_vs_actual_{target_date.isoformat()}.png"
    build_chart(target_date, forecast_rows, actuals, made_at, out_path, tide=tide, subs=subs)
    print(f"  Chart: {out_path}  (tide points: {len(tide)})")

    # A stable, git-tracked copy for the README's accuracy section, mirroring the
    # latest.png / latest_week.png convention used by plot_daily_prediction.py.
    # The dated file stays the per-day record and remains gitignored; this one is
    # the single published image, overwritten nightly so the README never goes
    # stale. Named so it does not match the forecast_vs_actual_*.png ignore rule.
    latest_path = PUBLISHED_DIR / "latest_forecast_vs_actual.png"
    shutil.copyfile(out_path, latest_path)
    print(f"  Published copy: {latest_path}")

    frames = extreme_frames(target_date, forecast_rows=forecast_rows)
    for label, fpath, count, stamp in frames:
        print(f"  {label}: {stamp}, {count} detected -> {fpath.name}")

    table, stats = summarize(forecast_rows, actuals)
    provenance = forecast_note if forecast_note else (f"Forecast recorded {made_at}." if made_at else
                  "NOTE: no forecast was recorded for this date, so the forecast shown was "
                  "reconstructed afterwards by refitting on data from before this day. It is "
                  "a re-enactment, not the original forecast. Days from here on will use the "
                  "real recorded forecast.")
    headline = (f"Average miss {stats['mae']:.1f} surfers, bias {stats['bias']:+.1f} "
                f"({'over' if stats['bias'] > 0 else 'under'}-forecast), "
                f"{stats['inside']} of {stats['n']} hours inside the "
                f"{forecast_rows[0]['band_label']} range."
                if stats else
                (f"{len(actuals)} hours counted, {int(max(a[1] for a in actuals))} at the busiest. "
                 f"No forecast comparison available for this day." if actuals
                 else "No counted hours to report."))

    if frames:
        frame_lines = "\n".join(
            f"  {label}: {stamp}, {count} boxes in the frame shown  ({fpath.name})"
            for label, fpath, count, stamp in frames)
        if not any(label == "Empty hour" for label, _p, _c, _s in frames):
            frame_lines += "\n  (No empty hour today — every counted hour had at least one surfer.)"
    else:
        frame_lines = "  (No frames available for this day.)"

    tide_note = ""
    if tide and actuals:
        peak_hour = max(actuals, key=lambda a: a[1])[0].hour
        tide_at_peak = dict((t[0].hour, t[1]) for t in tide).get(peak_hour)
        lowest = min(tide, key=lambda t: t[1])
        if tide_at_peak is not None:
            tide_note = (f"\nTide: the day's busiest hour ({peak_hour}:00) sat at "
                         f"{tide_at_peak:.2f} ft; the day's low was {lowest[1]:.2f} ft at "
                         f"{lowest[0].hour}:00.\n")

    # Quiet unless the forecast band needs attention. See band_health_note.
    band_note = band_health_note()

    # Quiet unless Surfline's Cloudflare check refused requests during tonight's
    # run (surfline_request_log.py; Joel asked to hear about every block).
    block_note = cloudflare_note()
    skip_note = skipped_run_note()
    rejected = rejected_frames(target_date)
    rejected_note = rejected_frames_text(rejected)

    look = []
    if (PUBLISHED_DIR / "latest.png").exists():
        look.append("tomorrow's hourly forecast")
    if (PUBLISHED_DIR / "latest_week.png").exists():
        look.append("the week ahead")
    lookahead_note = ("\nAlso attached, looking forward rather than back: "
                      + " and ".join(look) + ".\n") if look else ""
    # Official NWS warnings for the day the newest forecast covers (2026-11-14).
    newest_fc = sorted(pdp.FORECASTS_DIR.glob("forecast_20*.csv"))
    nws_note = ""
    if newest_fc:
        fc_day = datetime.strptime(newest_fc[-1].stem.split("_")[1], "%Y-%m-%d").date()
        flag = nws.flag_text(fc_day)
        if flag:
            nws_note = f"Tomorrow ({fc_day.strftime('%a %b %d')}): {flag}."
            lookahead_note = f"\n{nws_note}\n" + lookahead_note

    body = (f"Surf crowd forecast vs. actual for {target_date.strftime('%A, %B %d, %Y')}\n\n"
            f"{headline}\n"
            + (f"\n{skip_note}\n" if skip_note else "")
            + (f"\n{band_note}" if band_note else "")
            + (f"\n{block_note}\n" if block_note else "")
            + f"{tide_note}\n"
            f"Hour by hour:\n{table}\n\n"
            + (f"{rejected_note}\n\n" if rejected_note else "")
            + f"Detector frames attached, at the three points where counting is hardest\n"
            f"to trust:\n{frame_lines}\n\n"
            f"{provenance}\n\n"
            f"Chart attached, with tide on the right-hand axis. Counts come from the\n"
            f"detector, not a human, so they carry its own error (about 1 surfer per\n"
            f"frame on held-out images).\n"
            f"{lookahead_note}")

    # Tomorrow's hourly forecast and the week grid, both generated by step 9 of
    # the same pipeline run a few minutes before this report. Attached so the
    # evening mail carries what is coming as well as how yesterday went.
    lookahead = [q for q in (PUBLISHED_DIR / "latest.png", PUBLISHED_DIR / "latest_week.png") if q.exists()]

    html_body = (
        f'<div style="font-family:system-ui,sans-serif;font-size:14px;color:#222;max-width:640px;">'
        f'<h2 style="font-size:17px;margin:0 0 4px 0;">Surf crowd forecast vs. actual</h2>'
        f'<div style="color:#666;font-size:13px;margin-bottom:14px;">'
        f'{target_date.strftime("%A, %B %d, %Y")}</div>'
        f'<p style="margin:0 0 14px 0;"><b>{headline}</b></p>'
        + (f'<p style="margin:0 0 14px 0;padding:10px 12px;background:#fdf3e3;'
           f'border-left:3px solid #d08a1d;color:#5a4209;font-size:13px;">'
           f'{skip_note}</p>' if skip_note else "")
        + (f'<p style="margin:0 0 14px 0;padding:10px 12px;background:#fdf3e3;'
           f'border-left:3px solid #d08a1d;color:#5a4209;font-size:13px;">'
           f'{band_note.strip()}</p>' if band_note else "")
        + (f'<p style="margin:0 0 14px 0;padding:10px 12px;background:#fdecea;'
           f'border-left:3px solid #c62828;color:#5a1a14;font-size:13px;">'
           f'{block_note}</p>' if block_note else "")
        + (f'<p style="margin:0 0 14px 0;padding:10px 12px;background:#fdecea;'
           f'border-left:3px solid #c62828;color:#5a1a14;font-size:13px;">'
           f'<b>{nws_note}</b></p>' if nws_note else "")
        + (f'<p style="margin:0 0 14px 0;color:#444;">{tide_note.strip()}</p>' if tide_note else "")
        + f'<h3 style="font-size:14px;margin:18px 0 6px 0;">Hour by hour</h3>'
        + hourly_table_html(forecast_rows, actuals, subs, looks, tide)
        + (f'<p style="margin:6px 0 0 0;color:#666;font-size:12px;">Counted: each hour has '
           f'three looks, the hourly clip and two more about 18 and 36 min later, each counted '
           f'as the median of its frames under 6, otherwise the highest frame. The hour is the '
           f'highest look when most looks are 6 or more, otherwise the median of every frame '
           f'count in the three clips (27 frames). The accuracy '
           f'numbers above use this count; not yet checked against hand counts.</p>' if subs else "")
        + (f'<h3 style="font-size:14px;margin:18px 0 6px 0;">Frames the gate rejected</h3>'
           f'<p style="margin:0 0 6px 0;color:#444;font-size:13px;">Not counted; listed so they '
           f'can be found and reviewed.</p>'
           + '<ul style="margin:0;padding-left:20px;color:#444;font-size:13px;">'
           + "".join(f'<li>{t} &nbsp;<code>{f}</code> &mdash; {GATE_REASONS.get(why, why)}</li>'
                     for t, f, why in rejected)
           + '</ul>' if rejected else "")
        + f'<h3 style="font-size:14px;margin:20px 0 6px 0;">Attached</h3>'
        + '<ul style="margin:0;padding-left:20px;color:#444;font-size:13px;">'
        + f'<li>Forecast vs. actual chart for {target_date.strftime("%b %d")}, tide on the right axis</li>'
        + ("<li>Tomorrow's hourly forecast (<code>latest.png</code>)</li>"
           if (PUBLISHED_DIR / "latest.png").exists() else "")
        + ("<li>The week ahead, hour by day (<code>latest_week.png</code>)</li>"
           if (PUBLISHED_DIR / "latest_week.png").exists() else "")
        + "".join(f'<li>{label}: {stamp}, {count} boxes shown</li>'
                  for label, _fp, count, stamp in frames)
        + '</ul>'
        + f'<p style="margin:16px 0 0 0;color:#666;font-size:12px;">{provenance}<br>'
        f'Counts come from the detector, not a human, so they carry its own error '
        f'(about 1 surfer per frame on held-out images).</p></div>')

    # Rebuild the combined forecast-vs-actual log while today's counts are fresh.
    # Kept non-fatal: the log is a derived view, and losing it must never cost
    # the report itself.
    try:
        import build_forecast_log  # noqa: PLC0415
        build_forecast_log.build()
    except Exception as e:
        print(f"  WARNING: could not rebuild the forecast log ({type(e).__name__}: {e})")

    if args.no_send:
        print("\n--no-send, so here is the email that would go out:\n")
        print(body)
        return 0

    send_email(f"Surf forecast vs. actual — {target_date.strftime('%b %d, %Y')}",
               body, html=html_body,
               attachments=[out_path] + lookahead + [f[1] for f in frames] + args.attach)
    print("  Email sent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
