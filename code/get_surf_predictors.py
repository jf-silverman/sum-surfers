"""
get_surf_predictors.py
-----------------------
Pulls weather, condition rating, tide, swell/wave, wind, wave energy, and
consistency predictors for Jack's from Surfline's public forecast API and
appends a row to data/predictor_vars/surfline_predictors.csv for each predictions.csv row
that doesn't have one yet (matched by filename, restricted to the same
recent-days window detect_surfers.py uses so a fresh machine doesn't try to
backfill history).

Endpoints used (no accesstoken required for forward-looking data — omitting
it avoids a 403 on `rating` that occurs when a token IS passed):
  https://services.surfline.com/kbyg/spots/forecasts/{weather,rating,tides,
                                                      surf,swells,wind,
                                                      energy,consistency}
  (the live list is ENDPOINT_PATHS below — all eight verified anonymous on
  2026-09-26, 7 days forward, 168 hourly rows each. This block previously
  listed a `wave` endpoint, which 404s; the real pair is `surf` + `swells`.)

These only return forward-looking data (today onward) for anonymous
requests. Historical dates ARE available from the same endpoints via a
`start=YYYY-MM-DD` parameter, but require an `x-auth-accesstoken` header
from a logged-in, premium Surfline session — see
code/backfill_historical_predictors.py, which shares the extraction logic
in this file (build_predictor_map / merge_into_by_hour / CSV_HEADER).

build_predictor_map() also merges in real_temperature_f/real_humidity_pct/
real_cloud_cover_pct/real_weather_code/real_pressure_mb from Open-Meteo's
live forecast API (api.open-meteo.com/v1/forecast — forward-looking,
distinct from the archive API backfill_openmeteo_weather.py uses for
historical rows) under the same field names the trained model expects.
Added 2026-08-28 to fix a real bug: predict_surf_count.py's live prediction
path only ever pulled Surfline data, so these model features (trained on,
and real_humidity_pct in particular a validated fog proxy — see
docs/PROJECT_HISTORY.md) were silently NaN on every live prediction. Non-fatal
if this fetch fails — predictions just fall back to the previous NaN
behavior for these fields, same as any other missing predictor.

Usage:
    python code/get_surf_predictors.py
"""

import csv
import os
import sys
import json
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from get_clips import LOCATION as CAMERA_LOCATION  # noqa: E402
import surfline_request_log as srl  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDS_CSV = PROJECT_ROOT / "data" / "predictions" / "predictions.csv"
OUT_CSV = PROJECT_ROOT / "data" / "predictor_vars" / "surfline_predictors.csv"

SPOT_ID = "5842041f4e65fad6a770880b"  # Jack's

REQUEST_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.surfline.com",
    "Referer": "https://www.surfline.com/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/26.5 Safari/605.1.15"
    ),
}

DAYS = 2  # today + 1, covers utcOffset edge cases around midnight

# How far ahead these endpoints will actually serve an anonymous request.
# Measured 2026-09-23, one request per endpoint per value (no token, the same
# REQUEST_HEADERS below):
#
#   days=17  weather/rating/tides/surf/swells/wind/energy -> HTTP 400
#            {"message":"Parameters out of bounds"}; `consistency` alone
#            returned 200 with a full 408 hourly rows (17 x 24).
#   days=8   all eight endpoints -> HTTP 200, 192 hourly rows each
#            (224 tide samples, ~28 per day at finer-than-hourly spacing),
#            every model feature populated for all 8 days — no thinning, no
#            nulls, tide included.
#
# So the horizon is a per-endpoint cap on `days`, not a per-field one: within
# the cap, day 8 is as complete as day 1. Tide is astronomically predictable
# and does run further (it is on the 17-day-capable side in spirit), but
# `tides` refuses days=17 like the rest, so the cap is the API's, not
# physics'. The exact ceiling is somewhere in 9..16 and was not bisected —
# each probe is a request against endpoints that have been returning
# intermittent Cloudflare 403s, and 8 is all the forecast needs.
#
# FORECAST_MAX_DAYS is therefore "verified to work", not "the maximum".
FORECAST_MAX_DAYS = 8

# Endpoints fetched, and the key each response's payload is nested under
# (data[<path>]) — same for every endpoint observed so far.
#
# `wave` was removed by Surfline (verified 2026-09-08: a plain nginx 404 on
# every parameter variant, while the other six endpoints return 200) and
# silently nulled the primary_swell_* columns from 2026-09-03 on. It supplied
# two different things, so it takes two endpoints to replace it:
#   - `surf`   -> surf_min_ft / surf_max_ft (row["surf"]["min"/"max"])
#   - `swells` -> primary_swell_* (row["swells"], see merge_into_by_hour)
# Both are hourly, same as the old `wave`. See docs/known_bugs.md.
ENDPOINT_PATHS = ["weather", "rating", "tides", "surf", "swells", "wind", "energy", "consistency"]

# Same "recent" scope logic as detect_surfers.py, so a fresh machine doesn't
# try to walk the entire crop history looking for matches.
DETECT_RECENT_DAYS = int(os.environ.get("DETECT_RECENT_DAYS", "7"))

CSV_HEADER = [
    "date", "time_local", "filename",
    "temperature_f", "weather_condition", "pressure_mb",
    "rating_key", "rating_value",
    "tide_ft",
    "surf_min_ft", "surf_max_ft",
    "primary_swell_height_ft", "primary_swell_period_s", "primary_swell_direction_deg",
    "wind_speed_mph", "wind_direction_deg", "wind_direction_type", "wind_gust_mph",
    "energy_offshore_kj", "energy_nearshore_kj",
    "consistency_wave_count",
]


# Backoff for a Cloudflare 403, which is a different animal from a network
# blip: the existing 2/4/6-second schedule below retried three times inside six
# seconds on 2026-09-22 and was refused every time, costing that day's weather
# and energy columns permanently (these endpoints are forward-looking only, so
# no later run can refill them — see B20). A bot check does not clear in
# seconds, so 403 gets its own far longer, jittered schedule. Jitter matters:
# identical retry timing across runs is itself a bot signal.
FORBIDDEN_BACKOFF_SEC = (20, 60, 150)

# One pause for the whole run, not one per endpoint (2026-12-31). On 12-30
# Cloudflare flickered on and off and each of the eight endpoints ran its own
# 20/60/150 s ladder: 29 challenged requests in 15 minutes. Now a challenge on
# any endpoint moves ONE shared ladder up a step (it never steps back down this
# run), and once the ladder is used up every remaining endpoint gives up at
# once instead of retrying, so a flickering night costs about a handful of
# refused requests (the ladder's steps plus at most one per endpoint).
SHARED_CHALLENGE_LADDER_SEC = (20, 60, 150, 300, 600)
_challenge = {"step": 0, "exhausted": False}


def reset_challenge_ladder():
    """For callers (and tests) that run several independent fetch sequences."""
    _challenge["step"], _challenge["exhausted"] = 0, False

# Spacing between the eight endpoint calls. They used to go out back to back,
# which is a burst of eight requests in a couple of seconds, twice a night —
# a retry schedule measured in minutes does not excuse a request pattern
# measured in milliseconds. Jittered so runs are not identically timed.
ENDPOINT_SPACING_SEC = 2.0
ENDPOINT_SPACING_JITTER_SEC = 1.0

# The same eight responses were fetched twice per pipeline run about a minute
# apart: once to match predictors to existing crops (step 5), once for the
# chart's forward-looking hours (step 9). The second fetch is not redundant in
# content — the CSV holds only hours that already have a crop, so the chart
# genuinely needs live forecast values — but it is redundant in *requests*.
# A short-lived response cache removes it. The TTL is well under the rate at
# which these forecasts change.
FORECAST_CACHE_PATH = PROJECT_ROOT / "data" / "predictor_vars" / ".forecast_response_cache.json"
FORECAST_CACHE_TTL_MIN = 90


def fetch(path, params, headers=None, retries=3):
    """
    GET one forecast endpoint. `params` should already include spotId and
    days (and start/intervalHours/etc. as needed by the caller) — kept
    generic here so both the live (forward-looking) and historical
    (start=date) callers can share it.
    """
    headers = headers or REQUEST_HEADERS
    last_exc = None
    forbidden_attempt = 0
    attempt = 0
    while attempt < retries:
        try:
            url = f"https://services.surfline.com/kbyg/spots/forecasts/{path}"
            try:
                r = requests.get(url, params=params, headers=headers, timeout=20)
            except requests.exceptions.RequestException:
                srl.record("forecast", url, None, attempt=attempt + forbidden_attempt + 1)
                raise
            srl.record("forecast", url, r, attempt=attempt + forbidden_attempt + 1)
            r.raise_for_status()
            return r.json()["data"][path]
        except requests.exceptions.RequestException as e:
            # Broad exception type deliberately -- was `HTTPError` (only a bad
            # HTTP response, e.g. 404/500), which meant these retries never
            # actually fired for a real connectivity failure (DNS down, no
            # network, timeout): requests.get() itself raises ConnectionError
            # or Timeout, sibling exceptions HTTPError doesn't catch, so the
            # very first attempt would propagate immediately with 0 of the
            # intended `retries` actually attempted. See docs/PROJECT_HISTORY.md's
            # 2026-09-03 entry (same root-cause bug as build_predictor_map()'s
            # except clause, found the same day).
            last_exc = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            # Only a bot check is worth the long wait (2026-12-14): a 403 from
            # Surfline's API itself (JSON) is refused the same way every time.
            import surfline_access
            reason = surfline_access.classify(getattr(e, "response", None))
            if status == 403 and reason == "api_forbidden":
                raise
            if status == 403:
                # A bot check: wait on the run's shared ladder (see
                # SHARED_CHALLENGE_LADDER_SEC). Does not consume a regular
                # retry: a refused bot check and a flaky connection are
                # different failures and should not share a budget.
                if _challenge["exhausted"] or _challenge["step"] >= len(SHARED_CHALLENGE_LADDER_SEC):
                    _challenge["exhausted"] = True
                    print(f"  {path}: 403 (bot check); the run's wait is used up, giving up.")
                    raise
                delay = SHARED_CHALLENGE_LADDER_SEC[_challenge["step"]] * random.uniform(0.75, 1.25)
                _challenge["step"] += 1
                forbidden_attempt += 1
                print(f"  {path}: 403 (bot check). Waiting {delay:.0f}s (shared step "
                      f"{_challenge['step']} of {len(SHARED_CHALLENGE_LADDER_SEC)})...")
                time.sleep(delay)
                continue
            attempt += 1
            if attempt < retries:
                time.sleep(2 * attempt)
    raise last_exc


def local_hour_key(timestamp, utc_offset):
    dt = datetime.fromtimestamp(timestamp, tz=timezone.utc).replace(tzinfo=None) + timedelta(hours=utc_offset)
    return dt.replace(minute=0, second=0, microsecond=0)


def primary_swell(swells):
    """
    Picks the swell train actually driving the surf, from one hour's list.

    The `swells` endpoint returns 6 slots per hour, each a distinct swell
    *train* with its own height/period/direction plus `impact`, `power` and
    `spectralPower`. Unused slots are all-zero. Two traps, both measured
    rather than assumed (2026-09-09, see docs/known_bugs.md):

    1. NOT slot 0. The slots are not size- or importance-ordered. On the
       live endpoint slot 0 is frequently an empty all-zero partition
       (nonzero in only 11/48 hours); on the historical endpoint it is
       always populated but is usually a *minor* train (differed from the
       largest by height in 62/72 hours, e.g. 0.72ft where the real
       primary was 3.43ft).

    2. NOT the tallest, either. Height alone ignores whether a swell can
       even reach this spot: `impact` measures how much of a train
       actually arrives given its angle and local shadowing. Over a real
       72-hour sample the tallest train was the most powerful in only
       35/72 hours (49%) — the disagreements are stark and systematic,
       e.g. a 5.17ft 10s train at impact 0.128 losing to a 2.96ft **18s**
       train at impact 0.498. Long-period swell from an open angle drives
       the surf; a taller short-period train from a blocked direction does
       not. Selecting by height would systematically favour exactly the
       trains that matter least.

    So: order by `power` (Surfline's own per-train energy delivered),
    falling back to height only if no train reports usable power.
    """
    real = [s for s in (swells or []) if isinstance(s, dict) and (s.get("height") or 0) > 0]
    if not real:
        return {}
    if any((s.get("power") or 0) > 0 for s in real):
        return max(real, key=lambda s: s.get("power") or 0)
    return max(real, key=lambda s: s.get("height") or 0)


def merge_into_by_hour(by_hour, weather=None, rating=None, tides=None, wave=None,
                        surf=None, swells=None, wind=None, energy=None,
                        consistency=None):
    """
    Pure merge step (no network calls) — folds raw per-endpoint response
    lists into a {local_hour_datetime: {field: value}} dict. Shared by the
    live (forward-looking) and historical backfill scripts so the field
    extraction logic only lives in one place.

    `wave` is the retired endpoint (see ENDPOINT_PATHS); its handling is
    kept so any already-saved response still merges identically, but live
    runs now pass `surf` + `swells` instead.
    """
    for w in weather or []:
        key = local_hour_key(w["timestamp"], w["utcOffset"])
        by_hour.setdefault(key, {})
        by_hour[key]["temperature_f"] = round(w["temperature"], 1)
        by_hour[key]["weather_condition"] = w["condition"]
        by_hour[key]["pressure_mb"] = w["pressure"]

    for r in rating or []:
        key = local_hour_key(r["timestamp"], r["utcOffset"])
        by_hour.setdefault(key, {})
        by_hour[key]["rating_key"] = r["rating"]["key"]
        by_hour[key]["rating_value"] = r["rating"]["value"]

    # Retired `wave` endpoint: size-ordered swells, so slot 0 was the primary.
    for w in wave or []:
        key = local_hour_key(w["timestamp"], w["utcOffset"])
        by_hour.setdefault(key, {})
        by_hour[key]["surf_min_ft"] = w["surf"]["min"]
        by_hour[key]["surf_max_ft"] = w["surf"]["max"]
        wave_swells = w.get("swells") or []
        primary = wave_swells[0] if wave_swells else {}
        by_hour[key]["primary_swell_height_ft"] = round(primary.get("height", 0), 2)
        by_hour[key]["primary_swell_period_s"] = primary.get("period", 0)
        by_hour[key]["primary_swell_direction_deg"] = round(primary.get("direction", 0), 1)

    for s in surf or []:
        key = local_hour_key(s["timestamp"], s["utcOffset"])
        by_hour.setdefault(key, {})
        by_hour[key]["surf_min_ft"] = s["surf"]["min"]
        by_hour[key]["surf_max_ft"] = s["surf"]["max"]

    for s in swells or []:
        key = local_hour_key(s["timestamp"], s["utcOffset"])
        by_hour.setdefault(key, {})
        primary = primary_swell(s.get("swells"))
        by_hour[key]["primary_swell_height_ft"] = round(primary.get("height") or 0, 2)
        by_hour[key]["primary_swell_period_s"] = primary.get("period") or 0
        by_hour[key]["primary_swell_direction_deg"] = round(primary.get("direction") or 0, 1)

    # Tides can be finer-grained than hourly. Each reading goes to the bucket of
    # the hour it falls in (local_hour_key floors to the hour), and setdefault
    # keeps the first one, so an hour holds its on-the-hour tide. A bucket is
    # started if no weather/wave/rating entry exists for that hour, which
    # shouldn't normally happen.
    for t in tides or []:
        key = local_hour_key(t["timestamp"], t["utcOffset"])
        by_hour.setdefault(key, {})
        by_hour[key].setdefault("tide_ft", t["height"])

    for w in wind or []:
        key = local_hour_key(w["timestamp"], w["utcOffset"])
        by_hour.setdefault(key, {})
        by_hour[key]["wind_speed_mph"] = round(w.get("speed", 0), 2)
        by_hour[key]["wind_direction_deg"] = round(w.get("direction", 0), 1)
        by_hour[key]["wind_direction_type"] = w.get("directionType", "")
        by_hour[key]["wind_gust_mph"] = round(w.get("gust", 0), 2)

    for e in energy or []:
        key = local_hour_key(e["timestamp"], e["utcOffset"])
        by_hour.setdefault(key, {})
        by_hour[key]["energy_offshore_kj"] = round(e.get("offshore", 0), 1)
        by_hour[key]["energy_nearshore_kj"] = round(e.get("nearshore", 0), 1)

    for c in consistency or []:
        try:
            key = local_hour_key(c["timestamp"], c["utcOffset"])
            by_hour.setdefault(key, {})
            by_hour[key]["consistency_wave_count"] = round(c["consistency"]["waveCount"], 2)
        except (KeyError, TypeError) as e:
            print(f"  WARNING: unexpected consistency record shape, skipping: {e}")

    return by_hour


def fetch_openmeteo_forecast(days=DAYS):
    """Live (forward-looking) Open-Meteo forecast fetch — same fields
    backfill_openmeteo_weather.py pulls from the archive API for historical
    rows, so the live predictor dict and the training data use identical
    field names/semantics. No auth needed. Raises on HTTP failure; caller
    decides how to handle that (see build_predictor_map)."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": CAMERA_LOCATION["latitude"], "longitude": CAMERA_LOCATION["longitude"],
        "hourly": "temperature_2m,relative_humidity_2m,cloud_cover,weather_code,surface_pressure",
        "timezone": CAMERA_LOCATION["timezone"],
        "forecast_days": days,
    }
    last_exc = None
    for attempt, wait in enumerate(OPENMETEO_RETRY_WAITS_SEC + [None]):
        try:
            r = requests.get(url, params=params, timeout=OPENMETEO_TIMEOUT_SEC)
            r.raise_for_status()
            hourly = r.json()["hourly"]
            save_openmeteo_forecast(hourly)
            return hourly
        except (requests.exceptions.RequestException, KeyError, ValueError) as e:
            last_exc = e
            if wait is not None:
                time.sleep(wait)
    # The forecast server can be unreachable for days while the archive server
    # answers (2026-11-12 to 11-14, three nightly runs in a row). Rather than
    # drop four inputs, fall back to the newest saved Open-Meteo forecast, which
    # covers 8 days ahead: same source and fields, a few days stale.
    cached = load_openmeteo_forecast()
    if cached is not None:
        hourly, age_h = cached
        print(f"  NOTE: Open-Meteo forecast unreachable ({type(last_exc).__name__}); using the "
              f"saved forecast from {age_h:.0f} h ago for the real_* fields.")
        return hourly
    raise last_exc


OPENMETEO_TIMEOUT_SEC = 30
OPENMETEO_RETRY_WAITS_SEC = [10, 30]          # two retries after the first try
OPENMETEO_CACHE_PATH = PROJECT_ROOT / "data" / "predictor_vars" / ".openmeteo_forecast_cache.json"
OPENMETEO_CACHE_MAX_AGE_H = 120               # an 8-day forecast still covers tomorrow at 5 days old


def save_openmeteo_forecast(hourly, path=None):
    try:
        p = Path(path) if path else OPENMETEO_CACHE_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"fetched_at": datetime.now().isoformat(timespec="seconds"),
                                 "hourly": hourly}))
    except OSError as e:
        print(f"  WARNING: could not save the Open-Meteo forecast ({e})")


def load_openmeteo_forecast(path=None, max_age_h=None):
    """(hourly, age in hours) of the newest saved Open-Meteo forecast, or None."""
    p = Path(path) if path else OPENMETEO_CACHE_PATH
    try:
        blob = json.loads(p.read_text())
        age_h = (datetime.now() - datetime.fromisoformat(blob["fetched_at"])).total_seconds() / 3600
    except (OSError, ValueError, KeyError):
        return None
    if age_h > (max_age_h if max_age_h is not None else OPENMETEO_CACHE_MAX_AGE_H):
        return None
    return blob["hourly"], age_h


def merge_openmeteo_forecast(by_hour, hourly):
    """Folds an Open-Meteo forecast response (as returned by
    fetch_openmeteo_forecast) into the same {local_hour_datetime: {field:
    value}} dict build_predictor_map() builds from Surfline data. Open-Meteo
    already returns local wall-clock time strings when `timezone` is passed,
    so no UTC-offset math is needed here (unlike local_hour_key(), which
    exists because Surfline's timestamps are raw UTC epoch seconds)."""
    for i, t in enumerate(hourly["time"]):
        key = datetime.fromisoformat(t)
        by_hour.setdefault(key, {})
        temp_c = hourly["temperature_2m"][i]
        by_hour[key]["real_temperature_f"] = round(temp_c * 9 / 5 + 32, 1) if temp_c is not None else None
        by_hour[key]["real_humidity_pct"] = hourly["relative_humidity_2m"][i]
        by_hour[key]["real_cloud_cover_pct"] = hourly["cloud_cover"][i]
        by_hour[key]["real_weather_code"] = hourly["weather_code"][i]
        by_hour[key]["real_pressure_mb"] = hourly["surface_pressure"][i]
    return by_hour


def cached_age_min():
    """Age of the forecast response cache in minutes, or None if there is none."""
    if not FORECAST_CACHE_PATH.exists():
        return None
    age = time.time() - FORECAST_CACHE_PATH.stat().st_mtime
    return age / 60.0


def load_cached_responses(days):
    """Cached Surfline responses if they are fresh enough and cover `days`.

    Returns None when there is no usable cache, so the caller fetches. A cache
    for MORE days than asked for is still usable — the extra days are simply
    ignored downstream — but one for fewer is not.
    """
    age = cached_age_min()
    if age is None or age > FORECAST_CACHE_TTL_MIN:
        return None
    try:
        blob = json.loads(FORECAST_CACHE_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if blob.get("days", 0) < days or blob.get("spot_id") != SPOT_ID:
        return None
    responses = blob.get("responses")
    if not isinstance(responses, dict) or not responses:
        return None
    # A cache with ANY failed endpoint is worse than refetching: it would pin a
    # bad run's gaps in place for the whole TTL, and the forecast's retries
    # (daily_chart.sh) would replay them instead of asking again. Tightened
    # from "all failed" on 2026-10-30, when a cache with 6 of 8 endpoints
    # empty was reused.
    if not all(responses.get(path) for path in ENDPOINT_PATHS):
        return None
    return responses


def save_cached_responses(responses, days):
    try:
        FORECAST_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        FORECAST_CACHE_PATH.write_text(json.dumps(
            {"fetched_at": datetime.now().isoformat(timespec="seconds"),
             "days": days, "spot_id": SPOT_ID, "responses": responses}))
    except OSError as e:
        print(f"  WARNING: could not write the forecast cache ({e})")


def fetch_endpoint_responses(days):
    """The eight Surfline forecast endpoints, paced rather than in a burst."""
    responses = {}
    for i, path in enumerate(ENDPOINT_PATHS):
        if i:
            time.sleep(ENDPOINT_SPACING_SEC + random.uniform(0, ENDPOINT_SPACING_JITTER_SEC))
        params = {"spotId": SPOT_ID, "days": str(days), "intervalHours": "1"}
        try:
            responses[path] = fetch(path, params)
        except requests.exceptions.RequestException as e:
            # Broad exception type deliberately -- catches HTTPError (bad response)
            # AND ConnectionError/Timeout/etc. (network down, DNS failure, ...).
            # A narrower except HTTPError here let a real DNS-resolution failure
            # (machine offline at cron time) propagate uncaught through main() and
            # crash the whole daily_chart.sh run before it ever reached its git
            # commit/push step. See docs/PROJECT_HISTORY.md's 2026-09-03 entry.
            print(f"  WARNING: {path} fetch failed ({e}), continuing without it")
            responses[path] = []
    return responses


# Endpoints that came back empty on the latest build_predictor_map() call, so a
# caller can refuse to publish a forecast built without them.
LAST_MISSING_ENDPOINTS = []


def build_predictor_map(days=DAYS, use_cache=True):
    """Live (forward-looking) fetch of `days` days starting today — no auth
    token needed/used.

    `days` is capped at FORECAST_MAX_DAYS: past that the endpoints return
    HTTP 400 "Parameters out of bounds" and the run would come back with
    nothing at all rather than a shorter forecast. Clamping turns an
    unsupported horizon into a shorter one, which the caller can see (the
    hours simply aren't in the returned map) instead of an empty chart.

    Responses are cached for FORECAST_CACHE_TTL_MIN minutes. One pipeline run
    calls this twice, about a minute apart — once to match predictors to
    existing crops, once for the chart's forward hours — and those were eight
    identical requests each time.
    """
    if days > FORECAST_MAX_DAYS:
        print(f"  NOTE: days={days} exceeds the verified anonymous horizon "
              f"({FORECAST_MAX_DAYS}); requesting {FORECAST_MAX_DAYS} instead.")
        days = FORECAST_MAX_DAYS

    responses = load_cached_responses(days) if use_cache else None
    if responses is not None:
        print(f"  Reusing forecast responses fetched {cached_age_min():.0f} min ago "
              f"(0 requests).")
    else:
        responses = fetch_endpoint_responses(days)
        if all(responses.get(path) for path in ENDPOINT_PATHS):
            save_cached_responses(responses, days)

    global LAST_MISSING_ENDPOINTS
    LAST_MISSING_ENDPOINTS = [path for path in ENDPOINT_PATHS if not responses.get(path)]
    by_hour = merge_into_by_hour({}, **responses)

    try:
        # Open-Meteo serves the same 8-day window happily (verified
        # 2026-09-23: forecast_days=8 -> 192 hourly rows, no nulls in any of
        # the five real_* fields), so it is asked for the same horizon
        # rather than being left at 2 and silently NaN-ing days 3-8.
        openmeteo_hourly = fetch_openmeteo_forecast(days=days)
        by_hour = merge_openmeteo_forecast(by_hour, openmeteo_hourly)
    except requests.exceptions.RequestException as e:
        print(f"  WARNING: Open-Meteo forecast fetch failed ({e}), continuing without real_* fields")

    return by_hour

def load_rows(csv_path):
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def in_recent_scope(date_str):
    row_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    cutoff = (datetime.now() - timedelta(days=max(DETECT_RECENT_DAYS - 1, 0))).date()
    return row_date >= cutoff


def row_from_predictors(date_str, time_local, filename, predictors):
    return {
        "date": date_str, "time_local": time_local, "filename": filename,
        **{field: predictors.get(field, "") for field in CSV_HEADER if field not in ("date", "time_local", "filename")},
    }


def append_row(csv_path, row):
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    preds = load_rows(PREDS_CSV)
    existing = load_rows(OUT_CSV)
    done_filenames = {r["filename"] for r in existing}

    candidates = [r for r in preds if in_recent_scope(r["date"]) and r["filename"] not in done_filenames]
    if not candidates:
        print("No new predictions.csv rows need predictors.")
        return

    print(f"Fetching Jack's forecast data (days={DAYS})...")
    by_hour = build_predictor_map()

    written = 0
    for r in candidates:
        target = datetime.strptime(f"{r['date']} {r['time_local']}", "%Y-%m-%d %H:%M")
        hour_key = target.replace(minute=0, second=0, microsecond=0)
        predictors = by_hour.get(hour_key)
        if predictors is None:
            continue  # outside the fetched forecast window

        append_row(OUT_CSV, row_from_predictors(r["date"], r["time_local"], r["filename"], predictors))
        written += 1

    print(f"Wrote {written} row(s) to {OUT_CSV} ({len(candidates) - written} had no matching forecast hour).")


if __name__ == "__main__":
    main()
