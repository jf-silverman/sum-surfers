#!/usr/bin/env bash
# local_pipeline.sh — Runs on your laptop nightly via cron.
#
# What it does:
#   1. Downloads new Surfline clips locally
#   2. Extracts crop frames locally
#   3. Checks local clips storage (emails warning if > CLIPS_DIR_LIMIT_GB)
#   4. Runs YOLOv8 detection locally, appending to data/predictions/predictions.csv
#   5. Pulls Jack's weather/rating/tide/swell predictors from Surfline
#   6. Backfills real observed weather from Open-Meteo's archive
#   7. Rebuilds data/training_features.csv (the model's training table)
#   8. Records success timestamp (data/.last_local_success)
#
# Runs entirely locally — no GCP VM involved (detection runs on CPU either
# way, so there was no benefit to running it in the cloud).
#
# Run this LATE IN THE EVENING, after dusk, and DAILY. Both matter:
# Surfline's forecast endpoints (Step 5) are forward-looking only — they
# serve today and tomorrow, never a past date without a premium token — so a
# clip only gets its predictors if this runs on the same day the clip was
# recorded. On the previous Tue/Thu schedule, everything captured on the
# other five days aged out before Step 5 ever saw it: 206 quality_ok rows
# across 16 dates have no predictors at all and can't be recovered. Running
# after dusk also means the day's clips are all available in one pass.
#
# Cron entry (nightly at 21:00 local time — adjust path as needed):
#   0 21 * * * /Users/YOUR_USERNAME/Documents/DS/sum-surfers/code/local_pipeline.sh \
#       >> /Users/YOUR_USERNAME/Documents/DS/sum-surfers/data/local_pipeline.log 2>&1
#
# First-time setup:
#   chmod +x code/local_pipeline.sh
#   crontab -e   # paste the line above

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# ── PATH augmentation for cron (python3 may not be in default PATH) ──────────
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:$PATH"

# ── Load .env ─────────────────────────────────────────────────────────────────
ENV_FILE="$PROJECT_ROOT/.env"
if [[ ! -f "$ENV_FILE" ]]; then
    echo "ERROR: .env not found at $ENV_FILE" >&2
    exit 1
fi
set -o allexport
# shellcheck disable=SC1090
source "$ENV_FILE"
set +o allexport

# ── Python: prefer .venv if present, otherwise use system python3 ─────────────
if [[ -f "$PROJECT_ROOT/.venv/bin/python3" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python3"
else
    PYTHON="python3"
fi

# ── Logging ───────────────────────────────────────────────────────────────────
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ── Failure tracking ──────────────────────────────────────────────────────────
# Every step runs through run_step, which records a failure and carries on
# rather than aborting under `set -e`. Two reasons: a later step is often still
# worth running (predictors do not depend on detection), and a mid-script abort
# used to leave no notification at all — the run simply stopped. Anything that
# failed is emailed once at the end. Added 2026-09-16, when Joel asked to be
# emailed only on a failed pipeline or on storage passing 5 GB.
FAILED_STEPS=()
run_step() {
    local label="$1"; shift
    # `local rc=$?` would capture local's own status, not the command's — it
    # reported "exit 0" for every real failure. Assign on the failure path.
    local rc=0
    "$@" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        log "WARNING: ${label} failed (exit ${rc}) — continuing."
        if [[ "$rc" -eq 4 && ( "$label" == "Step 1 "* || "$label" == "Step 2b "* ) ]]; then
            # get_clips.BLOCKED_EXIT_CODE: Surfline blocked the clip endpoint (F59).
            FAILED_STEPS+=("${label} (exit 4): SURFLINE IS BLOCKING CLIP DOWNLOADS (waited 60 min). Conditions and the forecast are handled separately; tomorrow's run backfills these clips, which Surfline keeps 5 days.")
        elif [[ "$rc" -eq 3 ]]; then
            # get_clips.AUTH_EXIT_CODE: the Surfline token was refused (F58).
            FAILED_STEPS+=("${label} (exit 3): SURFLINE TOKEN EXPIRED — no clips downloaded. Replace SURFLINE_ACCESS_TOKEN in .env and rerun the pipeline within 5 days; the camera keeps clips that long.")
        else
            FAILED_STEPS+=("${label} (exit ${rc})")
        fi
    fi
    return 0
}

# ── Power and network (added 2026-11-28) ─────────────────────────────────────
# On 11-23, 11-25 and 11-26 the run woke with no internet (the Mac was packed
# in a bag or away from home) and every online step failed with "nodename nor
# servname", the failure email included. Two guards:
#   1. Start only on AC power with the network up. Off power the Mac is most
#      likely packed away, so the run waits, checking every GATE_POLL_SEC, and
#      gives up quietly at GATE_DEADLINE. While the Mac sleeps the wait is
#      paused, so a Mac opened and plugged in later that evening still runs.
#   2. Before each online step, wait up to NETWORK_STEP_WAIT_SEC for the
#      network, so a short Wi-Fi drop mid-run does not fail every later step.
# PIPELINE_SKIP_GATE=1 skips guard 1 (a deliberate manual run on battery).
GATE_POLL_SEC=120
GATE_DEADLINE="23:30"
# Still waiting after this long and the network is up (so it is most likely on
# battery at home): send one reminder email to plug in (Joel, 2026-12-07).
GATE_REMIND_AFTER_SEC=1800
NETWORK_STEP_WAIT_SEC=600
ONLINE_CHECK_URLS=("https://api.weather.gov" "https://services.surfline.com" "https://api.open-meteo.com")

on_ac_power() { pmset -g batt 2>/dev/null | head -1 | grep -q "AC Power"; }

network_up() {
    # Any HTTP answer counts (Surfline's Cloudflare may answer 403); a DNS or
    # connection failure does not.
    local u
    for u in "${ONLINE_CHECK_URLS[@]}"; do
        curl -s -o /dev/null --max-time 10 -I "$u" 2>/dev/null && return 0
    done
    return 1
}

wait_for_network() {
    local waited=0
    until network_up; do
        if (( waited >= NETWORK_STEP_WAIT_SEC )); then
            log "WARNING: still no network after ${NETWORK_STEP_WAIT_SEC}s — running the step anyway."
            return 0
        fi
        (( waited == 0 )) && log "No network — waiting up to ${NETWORK_STEP_WAIT_SEC}s..."
        sleep 30; waited=$((waited + 30))
    done
    (( waited > 0 )) && log "Network back after ${waited}s."
    return 0
}

# run_step for a step that needs the internet.
run_online_step() { wait_for_network; run_step "$@"; }

log "=== Local pipeline starting ==="
# The evening this run belongs to, fixed now, so a run that waits past
# midnight still forecasts the right day (plot_daily_prediction.run_date).
export PIPELINE_RUN_DATE="$(date +%Y-%m-%d)"

if [[ "${PIPELINE_SKIP_GATE:-0}" != "1" ]]; then
    # macOS date first (-j -f), GNU date as the fallback (-d), so the tests also
    # run on GitHub's Linux runner (known_bugs F57).
    gate_deadline=$(date -j -f "%Y-%m-%d %H:%M" "$(date +%Y-%m-%d) ${GATE_DEADLINE}" +%s 2>/dev/null \
                    || date -d "$(date +%Y-%m-%d) ${GATE_DEADLINE}" +%s)
    announced=0
    reminded=0
    gate_start=$(date +%s)
    until on_ac_power && network_up; do
        state="$(on_ac_power && echo 'on AC power' || echo 'on battery'), network $(network_up && echo up || echo down)"
        if (( $(date +%s) >= gate_deadline )); then
            log "=== Skipped: ${state} at the ${GATE_DEADLINE} deadline; the Mac is likely packed away. Clips are kept 5 days on Surfline's side, so tomorrow's run backfills the counts. ==="
            # Read by the next evening email (email_daily_report.skipped_run_note),
            # removed once that email has gone out.
            echo "$(date '+%Y-%m-%d')|${state}" > "$PROJECT_ROOT/data/.last_skipped_run"
            exit 0
        fi
        if (( announced == 0 )); then
            log "Waiting for AC power and network (${state}); checking every $((GATE_POLL_SEC / 60)) min until ${GATE_DEADLINE}."
            announced=1
        fi
        if (( reminded == 0 && $(date +%s) - gate_start >= GATE_REMIND_AFTER_SEC )) && network_up; then
            if "$PYTHON" "$PROJECT_ROOT/code/send_email.py" \
                --subject "sum-surfers: plug in the laptop — tonight's run is waiting ($(date '+%a %b %-d'))" \
                --body "Tonight's run has been waiting since $(date -r "$gate_start" '+%-I:%M %p' 2>/dev/null || date -d "@$gate_start" '+%-I:%M %p') (${state}).
It starts as soon as the laptop is on mains power. If it is still on battery at ${GATE_DEADLINE}, tonight is skipped: the counts are backfilled tomorrow, but tomorrow's forecast is not made."; then
                log "Sent the plug-in reminder (${state})."
            else
                log "WARNING: plug-in reminder email could not be sent."
            fi
            reminded=1
        fi
        sleep "$GATE_POLL_SEC"
    done
    (( announced == 1 )) && log "AC power and network OK — starting."
fi

cd "$PROJECT_ROOT"

# ── Step 1: Download clips ────────────────────────────────────────────────────
log "Step 1/10 — Downloading Surfline clips..."
run_online_step "Step 1 (download clips)" "$PYTHON" code/get_clips.py
log "Step 1 done."

# ── Step 2: Extract crop frames ───────────────────────────────────────────────
log "Step 2/10 — Extracting crop frames..."
run_step "Step 2 (extract crops)" "$PYTHON" code/get_cropped_frame.py
log "Step 2 done."

# ── Step 2b: Sub-hourly frame sets ───────────────────────────────────────────
# Two extra 11 s clips per hour, 18 and 36 min after each main clip, cut to ten
# cropped frames each and then deleted. Collected for a later test of whether
# they improve the hourly estimate; nothing downstream reads them yet, and a
# failure here never affects the hourly count or the forecast.
log "Step 2b — Sub-hourly frame sets..."
run_online_step "Step 2b (sub-hourly frames)" "$PYTHON" code/get_subhourly_frames.py
log "Step 2b done."

# ── Step 3: Check local clips storage ────────────────────────────────────────
# Emails a warning if clips folder exceeds CLIPS_DIR_LIMIT_GB; never fails the pipeline.
log "Step 3/10 — Checking clips storage..."
"$PYTHON" code/manage_clips.py --check || true
# The per-day chart/frame artefacts are gitignored, so they never reach the
# repo, but nothing pruned them either and they accumulate at ~5 MB a night.
# Folded in here rather than as a new step: this IS the storage step, and
# renumbering the other nine would break every log grep that references them.
"$PYTHON" code/prune_charts.py --keep-days 30 || true
log "Step 3 done."

# ── Step 4: Run detection locally ────────────────────────────────────────────
log "Step 4/10 — Running YOLOv8 detection locally..."
run_step "Step 4 (detection)" "$PYTHON" code/detect_surfers.py
log "Step 4 done."

# ── Step 4b: Count the sub-hourly frame sets ─────────────────────────────────
# Counts step 2b's sets into data/predictions/subhourly_counts.csv (median of
# ten frames per set). Read only by the evening email (step 10), which plots
# them between the hourly counts; training and the forecast don't use them.
log "Step 4b — Counting sub-hourly frame sets..."
run_step "Step 4b (sub-hourly counts)" "$PYTHON" code/detect_subhourly.py
log "Step 4b done."

# ── Step 5: Pull Surfline predictors (weather/rating/tide/swell) for Jack's ──
# ── Step 5a: Is Surfline answering forecast requests? ────────────────────────
# Added 2026-12-14. One probe of a forecast endpoint before steps 5, 5b and 9.
# If it is refused by a bot check, rate limit or server trouble, wait and
# re-probe every 30 min (up to 4 h) instead of letting every endpoint retry for
# minutes; for a refusal waiting cannot fix, carry straight on. Exit 4/5 marks
# the forecast steps as skipped, with the reason, in the failure email.
log "Step 5a — Checking Surfline's forecast endpoints..."
FORECASTS_OPEN=1
access_rc=0
"$PYTHON" code/surfline_access.py --wait --max-wait-min 240 --interval-min 30 || access_rc=$?
if [[ "$access_rc" -ne 0 ]]; then
    FORECASTS_OPEN=0
    case "$access_rc" in
        3) why="Surfline refused the token" ;;
        4) why="Surfline's conditions (forecast) endpoints still blocked after 4 h of re-probing; clip downloads are checked separately" ;;
        *) why="Surfline refused the forecast probe for a reason waiting will not fix (see data/logs/surfline_requests.csv, column reason)" ;;
    esac
    log "WARNING: ${why} — skipping steps 5, 5b and 9."
    FAILED_STEPS+=("Steps 5, 5b and 9 skipped: ${why}. Counts are in; tomorrow's forecast was not made.")
fi
log "Step 5a done."

log "Step 5/10 — Pulling Surfline predictors for Jack's..."
[[ "$FORECASTS_OPEN" -eq 1 ]] && run_online_step "Step 5 (surf predictors)" "$PYTHON" code/get_surf_predictors.py
log "Step 5 done."

# ── Step 5b: Surfline's written forecast (headline + discussion) ─────────────
# Added 2026-11-18. Santa Cruz regional forecast text for today and the next
# days into data/predictor_vars/surfline_discussion.csv, no token. No history
# exists, so every night's snapshot is kept. Not a model input yet.
log "Step 5b — Fetching Surfline's forecast discussion..."
[[ "$FORECASTS_OPEN" -eq 1 ]] && run_online_step "Step 5b (Surfline discussion)" "$PYTHON" code/fetch_surfline_discussion.py
log "Step 5b done."

# ── Step 6: Backfill real observed weather (Open-Meteo archive) ──────────────
# Free, no auth, and it refetches the whole date range in one request, so this
# is a full rewrite rather than an append — safe and idempotent to run daily.
# Was manual-only until 2026-09-09, which let openmeteo_weather.csv (and so
# training_features.csv below, and so the daily chart's model) freeze at
# 2026-08-28 while 161 new quality_ok rows piled up unused. Never fail the
# pipeline over it — the detection data above is the irreplaceable part.
log "Step 6/10 — Backfilling real observed weather (Open-Meteo)..."
run_online_step "Step 6 (Open-Meteo backfill)" "$PYTHON" code/backfill_openmeteo_weather.py
log "Step 6 done."

# ── Step 6b: Non-tidal tide residual (NOAA, Monterey) ────────────────────────
# Added 2026-10-30. Feeds tide_resid_dev_prior_ft, the model's Kelvin-wave
# water-level feature. Re-fetches the last 45 days each run because NOAA's
# preliminary data gets revised. If it fails, the forecast carries the last
# stored day forward, the same rule it uses for days 2-7.
log "Step 6b — Fetching the NOAA tide residual..."
run_online_step "Step 6b (tide residual)" "$PYTHON" code/backfill_tide_residual.py
log "Step 6b done."

# ── Step 6c: NWS alerts (High Surf / Wind / Flood warnings) ───────────────────
# Added 2026-11-14. Records official warnings for Jack's land and marine zones
# (public NWS API, no account) into data/predictor_vars/nws_alerts.csv. The
# forecast chart and the email flag tomorrow's warnings; the model does not use
# them yet. Must run before step 9.
log "Step 6c — Fetching NWS alerts..."
run_online_step "Step 6c (NWS alerts)" "$PYTHON" code/fetch_nws_alerts.py
log "Step 6c done."

# ── Step 6d: Forecast rain (Open-Meteo + NWS gridpoint) ─────────────────────
# Added 2026-11-18. Hourly forecast rain amount and chance for Jack's into
# data/predictor_vars/rain_forecast.csv (every night's snapshot), plus the last
# week of Open-Meteo's forecast archive for training rows. Not a model input
# yet: too few rainy counted days (December item 3d).
log "Step 6d — Fetching forecast rain..."
run_online_step "Step 6d (rain forecast)" "$PYTHON" code/fetch_rain_forecast.py
log "Step 6d done."

# ── Step 7: Rebuild the model's training table ───────────────────────────────
# Joins predictions (target) with all predictor sources (features). Also
# manual-only until 2026-09-09 — see Step 6. Rebuilt from scratch each run.
log "Step 7/10 — Rebuilding training features table..."
run_step "Step 7 (training features)" "$PYTHON" code/build_training_features.py
log "Step 7 done."

# ── Step 8: Record success timestamp locally ─────────────────────────────────
LAST_SUCCESS_FILE="$PROJECT_ROOT/data/.last_local_success"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$LAST_SUCCESS_FILE"
log "Step 8/10 — Local success timestamp recorded: $(cat "$LAST_SUCCESS_FILE")"

# ── Step 9: Build the daily prediction chart ─────────────────────────────────
# Chained here rather than run from its own cron entry (moved 2026-09-15). As a
# separate 21:15 job it silently missed nights whenever the Mac slept in the gap
# after this pipeline finished — cron cannot wake a sleeping machine and, unlike
# launchd, never catches up a missed run. Real case: 2026-09-14, pipeline ran at
# 20:30, laptop packed up, no chart at all that night and no log line to show it.
# Running it here puts it inside the same `caffeinate -i` wrapper that is already
# holding the machine awake for this job, and means the chart always trains on
# detections that were written minutes earlier rather than last night's.
# Non-fatal: the chart is regenerable, the clip/detection data above is not.
log "Step 9/10 — Building daily prediction chart..."
[[ "$FORECASTS_OPEN" -eq 1 ]] && run_online_step "Step 9 (daily chart)" bash "$PROJECT_ROOT/code/daily_chart.sh" \
    >> "$PROJECT_ROOT/data/daily_chart.log" 2>&1
log "Step 9 done."

# ── Step 10: Evening forecast-vs-actual email ────────────────────────────────
# Runs last, and deliberately AFTER step 9: step 9 records tomorrow's forecast
# to data/forecasts/, which is what tomorrow evening's email will score. Today's
# email reads the record written on a previous run, so the report always
# compares the day against what was predicted before it happened.
# ── Step 9b: Fill missed nights' forecasts from the last week outlook ────────
# Added 2026-12-26. A day whose night-before run was skipped gets the newest
# advance forecast that covered it (week_<made>.csv), marked with lead_days, so
# the email and the scored record have it. Never overwrites a forecast.
log "Step 9b — Filling missing forecasts from week outlooks..."
run_step "Step 9b (fill missing forecasts)" "$PYTHON" code/fill_missing_forecasts.py
log "Step 9b done."

log "Step 10/10 — Emailing the forecast-vs-actual report..."
run_online_step "Step 10 (evening report)" "$PYTHON" code/email_daily_report.py
log "Step 10 done."
if [[ " ${FAILED_STEPS[*]-} " != *"Step 10"* ]]; then
    rm -f "$PROJECT_ROOT/data/.last_skipped_run"   # reported in tonight's email
fi

# ── Notify only on failure ───────────────────────────────────────────────────
# The only two things worth an email are a failed pipeline and storage over the
# limit (that one is emailed by manage_clips.py in Step 3). A run that worked
# sends nothing, so an email in the inbox always means something needs doing.
if [[ ${#FAILED_STEPS[@]} -gt 0 ]]; then
    log "=== Local pipeline finished with ${#FAILED_STEPS[@]} failed step(s) ==="
    FAILURE_LIST=$(printf '  - %s\n' "${FAILED_STEPS[@]}")
    wait_for_network
    "$PYTHON" code/send_email.py \
        --subject "sum-surfers pipeline: ${#FAILED_STEPS[@]} step(s) failed $(date '+%Y-%m-%d')" \
        --body "The nightly pipeline finished with failures:

${FAILURE_LIST}
Last 25 lines of data/local_pipeline.log:

$(tail -25 "$PROJECT_ROOT/data/local_pipeline.log")" \
        || log "WARNING: failure email could not be sent."
    exit 1
fi

log "=== Local pipeline complete ==="
