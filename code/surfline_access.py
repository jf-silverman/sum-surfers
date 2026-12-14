"""
surfline_access.py
------------------
Why Surfline refused a request, and a probe that waits out a block before the
forecast steps run (pipeline step 5a, added 2026-12-14).

Why: on 2026-12-13 the very first request of the night, to the `sunlight`
forecast endpoint, came back 403, before any clip had been fetched, while the
camera endpoint on the same host answered all 48 clip requests. Steps 5 and 9
then retried each forecast endpoint for minutes at a time and would have run
past midnight for nothing. A hand-run probe at 00:35 found the block gone and
the rerun worked. The log could not say what kind of 403 it was
(`cf-mitigated` was empty and no body was kept), and the right response
depends on that:

    reason               what it is                         what to do
    ok                   200                                carry on
    auth                 401: token expired                 stop; replace the token
    cloudflare_challenge 403/503 with Cloudflare's challenge wait and re-probe
    cloudflare_block     403 with Cloudflare's block page    wait and re-probe
    blocked_unknown      403 HTML with no Cloudflare marker  wait and re-probe
    api_forbidden        403 JSON from Surfline's API        do not retry; report
    rate_limited         429                                 wait Retry-After, re-probe
    not_found            404                                 do not retry
    server_error         5xx                                 wait and re-probe
    network              no response                         wait and re-probe

Usage (the pipeline runs the second before steps 5 and 9):
    python code/surfline_access.py --probe
    python code/surfline_access.py --wait --max-wait-min 240 --interval-min 30

Exit codes: 0 forecasts open, 3 token refused, 4 still blocked when the wait
ran out, 5 refused for a reason waiting will not fix (api_forbidden, not_found,
other).
"""

import argparse
import random
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROBE_URL = "https://services.surfline.com/kbyg/spots/forecasts/tides"
PROBE_PARAMS = {"spotId": "5842041f4e65fad6a770880b", "days": 1}
WAIT_REASONS = {"cloudflare_challenge", "cloudflare_block", "blocked_unknown",
                "rate_limited", "server_error", "network"}
EXIT_OPEN, EXIT_AUTH, EXIT_BLOCKED, EXIT_REFUSED = 0, 3, 4, 5

_CHALLENGE = ("just a moment", "cf-chl", "challenge-platform", "cf_chl_opt", "checking your browser")
_BLOCK = ("attention required", "sorry, you have been blocked", "error code: 1020",
          "error code: 1015", "access denied", "cf-error-details")


def classify(response):
    """The reason a response was (or was not) refused; None means no response."""
    if response is None:
        return "network"
    code = getattr(response, "status_code", None)
    if code is not None and 200 <= code < 300:
        return "ok"
    headers = {k.lower(): v for k, v in (getattr(response, "headers", {}) or {}).items()}
    ctype = headers.get("content-type", "").lower()
    try:
        body = (response.text or "")[:4000].lower()
    except Exception:  # noqa: BLE001 -- a body that cannot be read is no reason
        body = ""
    if code == 401:
        return "auth"
    if code == 404:
        return "not_found"
    if code == 429:
        return "rate_limited"
    if code in (403, 503) and (headers.get("cf-mitigated", "").lower() == "challenge"
                               or any(m in body for m in _CHALLENGE)):
        return "cloudflare_challenge"
    if code == 403 and any(m in body for m in _BLOCK):
        return "cloudflare_block"
    if code == 403 and "json" in ctype:
        return "api_forbidden"
    if code == 403:
        return "blocked_unknown"
    if code is not None and code >= 500:
        return "server_error"
    return "other"


def retry_after_sec(response, default):
    try:
        return max(1.0, float(response.headers.get("Retry-After")))
    except (AttributeError, TypeError, ValueError):
        return default


def probe(get=None):
    """One request to a forecast endpoint, logged. Returns (reason, response)."""
    import get_surf_predictors as sp
    import surfline_request_log as srl
    get = get or requests.get
    try:
        r = get(PROBE_URL, params=PROBE_PARAMS, headers=sp.REQUEST_HEADERS, timeout=30)
    except requests.exceptions.RequestException:
        r = None
    srl.record("probe", PROBE_URL, r, 1)
    return classify(r), r


# What a refusal blocks decides how long to wait (2026-12-14). On 12-13 the
# conditions endpoints refused everything while the camera endpoint answered
# every clip, so the two are probed and waited for separately. Clips stay on
# Surfline for five days, so a clip block is waited out briefly and then left
# to tomorrow's run; the conditions forecasts are forward-only (a missed night
# is lost), so they are waited out longer.
TARGET_OF_KIND = {"clip_json": "clips", "clip_mp4": "clips",
                  "forecast": "conditions", "forecast_historical": "conditions",
                  "discussion": "conditions", "probe": "conditions"}
MAX_WAIT_MIN = {"clips": 60, "conditions": 240}


def target_of(kind):
    return TARGET_OF_KIND.get(kind, "other")


def wait_for_forecasts(max_wait_min=240, interval_min=30, probe_fn=None, sleep=None, now=None):
    """Probe until the forecast endpoints answer or the wait runs out. Returns
    an exit code (see the module docstring)."""
    return wait_until_open(probe_fn or probe, max_wait_min, interval_min, sleep, now, what="Surfline forecasts")


def wait_until_open(probe_fn, max_wait_min, interval_min=30, sleep=None, now=None, what="Surfline"):
    """Call probe_fn() -> (reason, response) until it returns "ok" or the wait
    runs out; wait only for reasons worth waiting for. Returns an exit code.
    sleep/now are looked up at call time, so tests can patch time.sleep."""
    sleep = sleep or time.sleep
    now = now or time.time
    start = now()
    tries = 0
    while True:
        reason, r = probe_fn()
        tries += 1
        if reason == "ok":
            if tries > 1:
                print(f"{what} open again after {(now() - start) / 60:.0f} min.")
            return EXIT_OPEN
        if reason == "auth":
            print("Surfline refused the token (401).")
            return EXIT_AUTH
        if reason not in WAIT_REASONS:
            print(f"{what}: refused ({reason}); waiting will not fix it.")
            return EXIT_REFUSED
        wait = interval_min * 60 * random.uniform(0.85, 1.15)
        if reason == "rate_limited":
            wait = retry_after_sec(r, wait)
        if now() - start + wait > max_wait_min * 60:
            print(f"{what} still refused ({reason}) after {(now() - start) / 60:.0f} min; giving up.")
            return EXIT_BLOCKED
        print(f"{what} refused ({reason}); re-probing in {wait / 60:.0f} min.")
        sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="one probe; print the reason")
    ap.add_argument("--wait", action="store_true", help="re-probe until open or the wait runs out")
    ap.add_argument("--max-wait-min", type=float, default=240)
    ap.add_argument("--interval-min", type=float, default=30)
    args = ap.parse_args()
    if args.wait:
        sys.exit(wait_for_forecasts(args.max_wait_min, args.interval_min))
    reason, _ = probe()
    print(reason)
    sys.exit(EXIT_OPEN if reason == "ok" else EXIT_BLOCKED)


if __name__ == "__main__":
    main()
