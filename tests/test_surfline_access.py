"""surfline_access (2026-12-14): why Surfline refused, waiting out a block
before the forecast steps, and pinning the forecast to the run's evening.
On 12-13 every forecast endpoint answered 403 from the first request while the
camera endpoint worked; the rerun after midnight dated its forecast 12-15."""

import csv
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import surfline_access as sa  # noqa: E402
import surfline_request_log as srl  # noqa: E402


class R:
    def __init__(self, code, text="", headers=None):
        self.status_code, self.text, self.headers = code, text, headers or {}
        self.url, self.elapsed = sa.PROBE_URL, None

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_classify():
    assert sa.classify(R(200)) == "ok"
    assert sa.classify(None) == "network"
    assert sa.classify(R(401)) == "auth"
    assert sa.classify(R(404)) == "not_found"
    assert sa.classify(R(429)) == "rate_limited"
    assert sa.classify(R(403, "", {"cf-mitigated": "challenge"})) == "cloudflare_challenge"
    assert sa.classify(R(403, "<title>Just a moment...</title>")) == "cloudflare_challenge"
    assert sa.classify(R(403, "<h1>Sorry, you have been blocked</h1>")) == "cloudflare_block"
    assert sa.classify(R(403, '{"message":"Forbidden"}', {"Content-Type": "application/json"})) == "api_forbidden"
    assert sa.classify(R(403, "<html>nope</html>")) == "blocked_unknown"
    assert sa.classify(R(502)) == "server_error"


def run_wait(reasons, max_wait_min=240):
    seq = iter(reasons)
    waits, clock = [], [0.0]

    def sleep(s):
        waits.append(s); clock[0] += s
    rc = sa.wait_for_forecasts(max_wait_min, 30, probe_fn=lambda: (next(seq), R(429, headers={"Retry-After": "120"})),
                               sleep=sleep, now=lambda: clock[0])
    return rc, waits


def test_a_block_is_waited_out_then_open():
    """12-13: blocked from 22:24, open again by 00:35."""
    rc, waits = run_wait(["blocked_unknown", "cloudflare_block", "ok"])
    assert rc == sa.EXIT_OPEN and len(waits) == 2 and all(1500 <= w <= 2100 for w in waits)


def test_gives_up_when_the_wait_runs_out():
    rc, waits = run_wait(["cloudflare_challenge"] * 20, max_wait_min=60)
    assert rc == sa.EXIT_BLOCKED and len(waits) <= 2


def test_no_waiting_for_a_refusal_waiting_cannot_fix():
    for reason, code in (("api_forbidden", sa.EXIT_REFUSED), ("not_found", sa.EXIT_REFUSED), ("auth", sa.EXIT_AUTH)):
        rc, waits = run_wait([reason])
        assert rc == code and waits == []


def test_rate_limit_waits_as_long_as_asked():
    rc, waits = run_wait(["rate_limited", "ok"])
    assert rc == sa.EXIT_OPEN and waits == [120.0]


def test_forecast_date_is_pinned_to_the_run_evening():
    import plot_daily_prediction as pdp
    assert pdp.run_date({"PIPELINE_RUN_DATE": "2026-12-13"}, datetime(2026, 12, 14, 0, 32)) == date(2026, 12, 13)
    assert pdp.run_date({}, datetime(2026, 12, 14, 0, 32)) == date(2026, 12, 14)


def test_pipeline_probes_before_the_forecast_steps():
    s = (Path(__file__).resolve().parent.parent / "code" / "local_pipeline.sh").read_text()
    assert s.index("surfline_access.py --wait") < s.index('"Step 5 (surf predictors)"')
    assert 'export PIPELINE_RUN_DATE=' in s
    for step in ("Step 5 (surf predictors)", "Step 5b (Surfline discussion)", "Step 9 (daily chart)"):
        assert f'[[ "$FORECASTS_OPEN" -eq 1 ]] && run_online_step "{step}"' in s


def test_a_blocked_clip_is_waited_out_then_downloaded(tmp_path, monkeypatch):
    import get_clips as gc
    tries = []

    def download(start, end, out):
        tries.append(1)
        if len(tries) < 3:
            raise gc.ClipBlocked("cloudflare_block", "blocked")
    monkeypatch.setattr(gc, "download_clip", download)
    monkeypatch.setattr(sa.time, "sleep", lambda s: None)
    assert gc.wait_out_clip_block(0, 1, tmp_path / "c.mp4") == sa.EXIT_OPEN and len(tries) == 3


def test_clips_wait_less_than_conditions():
    """Clips stay five days on Surfline; the conditions forecasts are forward-only."""
    assert sa.MAX_WAIT_MIN["clips"] < sa.MAX_WAIT_MIN["conditions"]
    assert sa.target_of("clip_mp4") == "clips" and sa.target_of("forecast") == "conditions"


def test_pipeline_names_a_clip_block():
    s = (Path(__file__).resolve().parent.parent / "code" / "local_pipeline.sh").read_text()
    assert "SURFLINE IS BLOCKING CLIP DOWNLOADS" in s


def test_discussion_retries_a_cloudflare_challenge(monkeypatch, tmp_path):
    """F60: one challenge failed step 5b on 12-26."""
    import fetch_surfline_discussion as fsd
    monkeypatch.setattr(srl, "LOG_CSV", tmp_path / "log.csv")
    answers = iter([R(403, "<title>Just a moment...</title>"), R(200)])
    r = fsd.fetch(get=lambda *a, **k: next(answers), sleep=lambda s: None)
    assert r.status_code == 200


def test_subhourly_does_not_stop_at_one_timeout():
    """F60: a single ReadTimeout stopped step 2b and cost two days of sets."""
    import get_subhourly_frames as gsf
    src = Path(gsf.__file__).read_text()
    assert gsf.MAX_STRAIGHT_NETWORK_FAILS >= 2 and 'e.reason in ("network", "server_error")' in src


def test_discussion_keeps_trying_for_about_half_an_hour(monkeypatch, tmp_path):
    """12-30: three tries within 4 minutes were all challenged."""
    import fetch_surfline_discussion as fsd
    monkeypatch.setattr(srl, "LOG_CSV", tmp_path / "log.csv")
    assert 25 * 60 <= sum(fsd.RETRY_WAITS_SEC) <= 35 * 60
    answers = iter([R(403, "<title>Just a moment...</title>")] * 4 + [R(200)])
    waits = []
    r = fsd.fetch(get=lambda *a, **k: next(answers), sleep=waits.append)
    assert r.status_code == 200 and len(waits) == 4


def test_conditions_share_one_wait_across_endpoints(monkeypatch, tmp_path):
    """12-30: eight endpoints each retried a flickering challenge (29 refusals in
    15 min). Now one shared ladder: refusals <= ladder steps + one per endpoint."""
    import requests
    import get_surf_predictors as sp
    monkeypatch.setattr(srl, "LOG_CSV", tmp_path / "log.csv")
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    sp.reset_challenge_ladder()
    calls = []

    class Challenged(R):
        def raise_for_status(self):
            raise requests.exceptions.HTTPError(response=self)

    def get(url, **k):
        calls.append(url)
        return Challenged(403, "<title>Just a moment...</title>")
    monkeypatch.setattr(sp.requests, "get", get)
    for path in sp.ENDPOINT_PATHS:
        try:
            sp.fetch(path, {"spotId": "x", "days": 1})
        except requests.exceptions.RequestException:
            pass
    assert len(calls) <= len(sp.SHARED_CHALLENGE_LADDER_SEC) + len(sp.ENDPOINT_PATHS)
    sp.reset_challenge_ladder()
