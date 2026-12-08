"""Expired Surfline token (2026-12-05, known_bugs F58): on 11-30 step 1 hit a
401 on every clip, kept asking (14 refused requests) and still reported
success, so the failure email named only step 2b."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
import pytz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import get_clips as gc  # noqa: E402

SCRIPT = (Path(__file__).resolve().parent.parent / "code" / "local_pipeline.sh").read_text()


def test_step1_stops_at_the_first_401_and_exits_3(tmp_path, monkeypatch):
    tz = pytz.timezone(gc.LOCATION["timezone"])
    calls = []
    monkeypatch.setattr(gc, "OUT_DIR", tmp_path)
    monkeypatch.setattr(gc, "resolve_clip_duration", lambda: 6)
    monkeypatch.setattr(gc, "get_light_window",
                        lambda d, z: (tz.localize(datetime(d.year, d.month, d.day, 7)),
                                      tz.localize(datetime(d.year, d.month, d.day, 17))))
    monkeypatch.setattr(gc, "send_auth_failure_email", lambda n: None)
    monkeypatch.setattr(gc.time_mod, "sleep", lambda s: None)

    def refuse(*a, **k):
        calls.append(1)
        raise gc.AuthError("HTTP 401 from clip JSON API (SURFLINE_ACCESS_TOKEN expired/invalid)")
    monkeypatch.setattr(gc, "download_clip", refuse)
    with pytest.raises(SystemExit) as e:
        gc.main()
    assert e.value.code == gc.AUTH_EXIT_CODE == 3
    assert len(calls) == 1


def test_the_failure_email_names_the_token():
    block = SCRIPT[SCRIPT.index("FAILED_STEPS=()"):SCRIPT.index("# ── Power and network")]
    src = ("log() { :; }\n" + block + "\nfail3() { return 3; }\nrun_step 'Step 1 (download clips)' fail3\n"
           "printf '%s\\n' \"${FAILED_STEPS[@]}\"\n")
    out = subprocess.run(["bash", "-c", src], capture_output=True, text=True).stdout
    assert "SURFLINE TOKEN EXPIRED" in out and "Replace SURFLINE_ACCESS_TOKEN in .env" in out
