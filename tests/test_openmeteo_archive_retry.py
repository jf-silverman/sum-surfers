"""backfill_openmeteo_weather.fetch_archive retries (2026-12-01, F56): the
archive server answered once with an empty body, failing step 6 outright."""

import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import backfill_openmeteo_weather as bow  # noqa: E402


class Resp:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        if self.body is None:
            raise requests.exceptions.JSONDecodeError("Expecting value", "", 0)
        return self.body


def test_an_empty_answer_is_retried(monkeypatch):
    answers = iter([Resp(None), Resp({"hourly": {"time": ["2026-12-01T07:00"]}})])
    monkeypatch.setattr(bow.requests, "get", lambda *a, **k: next(answers))
    monkeypatch.setattr(bow.time, "sleep", lambda s: None)
    assert bow.fetch_archive("2026-12-01", "2026-12-01") == {"time": ["2026-12-01T07:00"]}


def test_gives_up_after_the_retries(monkeypatch):
    calls = []
    monkeypatch.setattr(bow.requests, "get", lambda *a, **k: calls.append(1) or Resp(None))
    monkeypatch.setattr(bow.time, "sleep", lambda s: None)
    with pytest.raises(ValueError):
        bow.fetch_archive("2026-12-01", "2026-12-01")
    assert len(calls) == len(bow.RETRY_WAITS_SEC) + 1
