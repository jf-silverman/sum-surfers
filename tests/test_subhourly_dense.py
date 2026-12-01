"""Between-hours clips (2026-12-01): dense frames for the tracker, December
clips kept, and the tracked_count column."""

import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import detect_subhourly as dsub  # noqa: E402
import get_subhourly_frames as gsf  # noqa: E402


def test_dense_names_match_what_the_counter_reads():
    start = datetime(2026, 12, 5, 13, 26)
    names = gsf.dense_names(start)
    assert names[0] == "sub2026-12-05_13-26_d05.jpg" and names[3].endswith("_d25.jpg") and len(names) == 7
    assert [p.name for p in [dsub.CROPS / "2026-12-05" / n for n in names]] == names
    assert gsf.DENSE_TIMES_SEC == dsub.DENSE_TIMES_SEC


def test_dense_frames_only_from_december():
    assert gsf.wants_dense(datetime(2026, 12, 1, 7, 0)) and not gsf.wants_dense(datetime(2026, 11, 30, 16, 0))


def test_clips_kept_in_december_only_and_only_with_free_space():
    assert gsf.keep_clip(datetime(2026, 12, 1, 8, 0), free_gb=30)
    assert gsf.keep_clip(datetime(2026, 12, 31, 16, 0), free_gb=30)
    assert not gsf.keep_clip(datetime(2027, 1, 1, 8, 0), free_gb=30)     # stops after December
    assert not gsf.keep_clip(datetime(2026, 11, 30, 8, 0), free_gb=30)
    assert not gsf.keep_clip(datetime(2026, 12, 10, 8, 0), free_gb=5)    # disk nearly full


def test_cut_frames_writes_the_dense_times(tmp_path, monkeypatch):
    monkeypatch.setattr(gsf, "ROI_X", 0); monkeypatch.setattr(gsf, "ROI_Y", 0)
    monkeypatch.setattr(gsf, "ROI_W", 16); monkeypatch.setattr(gsf, "ROI_H", 16)
    clip = tmp_path / "c.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    for i in range(60):
        vw.write(np.full((32, 32, 3), i * 4, np.uint8))
    vw.release()
    names = gsf.dense_names(datetime(2026, 12, 5, 13, 26))
    gsf.cut_frames(clip, tmp_path, names, gsf.DENSE_TIMES_SEC)
    assert all((tmp_path / n).exists() for n in names)


def test_old_counts_file_gains_a_blank_tracked_column(tmp_path):
    p = tmp_path / "subhourly_counts.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(dsub.OLD_HEADER); w.writerow(["2026-11-30", "07:38", True, "ok", 10] + [1] * 13)
    dsub.migrate_header(p)
    rows = list(csv.reader(open(p)))
    assert rows[0] == dsub.HEADER and rows[1][-1] == "" and len(rows[1]) == len(dsub.HEADER)
    assert (tmp_path / "subhourly_counts.csv.bak-2026-12-01").exists()
    dsub.migrate_header(p)                       # idempotent
    assert list(csv.reader(open(p)))[0] == dsub.HEADER
