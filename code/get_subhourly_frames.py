"""
Sub-hourly frame sets: two extra one-minute clips per hour, cut into 10
cropped frames each, clip deleted afterwards (added 2026-10-26).

Why. The hour's count comes from one clip near the start of the hour (five
frames one second apart). Counts only decorrelate over about a minute
(PROJECT_HISTORY.md, 2026-10-14), so one clip says little about the rest of
the hour. These sets sample the same hour twice more, about 18 and 36 minutes
after the main clip, to test later whether they improve the hourly estimate.
Nothing downstream reads them yet: the hourly count, the training table and
the forecast are unchanged.

Timing. Main clips are chained about 54 minutes apart on Surfline's 9-minute
schedule (get_clips.py), so their minute drifts through the hour. Placing the
extra clips at fixed offsets from each main clip (SUB_OFFSETS_MIN) splits each
gap into even thirds and never lands on top of a main clip, which fixed clock
minutes would. Surfline serves clips from any start time (checked 2026-10-26:
starts at :19 and :47 returned normally).

Why a minute, not a few seconds. Counts one second apart correlate at about
0.8 and only decorrelate over about a minute, so ten frames spread across a
minute (one every 6 s) sample more of the hour than ten frames in ten seconds.
The download is bigger, but the clip is deleted as soon as the frames are cut.

What is kept. For each extra clip, frames at 3, 9, ..., 57 s are cropped to
the production ROI (get_cropped_frame.py) and saved as
data/j_shore_cam/subhourly_crops/<date>/sub<date>_<HH-MM>_f00.jpg ... _f09.jpg
(JPEG quality 100, like the main crops). The uncropped frame is never written,
and the clip is deleted once all ten crops exist.

Runs over the same five-day window as get_clips.py, after it, so a clip that
fails one night is retried the next. A set whose ten crops already exist is
skipped. Offsets past last light are skipped.

Usage:
    python code/get_subhourly_frames.py            # the full five-day window
    python code/get_subhourly_frames.py --days 1   # today only
"""
from __future__ import annotations

import argparse
import random
import sys
import time as time_mod
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import pytz

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_clips as gc  # noqa: E402
from get_cropped_frame import ROI_H, ROI_W, ROI_X, ROI_Y  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAIN_CLIPS = ROOT / "data" / "not_needed_in_repo" / "surf_clips"
TMP_CLIPS = ROOT / "data" / "not_needed_in_repo" / "subhourly_clips"
CROPS = ROOT / "data" / "j_shore_cam" / "subhourly_crops"
SUB_OFFSETS_MIN = (18, 36)
SUB_CLIP_SEC = 60
FRAME_TIMES_SEC = [3.0 + 6 * i for i in range(10)]  # 3, 9, ..., 57 s
SETTLE_MIN = 5  # don't request a clip that ended less than this long ago

# Dense frames for the frame tracker (added 2026-12-01): seven crops spaced like
# the hourly clip's (0.5-4.5 s), so each between-hours look can be tracked as
# the hourly clip is (track_frames.py; detect_subhourly writes the tracked
# count). The 6-s frames above are too far apart to follow a surfer. Cut for
# sets from DENSE_FROM on; earlier sets' clips are gone.
DENSE_TIMES_SEC = [0.5, 1.0, 1.5, 2.5, 3.5, 4.0, 4.5]
DENSE_FROM = "2026-12-01"

# Keep the whole one-minute clips for December 2026 only (Joel, 2026-12-01): a
# month of reference clips to test denser frame choices on, about 10 GB, kept
# under KEEP_DIR. Outside these dates, or with under MIN_FREE_GB free on the
# disk, the clip is deleted after cutting as before. Decide in January whether
# to move them to the backup drive.
KEEP_CLIPS_FROM, KEEP_CLIPS_UNTIL = "2026-12-01", "2026-12-31"
KEEP_DIR = ROOT / "data" / "not_needed_in_repo" / "subhourly_clips_kept"
MIN_FREE_GB = 15
MAX_STRAIGHT_NETWORK_FAILS = 3   # timeouts in a row before the step gives up (F60)


def crop_names(start_dt):
    stem = f"sub{start_dt.strftime('%Y-%m-%d_%H-%M')}"
    return [f"{stem}_f{i:02d}.jpg" for i in range(len(FRAME_TIMES_SEC))]


def dense_names(start_dt):
    """sub<date>_<HH-MM>_d05.jpg ... _d45.jpg (tenths of a second)."""
    stem = f"sub{start_dt.strftime('%Y-%m-%d_%H-%M')}"
    return [f"{stem}_d{round(t * 10):02d}.jpg" for t in DENSE_TIMES_SEC]


def wants_dense(start_dt):
    return start_dt.strftime("%Y-%m-%d") >= DENSE_FROM


def keep_clip(start_dt, free_gb=None):
    """Whether this set's clip is kept rather than deleted."""
    day = start_dt.strftime("%Y-%m-%d")
    if not (KEEP_CLIPS_FROM <= day <= KEEP_CLIPS_UNTIL):
        return False
    if free_gb is None:
        import shutil
        free_gb = shutil.disk_usage(ROOT).free / 1e9
    return free_gb >= MIN_FREE_GB


def cut_frames(clip, out_dir, names, times=None):
    """One forward pass through the clip, cropping at each target time."""
    times = FRAME_TIMES_SEC if times is None else times
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps:
        raise RuntimeError(f"no FPS for {clip}")
    want = {int(round(t * fps)): n for t, n in zip(times, names)}
    last = max(want)
    i, written = 0, 0
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            crop = frame[ROI_Y:ROI_Y + ROI_H, ROI_X:ROI_X + ROI_W]
            if cv2.imwrite(str(out_dir / want[i]), crop, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                written += 1
        i += 1
    cap.release()
    if written != len(names):
        raise RuntimeError(f"{clip.name}: wrote {written} of {len(names)} frames (clip ended at frame {i})")


def main_clip_times(day_folder, date, tz):
    out = []
    if not day_folder.exists():
        return out
    for sub in sorted(day_folder.iterdir()):
        try:
            hh, mm = map(int, sub.name.split("_"))
        except ValueError:
            continue
        out.append(tz.localize(datetime(date.year, date.month, date.day, hh, mm)))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--days", type=int, default=gc.DAY_LOOKBACK_DAYS,
                   help="days back to cover, today included (default: the clip lookback)")
    args = a.parse_args()
    tz = pytz.timezone(gc.LOCATION["timezone"])
    now = datetime.now(tz)
    done = failed = skipped = kept = 0
    straight = 0   # network/server failures in a row
    for delta in range(min(args.days, gc.DAY_LOOKBACK_DAYS)):
        date = now.date() - timedelta(days=delta)
        _, last_light = gc.get_light_window(date, tz)
        day_crops = CROPS / date.isoformat()
        for main_dt in main_clip_times(MAIN_CLIPS / date.isoformat(), date, tz):
            for off in SUB_OFFSETS_MIN:
                start = main_dt + timedelta(minutes=off)
                if start > last_light or start + timedelta(seconds=SUB_CLIP_SEC, minutes=SETTLE_MIN) > now:
                    continue
                names = crop_names(start)
                dense = dense_names(start) if wants_dense(start) else []
                if all((day_crops / n).exists() for n in names + dense):
                    skipped += 1
                    continue
                day_crops.mkdir(parents=True, exist_ok=True)
                TMP_CLIPS.mkdir(parents=True, exist_ok=True)
                clip = TMP_CLIPS / f"{names[0][:-8]}.mp4"
                try:
                    if not clip.exists():
                        s = int(start.timestamp() * 1000)
                        gc.download_clip(s, s + SUB_CLIP_SEC * 1000, clip)
                        time_mod.sleep(max(gc.REQUEST_BASE_DELAY_SEC
                                           + random.uniform(0.0, gc.REQUEST_JITTER_SEC), 0.0))
                    if not all((day_crops / n).exists() for n in names):
                        cut_frames(clip, day_crops, names)
                    if dense:
                        cut_frames(clip, day_crops, dense, DENSE_TIMES_SEC)
                    if keep_clip(start):
                        dest = KEEP_DIR / start.strftime("%Y-%m-%d") / clip.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        clip.replace(dest)
                        kept += 1
                    else:
                        clip.unlink()
                    done += 1
                    straight = 0
                except gc.AuthError as e:
                    print(f"⚠️ Auth failure, stopping: {e}")
                    sys.exit(gc.AUTH_EXIT_CODE)
                except gc.ClipBlocked as e:
                    clip.unlink(missing_ok=True)
                    # One timeout is not a block (2026-12-26, F60: a single
                    # ReadTimeout stopped the step and cost two days of sets).
                    # Network or server trouble counts as one failed set and the
                    # step goes on; MAX_STRAIGHT_NETWORK_FAILS in a row, or any
                    # bot check or rate limit, stops it.
                    straight = straight + 1 if e.reason in ("network", "server_error") else MAX_STRAIGHT_NETWORK_FAILS
                    if straight >= MAX_STRAIGHT_NETWORK_FAILS:
                        print(f"⚠️ Clip endpoint blocked ({e.reason}), stopping; tomorrow's run fills these in: {e}")
                        sys.exit(gc.BLOCKED_EXIT_CODE)
                    failed += 1
                    print(f"⚠️ {start:%Y-%m-%d %H:%M}: {e.reason}, skipped for now ({straight} in a row): {e}")
                    continue
                except Exception as e:
                    failed += 1
                    print(f"⚠️ {start:%Y-%m-%d %H:%M}: {e}")
                    clip.unlink(missing_ok=True)  # a bad download is retried next run
    print(f"Sub-hourly frame sets: {done} new ({kept} clips kept), {skipped} already done, {failed} failed")


if __name__ == "__main__":
    main()
