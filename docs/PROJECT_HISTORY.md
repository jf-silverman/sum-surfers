# Project History

A chronological record of how this project was built and how the model's
real-world performance has been investigated. See `README.md` for how to
run things and `PROJECT_FILES.md` for what every file is.

## Chronological summary

### Initial build (Aug – Oct 2025)
- Repo started, early one-off test captures pulled manually from the camera
  (`jacks_20250719`, `jacks_20250807-0811`, `jacks_20250810` — later
  archived, see below).
- CVAT used to annotate surfers on those captures; exported as both COCO
  and YOLO-format datasets, tiled to match the eventual 4-tile inference
  split (`data/cvat_out_coco`, `data/cvat_out_yolo_rebuilt`).
- YOLOv8s trained on that data (`2025-10-13`, "YoloV8s model completed.
  with 86 precision & 82 recall" — weights at
  `data/model_out/20251013/train/runs/detect/train13/weights/best.pt`,
  still the production model as of this writing).
- Automated clip-pull, frame-crop, and ROI-crop pipeline added
  (`code/get_clips.py`, `code/get_cropped_frame.py`), backfilling 5 days
  of crops on first run.

### Cloud VM era (May – Jul 2026)
- Pipeline moved to a hybrid design: clip download stayed local, detection
  ran on a GCP VM, with email alerts and VM storage management added.
- Several fixes along the way: VM dependency install index, output
  directory creation on a fresh VM, clip-request pacing/logging, reminder
  logic simplified to "last successful laptop run," email alerts reverted
  to Gmail SMTP App Password after an issue with the original method.
- Browser-like request headers added to the clip API call to get past
  Cloudflare's bot check on `services.surfline.com` — plain requests were
  getting a 403 challenge regardless of token validity. `CLAUDE.md` added
  as a local-only (gitignored) architecture reference for future sessions.

### Drop GCP, fully local (2026-07-24)
- Detection ran on CPU on the VM anyway, so the cloud hop added ~$5/month
  of cost with no benefit. GCP VM and disk deleted; `local_pipeline.sh`
  rewritten as the sole entry point, running clip download → crop
  extraction → clip-storage check → detection → success timestamp, all on
  the laptop via cron (Tue/Thu, offset 3 minutes after another project's
  wake-the-Mac trigger — later moved to Mon-Fri 18:25 wake time, pipeline
  now at 18:28 Tue/Thu).

### Surfline predictors (2026-07-30)
- Investigated Surfline's public forecast API
  (`services.surfline.com/kbyg/spots/forecasts/*`) via Chrome DevTools;
  found working weather, rating, tide, and wave/swell endpoints for Jack's
  (spotId `5842041f4e65fad6a770880b`) — no accesstoken needed (passing one
  actually 403s the `rating` endpoint).
- `code/get_surf_predictors.py` built and wired into `local_pipeline.sh` as
  step 5/6; writes `data/surfline_predictors.csv`, matched to
  `predictions.csv` rows by filename.
- Investigated the site's "Historical" date-picker for backfilling old
  rows — confirmed it renders real historical data, but not through any
  visible `fetch`/`XHR` call (checked by monkey-patching both in the live
  page). No lightweight historical endpoint found. Deferred rather than
  keep digging; backlog left for holidays and local Santa Cruz events as
  future predictors, and for the user to bring back findings if they
  reverse-engineer the historical mechanism themselves.
- A one-off NOAA-based tide backfill script (`code/backfill_tide.py`,
  cosine interpolation between hi/lo predictions) predates this and is now
  superseded by the Surfline tide endpoint for anything going forward;
  kept on disk for reference, not part of the scheduled pipeline.

### Repo cleanup (2026-08-08)
- Archived the pre-pipeline one-off captures (`jacks_20250719`,
  `jacks_20250807-0811`, `jacks_20250810` — crops, frames, and raw clips)
  and two superseded CVAT export zips into `archive/`, mirroring their
  original paths. Kept the unzipped CVAT training data and the model
  weights in place (same commit date as the model itself).
- `PROJECT_FILES.md` added as a reference for what every file/folder is.

### Model performance review (2026-08-20 onward, current)
Prompted by wanting to know whether the model was "still performing as
well as it was at first."

- **50-image manual spot check** (`data/model_review_50/review_counts.csv`):
  50 crops spread across 50 days, annotated with detection boxes, manually
  counted by the reviewer against the model's count. Found MAE 2.74,
  correlation 0.91, model undercounting on average — and a strong,
  quantified fog effect (MAE 7.0 on foggy-but-usable frames vs. 1.45 on
  clean frames).
- **False-positive investigation**: reviewer's notes repeatedly flagged a
  static tree-bough artifact (far-right edge) and a flag/wind-sock artifact
  (bottom-middle) as false positives. Coordinates pinpointed by re-running
  inference on flagged images; validated against the **original CVAT test
  set** (10 held-out images with real annotated ground truth, recovered
  from `archive/` + `cvat_out_yolo_rebuilt/labels/test`) to confirm the
  fix wouldn't remove real detections.
  - Tree-bough zone: tightened to `x=[1268,1280], y=[58,87]` — clean win,
    test-set MAE 1.90 → 1.80, zero real detections lost.
  - Flag zone: geometry alone wasn't enough to separate the flag from real
    surfers sitting in the same spot; combined with a confidence threshold
    (`conf < 0.5`) to avoid masking real (higher-confidence) detections.
  - Both implemented as a post-NMS filter in `code/detect_surfers.py`
    (`TREE_MASK`, `FLAG_MASK`, `filter_false_positive_zones`).
- **Original-test-set vs. recent-eyeball comparison**: on the same
  pipeline/thresholds, test-set MAE=1.90/corr=0.96 vs. spot-check
  MAE=2.74/corr=0.91 — real but modest degradation, consistent undercounting
  bias both times, small sample size caveat noted.
- **Confidence-threshold experiment**: lowering `CONF_THRESH` barely moved
  counts on genuinely foggy (low-detail) images — the model isn't
  generating candidate boxes there at all, so there's nothing to recover.
  But on the **clear** test-set images, lowering to 0.10 nearly halved MAE
  (1.80 → 0.90) with no overshoot — a separate finding from the fog
  question, not yet acted on.
- **Image-quality metrics**: `brightness`, `contrast`, and `lap_var`
  (Laplacian variance — a standard blur/sharpness proxy) computed per
  image. `lap_var < 30` turned out to predict "unreliable count" (fog,
  condensation, or just smooth/low-texture water) with strong precision —
  zero false flags on good images in the 50-image set.
- **Bright-fog batch** (`data/fog_review/bright_fog/`, 50 images, low
  lap_var): reviewer categorized each as good (>80%)/`<80%`/`na`. Confirmed
  `lap_var` separation cleanly. Also flagged the reviewer's contrast idea
  directly: "we should be able to get [more surfers] if we turn up
  contrast but can't do this when there is water texture."
- **Dark/night batch** (`data/fog_review/dark_night/`, 50 images, low
  brightness): generated, **review in progress** as of this writing.
- **Original test-set/model-benchmark comparison, round 2**: re-ran the
  mask + threshold work against the CVAT test set repeatedly throughout to
  keep validating each change against real ground truth rather than only
  the eyeballed batches.
- **Water-texture metric investigation**: tried a global Sobel-gradient
  mean first — separated a confounded smooth/textured label set cleanly,
  but confounded (all "smooth" examples were also foggy; all "textured"
  examples were also clear). Moved to a **local windowed variance** metric
  (box-filter trick, water-region only, detections masked out) at several
  window sizes (9/15/21/29px) per reviewer's own suggestion that a global
  average would miss localized texture — ranked the one known overshoot
  case correctly, but n=1 was too thin to trust a threshold.
- **CLAHE contrast + sharpening experiment** (`data/fog_review/enhance_batch/`,
  50 low-lap_var images, before/after sheets + CSV): reviewer's full
  results showed a strong, count-weighted win —
  - Original: 108 detected / 426 true surfers across 26 scoreable images,
    **74.9% weighted miss rate**.
  - CLAHE+sharpen: 244 detected, **43.4%** miss rate.
  - CLAHE+sharpen @ conf=0.10: 272 detected, **38.5%** miss rate, small
    overshoot cost (10 extra out of 426 true).
  - The water-texture-predicts-overshoot hypothesis did **not** hold up at
    this larger sample size (the 3 overshoot cases had *low* texture
    scores; the one high-texture case undershot) — dropped as a driver of
    overshoot; the four open leads above look more likely causes.
  - Night images (11 of the 50): confirmed unusable (`true_count=0`
    always), and importantly, **enhancement actively hurts them** —
    hallucinated 23 false detections out of 11 pure-noise frames (41 at
    the low confidence threshold). Confirms these need to be filtered out
    *before* enhancement runs, not fed through it.
  - Label rendering bug caught and fixed mid-review: 4 of the original 50
    sheets had a detection box hidden under the count/date label
    (opaque background box). Fixed by switching to bright-yellow text at
    0.3 alpha with no background, and all 50 sheets regenerated.

- **Dark/night batch, round 1** (`data/fog_review/dark_night/`, 50 images):
  reviewer found the batch's own selection logic (low brightness alone)
  was unreliable — most flagged images turned out to actually be daytime
  ("not night" on 45 of 50). Reviewer identified two better signals for a
  follow-up batch: (1) **bookend timing** — first/last crop of the day are
  the primary suspects, since the pipeline only targets daylight hours;
  (2) **the inverse rule** — a high detection count at high confidence is
  itself proof an image is *not* night, so those should be excluded from
  candidate selection up front.
- **Bookend batch, round 1** (`data/fog_review/bookend_batch/`, first
  version, 20 images): built by sampling first/last-of-day crops directly.
  Reviewer's inverse-rule feedback led to deleting this round entirely and
  rebuilding.
- **Bookend batch, round 2** (same folder, rebuilt): pre-filtered
  candidates using the model's own (masked) detection output — excluded
  any bookend crop with `count>=3 and avg_conf>=0.4` before sampling,
  cutting the candidate pool from 150 to 93. All 20 selected images came
  back `count=0` as expected. Reviewer labeled 6 usable / 14 night; filled
  in directly by request ("y"/"ok visibility" already marked → remaining
  rows set to "no"/"night"). Brightness alone didn't cleanly separate the
  6 from the 14 (heavily overlapping ranges); `rgb_spread` (max-min of
  R/G/B channel means, i.e. color presence) looked like a stronger
  candidate signal but wasn't tested at scale yet at this point.
- **"Shape content" and row/column-profile investigation**: reviewer's own
  hypothesis — night images are unstructured noise, day images (even dim
  ones) show real shapes like wave bands — tested via Canny edge density,
  contour count, denoised contour size, and row/column-collapsed
  brightness-profile "roughness" (Durbin-Watson-style statistic). **None
  of these cleanly separated usable/night at n=20**: Canny edge density
  responds to sensor noise as much as real structure (one night image had
  710 contours, more than any usable image); denoising to filter noise
  was too aggressive and killed real signal in some usable frames too.
- **Literature research**: searched current CV practice for day/night and
  fog/haze detection. Standard fog metric is **FADE** (Fog Aware Density
  Evaluator), which combines variance, sharpness, contrast, entropy, dark
  channel, saturation, and colorfulness into one composite score — not a
  single hand-picked threshold — because no individual feature is reliable
  alone. This matched what was being found empirically and motivated
  combining all labeled batches into one fitted rule rather than continuing
  to search for a single clean metric.
- **Combined dataset + rule fitting**: merged all 4 review batches (169
  unique labeled images: 132 usable / 37 unusable) with brightness,
  saturation, `rgb_spread`, and `lap_var` computed consistently for all.
  - A full 4-feature logistic regression (no `sklearn` — hand-rolled
    gradient descent) got 89.9% train / 87.6% 5-fold CV accuracy, but its
    errors revealed a structural issue: saturation and `rgb_spread` are
    highly correlated (r=0.89, redundant), and brightness's *single*
    linear weight can't correctly represent both failure modes at once,
    since night pushes brightness down while fog pushes it up.
  - A **two-branch rule** — `unusable = (brightness < 75.4) OR (lap_var <
    12.7)`, thresholds grid-searched — matched the full model's accuracy
    (89.9% train / 85.8% 5-fold CV) with two interpretable thresholds
    instead of an opaque weighted sum, and directly encodes the two
    distinct failure modes. **Adopted as the production rule.**
  - Remaining errors are concentrated in a genuinely continuous "moderate
    fog" zone (`lap_var` ~13-28): 10 of 37 truly-unusable images still
    pass (73% recall on "unusable"), mostly `bright_fog` frames just above
    the cutoff. Matches the literature's point that fog severity is
    graded, not binary.
- **Quadrant fog-scoring experiment**: tested whether splitting a day-fog
  image into 4 equal vertical strips and using the worst strip's `lap_var`
  (rather than the whole image) would better match the reviewer's
  usable/drop labels, per the reviewer's hypothesis that partial fog
  should still force a drop. Result: worst-quadrant scoring performed
  *worse* (85.9%/78.8% CV vs. whole-image's 89.9%/82.8% CV on the 99-image
  day-fog subset) — but the reason mattered: several `bright_fog` rows had
  explicit reviewer notes like *"Thick fog on 20% of image; count in
  visible area is good"* rated `>80%` (usable). The reviewer's own past
  judgment was more lenient than the "any bad quadrant = drop" policy they
  actually want for automation (a human can reason "the fog is only over
  open water"; the pipeline can't). Those 5 rows were corrected to `na` in
  `bright_fog_review.csv` to reflect the intended policy. Per-quadrant
  scores for all 99 day-fog images saved to
  `data/fog_review/quadrant_fog_scores.csv` for future use regardless of
  the immediate result, per reviewer's explicit request. A follow-up
  folder (`data/fog_review/quadrant_mismatch/`, 13 images) was built
  showing frames with 1-3 markedly-foggier-than-the-rest quadrants
  (semi-transparent quadrant dividers, red/green per-quadrant score
  labels) for the reviewer to make individual calls on.

### Image-quality gate implementation (2026-08-25)

- The two-branch rule above was implemented as `compute_image_quality()`
  in `code/detect_surfers.py`, run **before** detection (per the
  "exclude first" ordering decided earlier — quality metrics are cheap,
  YOLO inference is not, and skipping avoids ever writing a count for a
  frame that shouldn't have one).
- `data/predictions.csv` migrated to a 9-column schema (added
  `quality_ok`, `quality_reason`, `brightness`, `lap_var`) — all 1238
  pre-existing rows preserved, new columns left genuinely blank for them
  (not backfilled/guessed) since quality wasn't evaluated for those runs.
- Failed frames are still recorded (date/time/filename + quality fields)
  with `surfer_count`/`confidence_avg` left blank — kept for future
  tuning, per the "keep but exclude from scoring" plan, rather than
  deleted or estimated.

**State as of the image-quality-gate implementation:** the tree/flag
exclusion masks and the image-quality gate are both implemented in
`code/detect_surfers.py`. The CLAHE+sharpen enhancement pipeline, the
duplicate-box/small-object/flag-leakage findings, and the two-step
candidate-then-verify idea are investigated but not yet implemented (see
`bugs.md`/`model_and_feature_ideas.md`). The per-quadrant partial-fog policy has data
and a reviewer-confirmed direction but isn't coded yet (see
`model_and_feature_ideas.md`).

### `predictions.csv` retroactive quality backfill + human_count column (2026-08-25)

- Backfilled `quality_ok`/`quality_reason`/`brightness`/`lap_var` for all
  1238 pre-existing rows (all crop files were still on disk, so this only
  needed the cheap brightness/`lap_var` computation, no model
  re-inference). Result: **1085 quality_ok=True, 153 quality_ok=False**
  (129 `dark_or_night`, 24 `foggy_or_blurred`). Existing `surfer_count`
  values were left untouched even on flagged rows — non-destructive, just
  makes the flag available for filtering.
- Added a `human_count` column (blank, for the user to fill in manually
  over time as a running accuracy check) to both `predictions.csv` and
  `detect_surfers.py`'s `CSV_HEADER`.

### Naive baseline check: "predict surfer count at 7:10am tomorrow" (2026-08-25)

Asked directly by the user. Answer: **we don't have a real predictive
model** — everything built so far is detection *on an existing image*,
not a forecast from time/weather/tide alone. As a naive baseline, pulled
102 historical quality-ok rows within 40 minutes of 07:10 local time:
median 3.5, mean 6.9, **stdev 8.3** (nearly as large as the mean) — even
restricting to the same weekday only 8 points, ranging 0-14. Conclusion:
time-of-day alone is a weak predictor; real forecasting would need
swell/tide/weather features, which motivated scoping a real prediction
model next.

### Surfer-count prediction model — scoping (2026-08-25)

Proposed a 4-phase plan (feature set from `surfline_predictors.csv` +
Poisson/negative-binomial regression given surfer counts are non-negative
and skewed, k-fold CV, then a script pulling tomorrow's forecast through
the fitted model). **Immediately blocked**: `surfline_predictors.csv` had
only 59 rows across 4 dates at the time (2026-08-04 to 2026-08-18) —
`get_surf_predictors.py` is forward-looking only and doesn't backfill, so
each scheduled pipeline run just adds whatever "today" happened to be,
patchily. Decided Phase 0 (historical predictor backfill) had to come
first — with it, ~1085 quality-ok counted frames become usable for
training instead of ~54.

### Historical predictor backfill — endpoint discovered via user-provided HAR (2026-08-25)

Earlier automated attempts (fetch/XHR monkey-patching on the live page)
found nothing — the historical view's data fetch wasn't visible that way.
The user captured a HAR file (full network trace, not just fetch/XHR)
while using the site's own "Historical" toggle, which resolved it:

- **Mechanism**: the exact same `services.surfline.com/kbyg/spots/forecasts/*`
  endpoints already in use accept a `start=YYYY-MM-DD` query parameter.
  Anonymous requests are rejected for any `start` before yesterday
  ("Parameters out of bounds" / "start parameter limited to today or
  yesterday for non-premium users"). With an `x-auth-accesstoken` header
  from the user's logged-in, premium browser session, historical dates
  (tested back to 2025-10-15, the start of the whole dataset) return real
  data. Confirmed via a live `requests` call using the token extracted
  from the HAR.
- Also discovered from the same HAR: three previously-unused endpoints —
  `wind` (speed/direction/directionType/gust), `energy`
  (offshore/nearshore wave energy), and `consistency` (nested under
  `consistency.waveCount`, confirmed by direct testing since it didn't
  refire in the HAR capture itself). All three folded into the predictor
  schema per user request.
- **Security handling**: the token is the user's real account credential,
  not a public key. It was read from the user-provided HAR file (which
  the user sent specifically for this purpose), used for one verification
  call, and the temp file holding it was deleted immediately after — never
  printed, logged, or persisted by Claude. `*.har` and `data/external/`
  added to `.gitignore` as a safety net. The two raw HAR files remain on
  disk at `data/external/` (containing the real token) — flagged to the
  user as something to review/delete once no longer needed.

### `code/get_surf_predictors.py` refactor + `code/backfill_historical_predictors.py` (2026-08-25)

- Refactored `get_surf_predictors.py` so the field-extraction logic
  (`merge_into_by_hour`) is a pure function separate from the network
  fetch, shared by both the live (forward-looking, no-auth) script and
  the new historical backfill script — avoids duplicating the
  per-endpoint parsing logic.
- Extended `CSV_HEADER` from 14 to 21 columns: added `wind_speed_mph`,
  `wind_direction_deg`, `wind_direction_type`, `wind_gust_mph`,
  `energy_offshore_kj`, `energy_nearshore_kj`, `consistency_wave_count`.
  `data/surfline_predictors.csv` migrated (59 existing rows preserved,
  new columns blank for them, same additive-migration approach as the
  `predictions.csv` quality-gate migration).
- New `code/backfill_historical_predictors.py` (explicitly **not** part
  of the scheduled pipeline, same convention as `backfill_tide.py`):
  CLI-driven (`--start`/`--end` date range, `--token`/env var/interactive
  prompt, `--min-pause`/`--max-pause` jitter bounds defaulting to 3-35s
  per the user's explicit bot-avoidance request, `--dry-run`). Chunks the
  requested range into ≤14-day windows (margin below the ~16-17 days
  observed working in the site's own historical requests) to minimize
  total request count, matches only against `predictions.csv` rows not
  already covered in the output CSV (safe to run repeatedly/incrementally
  — "a couple dates at a time," per the user's stated usage pattern), and
  writes into the same `data/surfline_predictors.csv` the live script
  uses. Verified end-to-end via `--dry-run` (correct chunking, correct
  target-row matching, correct already-covered skipping, correct
  future-date rejection) — the live-request path is unverified pending
  the user running it with a real token.

### Historical predictor backfill — first live runs (2026-08-25)

User ran `backfill_historical_predictors.py` for real with a token pasted
into `.env` (via `source .env` before running). Two runs: 2025-10-15 to
2025-10-16 (28 rows, single chunk, 7 requests, all matched, 0 unmatched),
then 2025-10-11 to 2025-10-19 (70 rows, single chunk covering the gap plus
the already-done dates, which were correctly skipped). `surfline_predictors.csv`
grew from 59 → 88 → 158 rows. 74 of 85 total dates still need backfilling;
user's stated plan is ~5-10 dates per day until it's fully covered.

### Multi-frame count averaging (2026-08-25)

User proposed averaging 3 counts from frames 1-3 seconds apart within the
same clip, to reduce per-frame noise (occlusion, mid-paddle surfers). Idea
was validated empirically **before** building anything: extracted 3 frames
(1.5s/3.0s/4.5s) from 6 real high-count clips and ran detection on each —
confirmed real, meaningful variance (stdev 0.8-3.3 per clip, one clip
swinging from 58 to 65 across just 3 seconds). This matches the general
project preference (validate against real data before committing to a
pipeline change) and the standing CV-research-literature-check preference,
though here the validation was empirical rather than literature-based.

**Scope discovery mid-build**: user pointed out `data/not_needed_in_repo/surf_clips`
still held far more raw clips than assumed — 1322 `clip.mp4` files across
90 distinct dates (1.8GB), covering **57 of the 85** `predictions.csv`
dates (not just the last few weeks). This meant multi-frame averaging
could be backfilled onto most of the existing dataset, not just applied
going forward — a much bigger scope than initially planned. Asked the user
directly how the backfilled multi-frame data should relate to the
already-published `surfer_count` values (since those had been referenced
by the manual review batches): chose **additive columns, original
`surfer_count` left untouched** — non-destructive, so prior review work
stays valid.

**Implementation**:
- `code/get_cropped_frame.py` — extracts 2 additional "side" frames per
  clip (`FRAME_TIME_SEC ± SIDE_FRAME_OFFSET_SEC` = 1.0s and 4.0s, alongside
  the unchanged 2.5s primary), named `<base>_side1.jpg`/`_side2.jpg`.
  Primary-frame filename/timing is untouched — every quality-gate
  threshold, review batch, and visualization built around that single
  image all keep working without modification.
- `code/detect_surfers.py` — new `side_frame_paths()`/`run_inference_multi()`:
  runs detection on all 3 frames (chronological order: side1, primary,
  side2 → `frame_count_1/2/3`), computes mean/stdev, and sets
  `surfer_count`/`confidence_avg` from the mean going forward. Falls back
  gracefully to single-frame behavior when side frames aren't on disk
  (verified identical output to the old `run_inference()` in that case).
  `CSV_HEADER` extended with `frame_count_1/2/3`, `frame_count_mean`,
  `frame_count_stdev`; `predictions.csv` migrated (1238 rows preserved,
  new columns blank). Also fixed a latent bug caught during this change:
  the crop-file glob (`crop*.jpg`) would have matched the new `_side*.jpg`
  files and tried to process them as independent primary crops — excluded
  explicitly.
- New `code/backfill_multiframe_counts.py` (not part of the scheduled
  pipeline): for rows with `quality_ok=True`, no existing `frame_count_mean`,
  and a clip still on disk, extracts any missing side frames and runs
  `run_inference_multi()`, writing only the new columns — `surfer_count`/
  `confidence_avg` never touched. Writes progress incrementally (every 25
  rows) so a long run can be interrupted safely.
- **Verification**: tested the primary/side naming convention matches
  between the two scripts (exact match confirmed); tested graceful
  single-frame fallback (identical to old behavior); ran a real 16-row
  backfill for 2026-08-16 and confirmed zero rows' `surfer_count`/
  `confidence_avg` changed; ran `get_cropped_frame.py` for real, which
  extracted side frames for essentially all 1322 clips still on disk in
  one pass (2634 side-frame files); ran the real `detect_surfers.py`
  `main()` end-to-end on 84 previously-unprocessed crops from
  2026-07-03 onward — quality gate, multi-frame detection, and CSV writing
  all confirmed working together, with real per-frame variance visible in
  the output (e.g. `frames=58,56,61` on one image) and zero pre-existing
  rows altered.

**State**: multi-frame averaging is live for all new detection going
forward. The 57-date historical backfill (extraction is already
essentially done pipeline-wide; only the detection/aggregation step
remains) has not been run in bulk yet — `backfill_multiframe_counts.py`
is ready and verified on a small sample, but the full run across all
covered dates is still pending.

### Historical predictor backfill — completed via HAR clicking + token script (2026-08-26 to 2026-08-27)

The 85-date historical predictor gap (weather/rating/tide/swell/wind/
energy/consistency) identified earlier is now fully closed —
`data/surfline_predictors.csv` has a matching row for every
`predictions.csv` row, zero remaining gap, verified by direct diff.

- New `code/backfill_predictors_from_har.py`: an alternative to the
  token-based script — parses HAR files exported from clicking through
  the site's own Historical view instead of making live requests itself.
  Key design points, discovered/decided this session:
  - The site's Historical view calls a **different endpoint set** than
    the live forecast script: `rating`, `surf`, `swells`, `wind`,
    `energy`, `tides` (plus unused `sunlight`/`spectra`/`regions-
    conditions`) — never `weather` or `consistency`. `surf`+`swells`
    together carry the same fields the live `wave` endpoint returns in
    one response, so they're combined by timestamp into a synthetic
    `wave` record before reuse `get_surf_predictors.py`'s
    `merge_into_by_hour()`.
  - Each request the site makes returns a multi-day window (~16 days)
    even for a single-day view, but Joel's insight was that only the
    day matching the request's own `start=` param is genuine day-of
    data — later days in that window are effectively a several-days-out
    forecast despite the whole response being labeled "historical". The
    script filters every response down to just that one day
    (`filter_to_offset(..., offset_days=0)`), meaning one HAR click
    covers exactly one date, not sixteen.
  - Added a narrow, explicit fallback: if a target date has no day-of
    data in any HAR, the script falls back to that date's 1-day-out
    record from an adjacent request (`offset_days=1`) rather than being
    skipped — used for exactly one date (2025-11-21, clicked as 11-20)
    where the exact date wasn't directly clickable. Every fallback-
    sourced row is reported by name, both in `--dry-run` and the real
    write, so it's never silent.
  - Caught and fixed a real bug during use: `combine_surf_and_swells`
    initially only iterated `surf` records, silently dropping valid
    `swells` data whenever a request's `surf` call was missing (observed
    for the 2025-11-21 request) — fixed to union timestamps from both
    lists.
  - **Known permanent gap of this method**: `weather_condition`/
    `temperature_f`/`pressure_mb`/`consistency_wave_count` are
    structurally unavailable — the Historical view just never fetches
    them, no matter what's clicked.
- Workflow hiccups worked through live: an empty 0-entry HAR export
  (log cleared before capture), a HAR missing most of its intended date
  range (DevTools "Preserve log" was off, so page reloads during retry
  wiped earlier captures — fixed by turning it on), and real 429
  rate-limit responses from Surfline's own site under repeated
  clicking (confirmed via HAR status-code inspection, not guessed) —
  Preserve Log being on meant the retries survived in the file anyway.
- **Filling the weather/consistency gap for HAR-sourced dates**: rather
  than accept the permanent gap, removed the 389 partial rows (29
  dates) that had come from HAR captures, then re-ran
  `backfill_historical_predictors.py` — which uses the personal-token
  API and does return weather/consistency — in 9 chunks, each ≤10 days
  (one full day-of request per date, `--chunk-days 1`), covering
  2025-10-20 to 2025-10-30, 2025-11-21 to 2025-11-25, 2025-11-30 to
  2025-12-07, and 5 scattered single-day gaps in 2026-07/08. All 9
  chunks completed with zero denials.
- `code/backfill_historical_predictors.py` also hardened this session:
  a 400 or 429 response now raises `RequestDenied` and aborts the
  entire run immediately (writing whatever was fetched before the
  denial), rather than the old behavior of backing off 60s and quietly
  continuing — per Joel's explicit instruction to stop on denial rather
  than keep hammering a rate-limited endpoint.
- Also fixed: `code/get_clips.py` clip-download failures were silently
  accumulating 401s for days before being noticed (the `SURFLINE_
  ACCESS_TOKEN` had gone stale). Added a distinct `AuthError` exception
  (raised only for HTTP 401, separate from other/transient failures)
  and `send_auth_failure_email()`, matching `manage_clips.py`'s
  existing storage-warning email pattern — `local_pipeline.sh` will now
  email automatically any time a scheduled run hits an invalid/expired
  token, with no separate monitoring needed. Verified live (16 real
  401s triggered a real email send).
- Also added a self-reverting one-off clip-duration override
  (`data/.clip_duration_override` in `get_clips.py`'s `resolve_clip_
  duration()`): if present, its contents (an integer, seconds) are used
  for that run only and the file is deleted immediately on read — so
  even a crash mid-run can't leave the override silently active for a
  future run. Used once for a real one-off: a 60-second-clip
  experiment (vs. the standard 5s) to investigate whether longer clips
  would help with frame-edge/wave-occlusion count variability Joel
  observed; confirmed both 60s and 30s clip requests work against
  Surfline's API (actual returned duration ~2s longer than requested,
  same overshoot pattern as the standard 5s clips) before setting the
  override for a real scheduled cron run.

### Surfer-count prediction model — Phase 1 (feature table) and Phase 2 (model fitting) built (2026-08-27)

Continuing the Phase 0-3 modeling plan scoped 2026-08-25 (Phase 0,
predictor backfill, is now done — see above).

- **Phase 1** — new `code/build_training_features.py`: joins
  `predictions.csv` (target `surfer_count`) with `surfer_predictors.csv`
  on `filename`, restricted to `quality_ok=True` rows, adds
  `hour_local`/`day_of_week`/`is_weekend`/`month` derived from the
  timestamp. Writes `data/training_features.csv` (not lossy — every
  matched row is kept even with some blank predictor fields; dropping/
  imputing is left as a Phase 2 decision). After the predictor backfill
  above closed the gap, this produced 1160 rows with only 15 (1.3%,
  all 2026-07-23) still missing `energy_offshore/nearshore_kj`.
- **Phase 2** — new `code/fit_surfer_count_model.py`, comparing three
  model families on an 80/20 held-out split (916 train / 229 test):
  - Poisson GLM: confirmed badly overdispersed (Pearson chi2/df_resid
    = 8.65, should be ~1.0), AIC 11175.
  - Negative binomial GLM (statsmodels' MLE-based `NegativeBinomial`,
    not the GLM family's fixed-alpha=1.0 default, which a convergence
    warning flagged as not actually estimating the dispersion
    parameter — refit properly with a Poisson-warm-started BFGS
    optimizer after standardizing the raw-scale numeric features, which
    fixed a real non-convergence): alpha=0.747, AIC 6574 (much better
    than Poisson, confirming overdispersion was real) — but held-out
    MAE (~9) barely moved vs. Poisson. Cyclical features (hour, month,
    wind/swell direction) are sin/cos-encoded rather than raw degrees.
  - Gradient-boosted trees (`sklearn.HistGradientBoostingRegressor`,
    Poisson loss): clear winner on held-out accuracy — MAE 6.34 vs ~9
    for both GLMs (~30% better), RMSE 9.07 vs ~12. Permutation
    importance: `tide_ft` dominates, followed by time-of-day, wave
    energy (which wasn't significant in the GLM), `is_weekend`.
  - Honest takeaway across all three: MAE 6-9 against a mean count of
    ~15 is a real, usable baseline but not precise — useful for
    directional/relative predictions, not an exact headcount.
- **Uncertainty bands** (in lieu of a full Bayesian refit, after
  discussing the tradeoff with Joel): 80% prediction intervals via GBT
  quantile regression (separate 10th/50th/90th percentile models).
  **Caught and fixed a real bug during this**: the 10th-percentile
  model, with the same hyperparameters as the point model
  (`l2_regularization=1.0`), collapsed to predicting a constant 0 for
  *every single row* on both train and test data — because ~11% of all
  rows are `surfer_count==0`, "always predict 0" already nearly
  minimizes the pinball loss at that quantile, and L2 regularization on
  leaf values pushed the fit the rest of the way into that trivial
  optimum instead of learning real feature-dependent splits. This
  degenerate model still *looked* well-calibrated in aggregate (~82%
  coverage against an 80% target) because a lower bound that's always 0
  can never exclude anything from below — Joel caught this by noticing
  all 5 rows in a demo table had a lower bound of exactly 0, which
  prompted the investigation. Fix: `l2_regularization=0.0` and
  shallower trees (`max_depth=3`) for the quantile models specifically
  (point/median/upper models weren't affected). After the fix, true
  empirical coverage is genuinely lower — 66.8% for a nominal 80%
  interval (both tails individually miss more than their 10% target) —
  and pushing to a wider 90% interval (5th/95th) doesn't help: the
  5th-percentile model collapses to constant 0 again regardless of
  tuning, meaning there just isn't enough learnable signal below the
  10th percentile given how zero-inflated this ~1145-row dataset is.
  **`[0.1, 0.9]` with the corrected hyperparameters is the accurate
  ceiling for this dataset's size**, not the originally-reported 80%.
- New `code/demo_predictions.py`: shows N random held-out predictions
  (point + 80% range) alongside the actual count and main predictor
  conditions, for eyeballing rather than only trusting aggregate
  metrics — this is what surfaced the quantile-collapse bug above.
- **Caveat found, then corrected same day**: initially reported (based on
  a stale assumption, not verified) that only 91 of 1160 rows (7.8%) had
  multi-frame data available, because "most older clips have since been
  deleted by storage cleanup." Joel caught this was wrong by pointing
  directly at `data/not_needed_in_repo/surf_clips` — clips going back to
  2025-10-11 (and 2025-11-02 onward) were still on disk. Running
  `backfill_multiframe_counts.py --start 2025-10-11 --end 2026-08-27` for
  real (rather than assuming the earlier small-sample run was
  representative) backfilled `frame_count_*` for 756 more rows in well
  under a minute (verified zero non-`frame_count_*` columns changed via
  before/after diff), bringing multi-frame availability to 847/1160
  (73%).
- **Second bug found in the same investigation**: even after that
  backfill, refitting produced byte-identical results to before — because
  `backfill_multiframe_counts.py` deliberately never overwrites
  `surfer_count` itself (the earlier non-destructive design decision),
  so `build_training_features.py` was still reading the stale
  single-frame `surfer_count` as the modeling target for all 1160 rows,
  including the 756 just backfilled. Confirmed 471 rows where
  `surfer_count` disagreed with `round(frame_count_mean)`. Fixed
  `build_training_features.py`'s `build_row()` to prefer
  `round(frame_count_mean)` over `surfer_count` wherever multi-frame data
  exists (added `resolve_target_count()` + a new `used_multiframe` output
  column so it's visible per-row which convention was used), matching
  the same rounding convention `detect_surfers.py`'s live
  `run_inference_multi()` uses.
- **Refit on the actually-corrected target**: GBT RMSE improved 9.07 →
  8.85 (~2.4%), MAE 6.34 → 6.21 — a modest, genuine improvement,
  consistent with the earlier (2026-08-26) small-sample validation
  finding that multi-frame averaging gives a real but not dramatic
  accuracy gain. The GLMs barely moved (Poisson/NegBin MAE ~9 either
  way). Quantile-interval coverage similarly unchanged (~65-67%,
  consistent with the real-ceiling finding above). Remaining 313 rows
  (27%) genuinely have no clip left on disk (or hit the rare unreadable-
  frame decoder issue) and still use the single-frame count.

**State**: Phase 0-2 of the modeling plan are done. Phase 3 (a small
script that pulls tomorrow's forecast and outputs a live prediction) is
covered further down this file, after two data-integrity bugs found and
fixed the same day (`extract_frame_at()`'s seek bug and the `side2`
mispositioning it caused).

### `extract_frame_at()` seek bug — root-caused and fixed; median-of-5 tested (2026-08-27)

Joel proposed extracting 5 frames per clip and taking the median instead
of averaging 3, as a way to be less swayed by single-frame outliers
(occlusion, false positives). Testing this on the same 43-clip
`model_review_50` review batch used earlier surfaced a much bigger,
previously-misdiagnosed bug in `code/get_cropped_frame.py`'s
`extract_frame_at()`:

- **Not clip corruption, not "near the tail"** (as earlier entries in
  this file assumed for isolated failures like `2026-07-27_19-56` and
  `2026-08-16_18-17`) — it's that `cv2.VideoCapture.set(CAP_PROP_POS_
  FRAMES, ...)` is fundamentally unreliable on these clips when called
  on a freshly-opened capture. 41 of 43 clips failed outright trying to
  seek to a mid-clip frame (t=4.5s) that should have been well within
  a normal ~6.2s/155-frame clip.
- First fix attempt (add a single warm-up `.read()` before seeking)
  fixed seeking to *later* frames but broke seeking to *earlier* ones —
  confirmed via `cap.get(CAP_PROP_POS_FRAMES)` reporting a nonsensical
  `-5.0`/`-4.0` position and silently re-returning the warm-up frame
  for low frame numbers, verified by diffing extracted images
  (`t=0.5`/`1.5`/`2.5` came back byte-for-byte identical).
- **Actual fix**: stopped using `.set()` to seek at all. Sequential
  `.read()` calls were confirmed 100% reliable for every frame in every
  clip tested, so `extract_frame_at()` now reads forward from frame 0 to
  the target frame index rather than seeking. Verified: 0 failures
  across all 43 clips × 5 frame positions (previously 41/43 failed at
  just one position), and consecutive extracted frames show real,
  consistent pixel differences (~14/255 mean abs diff) instead of the
  duplicate-frame artifact the broken warm-up fix produced. Performance
  cost is negligible (~0.2s for 3 frames per clip).
- **The actual median-of-5 vs mean-of-3 question, answered on corrected
  data**: no meaningful difference. MAE 1.235 (mean-of-3) vs 1.244
  (median-of-5) vs 1.239 (mean-of-5), excluding the same 2 known
  gross-miscount outliers from the earlier multi-frame validation;
  per-row, median-of-5 improved 18/41, worsened 16/41, tied 7/41 vs.
  mean-of-3 — essentially a coin flip. **Not adopted** — no accuracy
  case for the added extraction/inference cost (5 frames vs 3 per
  clip). The real value of this investigation was finding and fixing
  the seek bug, which affects every frame extraction in the pipeline
  going forward, not just this specific idea.

### `side2` frames were universally mispositioned — root-caused, fixed, models refit (2026-08-27)

Joel asked a direct follow-up to the seek-bug discovery above: "does that
mean a lot of our 3 shots per clip were closer than 1.5 seconds apart?"
Checking properly (rather than assuming) revealed something worse than
"closer" — the **original** `extract_frame_at()` (before any fix today,
plain `cap.set(CAP_PROP_POS_FRAMES, N)` on a fresh capture, no warm-up)
had been silently mispositioning `side2` (intended t=4.0s, frame~100) for
its entire history, not failing loudly.

- Verified via full-clip pixel-diff scan (same technique used earlier in
  this session to try to anchor the CVAT test set): every sampled
  `_side2.jpg` actually matched frame 150 (t=6.00s) instead of the
  intended frame 100 — **30/30 in a random sample, 0/30 landed anywhere
  near the intended position.** Universal, not intermittent. `primary`
  and `side1` were unaffected (0 mismatches in the same sample) — the
  bug is specific to seek targets past whatever internal threshold this
  clip encoding has, which frame 100 apparently crosses and frame ~62
  (primary) doesn't.
- This meant `frame_count_3`, `frame_count_mean`, `frame_count_stdev`,
  and (via `build_training_features.py`'s `resolve_target_count()`) the
  "multi-frame-corrected" `surfer_count` used as the modeling target for
  all 847 multi-frame rows were computed from a wrong side2 value for
  the entire history of the multi-frame system (since 2026-08-25) — this
  includes the original small-sample validation, the full 756-row
  backfill, and today's earlier "corrected" model refit.
- **Fix**: re-extract `side2` for all 847 affected rows using the
  already-fixed sequential-read `extract_frame_at()`, re-run
  `run_inference_multi()`, and overwrite `frame_count_1/2/3/mean/stdev`
  (a genuine correction, unlike `backfill_multiframe_counts.py`'s
  fill-blanks-only behavior) — `surfer_count`/`confidence_avg` still
  never touched. Ran as a temporary one-off script, deleted after use.
  Verified: 847/847 fixed, 0 errors; re-checked the same two previously-
  confirmed-corrupted files, both now land at frame 100 (t=4.00s)
  exactly; confirmed zero non-`frame_count_*` columns changed via
  before/after diff.
- **Rebuilt `training_features.csv` and refit all models on the
  genuinely-correct data.** The genuinely surprising result: barely
  moved. GBT MAE 6.21→6.15, RMSE 8.85→8.79; GLM MAE ~9 either way;
  quantile coverage 65.5%→65.1%. A systematically-wrong third frame
  value gets diluted by averaging into `frame_count_mean` (1 of 3
  values) and further diluted across 916 training rows — so the bug was
  real and worth fixing for data integrity (the raw `_side2.jpg` images
  and per-frame values were genuinely wrong, and would keep corrupting
  any future row-level analysis), but it did not meaningfully change any
  of the model-comparison conclusions reported earlier today.

### Median-of-5 re-tested on corrected data, then Phase 3 (live prediction script) built (2026-08-27)

- Re-ran the median-of-5 vs. mean-of-3 comparison a third time, now that
  `side2` is genuinely fixed everywhere (the first median-of-5 test used
  the seek-bug-broken extraction; the second used the sequential-read
  fix but unknowingly reused already-on-disk, still-corrupted `side2`
  files as its `mean3` baseline via `run_inference_multi()`'s
  file-exists-skip logic). Same conclusion as before, now on trustworthy
  data both ways: MAE 1.244 identical for mean-of-3 and median-of-5
  (mean-of-5 marginally best at 1.239, negligible); per-row 14
  improved/13 worsened/14 tied vs. mean-of-3 — a coin flip. **Confirmed
  not adopted.**
- **Phase 3**: new `code/predict_surf_count.py` — pulls live
  forward-looking predictors via `get_surf_predictors.py`'s
  `build_predictor_map()` (today+tomorrow, no auth token needed), trains
  fresh "production" GBT point + 10th/90th-quantile models on *all* of
  `training_features.csv` (not the 80/20 split used for validation —
  that already confirmed generalization; production wants every
  available row), builds a matching feature row for each requested
  time (same cyclical encoding, same weather-category collapsing —
  falls back to `OTHER` for a live weather condition not seen in
  training, e.g. `LIGHT_RAIN` — same train-set standardization), and
  prints a prediction with an 80% range plus the underlying conditions
  for transparency. Verified live: correctly fetched tomorrow's
  forecast, produced sane predictions for the default 4 daylight hours,
  correctly snapped `--hours 07:10` to the 07:00 forecast bucket
  (answering the original "what would we predict at 7:10am tomorrow"
  question from 2026-08-25), and gracefully reported "no forecast data
  available" for a date outside the live 2-day window rather than
  erroring.

**State**: Phases 0-3 of the modeling plan are all done.

### Simplified weather categories; found and fixed a second quantile-model collapse (2026-08-28)

Joel noticed the model's raw `weather_condition` (21 distinct Surfline
values) was being collapsed almost entirely into a generic `OTHER`
bucket for lack of per-category sample size — including every single
rain-related value, meaning the model had no way to learn a rain effect
at all. Asked for a day/night boolean pulled out separately, plus 4
merged categories: CLEAR (clear+mostly clear), CLOUDY_OVERCAST
(cloudy+mostly cloudy+overcast), RAIN (all shower/rain/drizzle variants),
FOG (fog+mist, kept distinct per Joel's request despite staying sparse,
~4 rows even merged).

- New `simplify_weather_condition()` in `build_training_features.py`
  (shared/importable) strips the `NIGHT_` prefix into `is_night` and
  maps the base condition via `WEATHER_SIMPLE_MAP`; unmapped/blank
  values fall back to `OTHER` rather than erroring. New `weather_simple`/
  `is_night` output columns. Result on the current dataset: CLEAR 1007,
  CLOUDY_OVERCAST 92, **RAIN 57** (well past any reasonable threshold —
  previously silently destroyed), FOG 4.
- `fit_surfer_count_model.py`'s `load_and_prepare()` updated to use
  `weather_simple`/`is_night` directly instead of the old ad hoc
  rare-category-to-OTHER collapse; dead `MIN_CATEGORY_COUNT` constant
  removed. `predict_surf_count.py` updated to apply the same mapping to
  live forecast data.
- Real payoff: `wx_RAIN` is now a **statistically significant** predictor
  (IRR≈0.64, p≈0.01 — rain associated with ~36% fewer surfers, exactly
  the intuitive direction) and `is_night` is highly significant
  (IRR≈0.24, p<0.001) — signal that was previously invisible to the
  model, now usable.
- **Second occurrence of the quantile-model collapse bug** (first found
  2026-08-27): refitting after this change, the lower-quantile (10th
  percentile) GBT collapsed to a constant-0 prediction again — same
  failure mode, but the previously-"fixed" `l2_regularization=0.0`/
  `max_depth=3` combo no longer prevented it on the updated dataset. A
  broader sweep showed `min_samples_leaf` is the more reliable lever
  than l2/depth, but critically **the collapse boundary is not
  monotonic in it either** (`min_leaf=50` can work while `75` collapses
  again, then `100` works) — meaning no single fixed hyperparameter
  combo can be trusted to stay safe as the dataset keeps growing.
  **Real fix this time**: `fit_quantile_model_robust()` in
  `fit_surfer_count_model.py` — fits with escalating
  `min_samples_leaf` candidates and keeps the first one whose
  *training*-set predictions actually vary (std > 0.5), raising a clear
  `RuntimeError` instead of silently returning a trivial model if every
  candidate collapses. `demo_predictions.py` and `predict_surf_count.py`
  both switched to this shared function instead of their own local
  fixed-hyperparameter quantile fits, closing the same fragility risk
  everywhere it existed. On the current dataset this picked
  `min_samples_leaf=150` for the lower model and produced the
  best-calibrated lower tail seen all session: 10.3% below-lower miss
  rate against a 10% target (previously 15-42% off in every prior
  attempt).

### Point estimate switched from mean to median — fixes it sometimes falling outside its own range (2026-08-28)

Built an ad hoc chart (in the scratchpad, not committed) showing today's
hourly predictions with 33%/66% CI bands, requested by Joel to visualize
`predict_surf_count.py`'s output. He noticed the point estimate sometimes
fell *outside* the 33% band and asked why.

Root cause: the point estimate came from a separately-trained Poisson-loss
GBT (which targets something close to the conditional *mean*), while the
bands came from independently-trained quantile-loss GBTs. Nothing ties a
mean-focused model to a median-centered band — for a right-skewed target
like surfer counts (heavy overdispersion, confirmed early in Phase 2), the
mean sits above the median, so it's expected (not a bug) for it to drift
outside a narrow band like 33% at some hours. Roughly half the hours in
the demo chart showed this.

Fix, applied to both the chart and the actual `predict_surf_count.py`
script (`train_production_models()`): use the **median** quantile model as
the point estimate instead of the separate mean-based model. Guarantees
the point estimate is always inside any range that contains it, at a
small accuracy cost (MAE ~6.96 vs ~6.15). The mean-based Poisson point
model and its `HistGradientBoostingRegressor`/`POINT_KWARGS` import are
now dead code in `predict_surf_count.py`, removed.

Joel then asked to keep the mean-based estimate around rather than drop
it entirely, specifically so mean-vs-median divergence stays visible as
a forward-looking diagnostic while more data accumulates and models keep
improving. Re-added: `predict_surf_count.py` now trains both models
(median as the primary, range-consistent point estimate; mean as a
second value shown alongside it) and auto-flags any hour where they
diverge by more than 25% ("check for growing skew").

### Camera coordinates were wrong; clip window used sunset+30min instead of real dusk (2026-08-28)

Extending the demo chart's x-axis to show a night hour on both ends
(previous entry) surfaced a much bigger issue when Joel questioned it:
he pointed out the camera runs 24/7 (the sunrise/sunset window is a
pipeline *download* decision, not a camera limitation) and that "last
light" isn't reliably 30 minutes after sunset — Surfline provides real
first/last light times we weren't using.

- **`get_clips.py`'s hardcoded camera coordinates were wrong**: 33.790,
  -118.486 (Southern California) instead of the real spot, Pleasure
  Point in Santa Cruz. Confirmed via web search: Pleasure Point is
  36.9577°N, -121.9688°W — about 340 miles off. This had been silently
  wrong the whole project (masked because the timezone,
  America/Los_Angeles, happened to be correct either way, and the
  resulting sunrise/sunset times were still plausible-looking, just
  off).
- **Verified against Surfline's own live data**: fetched the `sunlight`
  forecast endpoint (dawn/rise/set/dusk, confirmed free/no-token for
  live near-term dates) for this spot at summer solstice — real sunset
  is 8:31pm, vs. 8:07pm from the old (wrong-coordinate) astral
  calculation, a 24-minute error. Real dusk (true last light) is 9:02pm
  — 25 minutes past the old sunset+30min cutoff (8:37pm) even before
  accounting for the coordinate error. Combined, the pipeline had been
  missing up to ~49 minutes of genuinely usable evening light near
  solstice, worse than either problem alone.
- **Fix**: corrected `LOCATION` to Pleasure Point's real coordinates,
  and replaced the sunrise-30min/sunset+30min heuristic with actual
  dawn/dusk (civil twilight — the standard "usable light" boundary).
  New `get_light_window()`: for *today* specifically, tries Surfline's
  live `sunlight` fetch first (same spot Surfline itself forecasts for,
  so it can't drift from the real location) and falls back to astral
  (now using the corrected coordinates) on any failure; for backfill/
  lookback days (which are in the past, so the live anonymous endpoint
  can't reach them without the premium historical token — see
  `backfill_historical_predictors.py`) it goes straight to astral. Per
  Joel's explicit direction: astral first if it provides real first/
  last light, web search for the real coordinates rather than guessing,
  Surfline for the live/forward case specifically.
  - Verified astral's dawn/dusk (civil twilight, using the corrected
    coordinates) matches Surfline's own real dawn/dusk within 1-2
    minutes at solstice — good enough to trust for backfill without
    needing the historical token at all for this purpose.
- **Verified live**: ran `get_clips.py` for real (today only, mid-morning
  so only early-morning clips had actually happened yet — later-hour
  404s were expected "not recorded yet", not new failures). Clips
  correctly started at 6:08am (matching the real ~6:10am dawn) and
  extended through 7:38pm, well past the old (wrong) ~7:54pm cutoff and
  reaching toward the corrected 8:11pm dusk.
- **Model impact**: the model's previously-observed 5am-8pm trained hour
  ceiling was an artifact of this bug, not a true camera/location limit
  — real dusk-session data has just never been collected. The 9pm
  extrapolation-flagged chart point from the previous entry reflects a
  genuinely missing collection window, not an permanently unreachable
  one; it should start getting real training support as new data
  accumulates under the corrected window.

**Not yet done**: whether Surfline's clip archive can still serve the
previously-missed evening/morning minutes for *already-collected* past
dates (a retroactive backfill) hasn't been tested — clip retention
limits are unknown. Going forward, collection is fixed; recovering the
historical gap is a separate, unconfirmed question.

### Surfline clip-archive retention tested; real weather history added; daily chart automated (2026-08-28)

- **Surfline's clip archive retention confirmed**: tested real downloads
  at ages 6-10 days back — a clean boundary at exactly 6 days (6 days
  ago succeeds, 7+ consistently 404s). Of the last 25 collected days,
  only 5 had a large-enough dawn/dusk-window gap to matter, and only 3
  of those were within the 6-day retention window — recovered and
  integrated those 3 real clips (crop+detect run for real; 1 passed the
  quality gate, 2 correctly rejected as too dark despite technically
  being within civil twilight). This is a small, one-time recovery, not
  a systematic fix — separately, confirmed the **local** clip archive
  (`data/not_needed_in_repo/surf_clips`) has zero unprocessed clips (all
  1408 already have a matching `predictions.csv` row) — there was no
  hidden local data to mine.
- **New `code/backfill_openmeteo_weather.py`**: adds real observed
  historical weather (Open-Meteo's free, no-auth archive API — ERA5
  reanalysis, not a forecast) for every `predictions.csv` row, as a
  separate `data/openmeteo_weather.csv` (non-destructive, doesn't touch
  Surfline's forecast-based fields). Validated `real_humidity_pct`
  against the 24 real `foggy_or_blurred` quality-gate rows before
  committing to it: 87.5% mean humidity on foggy rows vs 69.8% on clear
  rows from the same dates — a real, meaningful separation. `weather_code`
  doesn't reliably flag fog at all (several known-foggy rows show
  clear/mostly-clear codes — consistent with the literature on
  coarse-grid reanalysis struggling with localized coastal marine-layer
  fog). `build_training_features.py`/`fit_surfer_count_model.py` updated
  to join and use the new columns. Refit result: GBT MAE 6.15→6.02,
  RMSE 8.79→8.51 — modest, real improvement. Interesting nuance:
  `real_cloud_cover_pct` and `real_pressure_mb` turned out to be the
  statistically significant new features in the NegBin fit, not
  `real_humidity_pct` despite its strong bivariate fog signal — likely
  because humidity and cloud cover are correlated and cloud cover
  captures more of the shared variance once both are in the model.
- **New `code/plot_daily_prediction.py`** + **`code/daily_chart.sh`**:
  generates the daily prediction chart (median + 33%/66% bands, tide,
  wave-energy bars, weather-coded markers, night shading, model/detector
  info footer) to `data/charts/surfer_count_YYYY-MM-DD.png`. Cron
  install blocked by a sandbox permission restriction — Joel will add
  `0 19 * * * .../code/daily_chart.sh >> .../data/daily_chart.log 2>&1`
  himself.
  - **Caught a real bug while listing an hourly table for Joel**: an
    hour-range filter hardcoded to start at 5am showed a confident-
    looking prediction for 5am on a day whose real dawn was 6:10am —
    the model doesn't know a given day's specific dawn time, only the
    coarse `is_night` flag (which was correctly True at 5am, but not
    enough alone to suppress the extrapolated prediction) and cyclical
    hour features, and hour=5 training examples mostly come from
    summer days where 5am was already light. Fixed both the ad hoc
    query and `plot_daily_prediction.py` to compute each day's *real*
    dawn/dusk via `get_light_window()` and filter to that, instead of a
    fixed hour range — the fixed `TRAINED_HOUR_MIN/MAX=5,20` constant is
    kept, but now only for the separate "has the model ever trained on
    this hour at all" extrapolation flag, not for deciding which hours
    to show.

### Daily chart posted to GitHub README (2026-08-28)

Joel asked for the daily chart to be visible somewhere prominent on
GitHub, plus an hourly range table (33% range, no median). Since
`data/` has been untracked-by-convention all along, making the chart
show up on GitHub's rendered README required actually committing it —
asked Joel to confirm the automation model before building it (auto-
commit-and-push daily via cron vs. generate-locally-push-manually); he
chose full automation.

- `plot_daily_prediction.py` now also writes `data/charts/latest.png`
  (a single, git-tracked, daily-overwritten file — not a new file
  every day, to avoid unbounded repo growth from daily binary commits)
  and `data/charts/latest_table.md` (hour → 33% range only, per Joel's
  "no median needed"), then rewrites the marked section of `README.md`
  between `<!-- DAILY_CHART_START -->`/`<!-- DAILY_CHART_END -->`
  (idempotent, safe to run daily) with the embedded image + table +
  a timestamp.
- `daily_chart.sh` now stages exactly those 3 files after generation,
  commits only if something actually changed (`git diff --cached
  --quiet` check — avoids empty commits when the numbers happen to
  round to the same table twice), and pushes to `origin/main`. Git/
  network failures are logged but explicitly non-fatal — a failed
  push must never be treated as the whole daily chart job failing,
  since the chart itself already generated successfully by that point.
  Commit messages are prefixed `Automated:` to distinguish unattended
  cron commits from real interactive session work in the git log.
- Verified live: ran the real commit+push once to confirm the whole
  chain works before trusting it to the unattended 7pm cron job.

### Chart+table combined side by side; daily detection-review image added (2026-08-28)

Two more asks on the same daily-chart feature: render the chart and
33%-range table side by side (table baked into the chart image itself,
simpler than a separate markdown table Joel confirmed was fine to
fold in), and add a detection-review image above it — the day's ~8am
crop with real bounding boxes/confidence labels and the model's
predicted range/median for that hour overlaid.

- Chart figure restructured to a 2-panel `GridSpec` (chart : table =
  3.2 : 1) instead of a separate `.md` table file — `write_range_table()`
  removed, the table renders directly via `ax_table.table(...)` in the
  same image.
- New `detect_surfers.run_inference_with_boxes()`: identical tiling/
  NMS/false-positive-filter pipeline as the production `run_inference()`,
  just returns the surviving boxes instead of discarding them after
  counting — reused, not reimplemented, so the drawn boxes are exactly
  what the real counting pipeline sees, not a simplified stand-in.
- New `generate_detection_image()` in `plot_daily_prediction.py`: finds
  the day's `predictions.csv` row closest to 8am (real clip data, not
  synthetic), draws real boxes + confidence labels via `cv2`, and
  overlays both the actual detected count and the model's predicted
  range/median for that same hour (pulled from the already-computed
  daily chart data, not a separately-sourced number) in a white banner
  strip below the image so text never overlaps real image content.
  Skips cleanly (not an error) if today's ~8am clip hasn't been
  captured yet when the chart runs. Saved to `data/charts/
  latest_detection.png` (git-tracked, same daily-overwrite convention
  as `latest.png`).
- `update_readme()` now embeds the detection image above the chart
  within the same marked section.
- Fixed a real bug caught before it could break the unattended cron job:
  `daily_chart.sh` originally did `git add fileA fileB fileC` in one
  command — confirmed via test that if ANY one pathspec doesn't exist
  (e.g. no detection image yet some days), git fails the ENTIRE add and
  stages nothing, not just the missing file. Changed to add each file
  individually with its own non-fatal error handling.

### Frame-timing variability study; hourly-window variability check (2026-08-27 to 2026-08-28)

- Downloaded 14 real ~60-second clips (2026-08-27, one per daylight hour,
  via a one-off `CLIP_DURATION_OVERRIDE_FILE` run) specifically to study how
  much the detector's per-frame count varies over time within a clip.
  `code/analyze_frame_timing.py` extracts one ROI-cropped frame per second
  (882 frames total, all passed the production quality gate), runs the real
  production detector on each, and writes `data/frame_variability_analysis.csv`.
- **Lag finding**: count drift grows steadily with time separation — no
  sharp noise floor. Mean absolute count difference: 0.91 at 1s apart, 1.40
  at 10s, 2.10 at 30s, plateauing around 2.3-2.4 by 40-58s. Adjacent-second
  frames are highly correlated (redundant).
- **Averaging finding**: spacing matters far more than frame count. Today's
  production default (3 frames, ~2-3s span) gives stdev≈1.53 vs. a clip's
  own full-minute reference mean — barely better than a single frame
  (1.74) and worse than the naive independent-samples bound (1.00) because
  adjacent frames are too correlated. Spreading 5 frames across the full
  ~58s span instead gets stdev≈0.42 (~3.6x tighter); diminishing returns
  past k≈6 at wide span. See `data/frame_variability_analysis_summary.png`.
  **Caveat**: this measures detector *stability*, not *accuracy* — pending
  human validation (`data/count_review/`, 8 sets x 10 images spanning the
  activity range, `human_count` column to fill in) before changing
  production clip duration/frame spacing. See `model_and_feature_ideas.md`.
- Separately, pulled 12 real back-to-back 5-minute clips covering the full
  8-9am hour on 2026-08-28 (`code/pull_hourly_variability_clips.py`,
  `code/analyze_hourly_variability.py`) to check within-hour variability
  directly, using 5 frames spread across each 5-minute window (per the
  spacing finding above). Real result: mean count rose from 20.6 (8:00) to
  a peak of 29.4 (8:35), tapering to 20.6 by 8:55 — stdev 2.71 across the
  hour, a swing of ~9 surfers (~35% of the mean). Given the ~0.4 noise
  floor from the lag study, this is real crowd turnover within the hour,
  not detector noise — a partial explanation for why the daily prediction
  model's intervals are wide: count varies substantially within an hour,
  not just day to day.

### Surf-condition rating vs. surfer count — checked, found not predictive (2026-08-28)

Joel asked whether `rating_value` (Surfline's condition rating, already a
model feature since Phase 1) tracks surfer count, and whether it might be
masked by multicollinearity with wave-size/energy variables instead.

- `rating_value` has near-zero correlation with `surfer_count` (Pearson
  r=0.043, p=0.148; Spearman ρ=0.025, p=0.386) and doesn't rank in the
  GBT's top-15 permutation feature importances. Its own range is narrow
  in this dataset (1-4, mean 2.4, std 0.54) — mostly POOR-to-FAIR.
- Checked the multicollinearity hypothesis directly: `rating_value` **is**
  strongly correlated with the wave/energy variables it's derived from
  (`energy_nearshore_kj` r=0.738, `surf_max_ft` r=0.633, `surf_min_ft`
  r=0.632, `energy_offshore_kj` r=0.651, all p<0.0001) — but those same
  wave variables show weak, and in several cases *negative*, correlation
  with surfer count themselves (`primary_swell_height_ft` r=-0.074 p=0.011,
  `primary_swell_period_s` r=-0.067 p=0.022, `consistency_wave_count`
  r=-0.111 p=0.0001, `energy_offshore_kj` r=-0.091 p=0.002;
  `energy_nearshore_kj`/`surf_min_ft`/`surf_max_ft` not significant). So
  there's no stronger wave-based predictor hiding behind `rating_value` —
  the underlying wave signal itself doesn't drive crowd size positively
  in this data. All effect sizes are small (r² well under 2%); statistical
  significance here is mostly a large-n (1160) effect, not a strong
  practical driver. Logged as an open question in `model_and_feature_ideas.md`
  (possible confounders: weather, season, day-of-week not yet controlled
  for) rather than treated as a settled causal finding.

### Fog-forecast research: Open-Meteo forecast API vs. archive API (2026-08-28)

Joel asked whether we have a working image-based fog classifier to use as
a predictor, and suggested a non-Surfline fog forecast paired with it,
noting Surfline itself rarely calls fog — confirmed: `weather_simple` has
only 4 `FOG` rows out of 1160 (0.3%).

- No image-derived fog predictor exists — the image-quality gate's
  `foggy_or_blurred` flag only skips detection, it was never stored as a
  model feature (and can't be: a skipped frame has no `surfer_count` to
  predict). `real_humidity_pct` (Open-Meteo archive/ERA5) remains the only
  fog-related model feature, as a continuous proxy.
- Tested `api.open-meteo.com/v1/forecast` (forward-looking) directly
  against Pleasure Point's coordinates and compared it field-by-field with
  `archive-api.open-meteo.com/v1/archive` (already used for historical
  backfill). `relative_humidity_2m`/`cloud_cover`/`weather_code`/
  `surface_pressure` are continuous and present with real values on
  **both** endpoints (confirmed via live requests to both) — exactly the
  fields `real_humidity_pct` etc. are already built from, so per Joel's
  requirement (continuous, and available on both the historic and
  forecast side) no new boolean/class feature is needed here.
- `visibility` (meters) also appeared in the forecast response and reads
  as a more direct fog signal (~12,200m on foggy-looking morning hours vs.
  45,000+m on a clear afternoon) — but a live archive-API request
  confirmed `visibility` comes back `null` for every hour tested on that
  endpoint (ERA5 reanalysis doesn't diagnose it). Fails the
  both-sides-continuous requirement, so not pursued via this source.
- **Found a real bug in the process** (now in `bugs.md`): `predict_surf_count.py`
  never actually populates the `real_*` Open-Meteo features at live-
  prediction time — `get_surf_predictors.py`'s forward-looking pull is
  Surfline-only, so `build_feature_row()` silently leaves them `NaN` on
  every real prediction (no crash, since `HistGradientBoostingRegressor`
  handles NaN natively, but the validated fog/weather signal from training
  goes unused at inference time). Wiring in the forecast endpoint fixes
  this at the same time as adding genuine forward-looking fog signal — see
  `model_and_feature_ideas.md`.

### Live Open-Meteo forecast wired into predict_surf_count.py (2026-08-28)

Implemented the fix from the fog-forecast research above. New
`fetch_openmeteo_forecast()` + `merge_openmeteo_forecast()` in
`code/get_surf_predictors.py`: fetches `api.open-meteo.com/v1/forecast`
(same 5 fields — `temperature_2m`/`relative_humidity_2m`/`cloud_cover`/
`weather_code`/`surface_pressure` — as `backfill_openmeteo_weather.py`'s
archive pull) and merges the resulting `real_*` values into the same
`{local_hour: {field: value}}` dict `build_predictor_map()` already builds
from Surfline's endpoints, keyed identically (Open-Meteo already returns
local wall-clock time strings when `timezone` is passed, so no UTC-offset
math is needed the way `local_hour_key()` needs it for Surfline's raw UTC
epoch timestamps). Coordinates imported from `get_clips.LOCATION` (not a
third hardcoded copy, given the project's history with a coordinate bug).
Fetch is non-fatal on failure — same as every other endpoint in this file.

`build_predictor_map()` is shared by both `get_surf_predictors.main()`
(writes `surfline_predictors.csv`) and `predict_surf_count.py` (feature
rows) — verified the extra keys don't leak into `surfline_predictors.csv`
(its `CSV_HEADER`/`row_from_predictors()` only pull the original Surfline
fields, unaffected) and that `predict_surf_count.py`'s standardized
feature row now gets real, non-NaN values for all 4 `real_*` columns
(previously silently `NaN` on every live prediction).

### Fog/humidity checked as a predictor, found weak; tide and weekend/weekday confirmed as the strongest predictors (2026-08-28)

Followed up on the fog-forecast work above by directly checking how
explanatory `real_humidity_pct`/`real_cloud_cover_pct` actually are for
`surfer_count`, using `data/training_features.csv` (n=1175, 1160 after
dropping rows with missing numeric features):

- Pearson correlation with `surfer_count`: `real_humidity_pct` r=-0.075
  (p=0.0105), `real_cloud_cover_pct` r=-0.062 (p=0.0338) — statistically
  significant given the sample size but small (r² well under 1%).
  `real_temperature_f` (r=0.182) and `real_pressure_mb` (r=0.132) are
  noticeably stronger.
- Mean `surfer_count` by `weather_simple`: CLEAR=15.4 (n=1022),
  CLOUDY_OVERCAST=12.1 (n=92), RAIN=8.3 (n=57), FOG=5.0 (n=4 — too few
  rows to treat as reliable).
- GBT (`HistGradientBoostingRegressor`) permutation importance on a held-out
  test split: `real_humidity_pct` ranks 16th of 31 features,
  `real_cloud_cover_pct` ranks 15th. **`tide_ft` (0.603) and `is_weekend`
  (0.162) are the two strongest predictors by a wide margin** — the next
  closest is `hour_cos` (0.104), then `energy_nearshore_kj` (0.087). Fog/
  humidity/cloud cover is a real but minor signal in comparison; tide and
  day-of-week are the actual primary drivers of surfer count at this spot
  (Jack's, 38th St, Pleasure Point).

### Daily chart now forecasts tomorrow by default; detection image decoupled from forecast date (2026-08-28)

`plot_daily_prediction.py` previously defaulted `target_date` to *today*,
so the 7pm cron run just re-showed today's own forecast for its remaining
hours instead of anything forward-looking. Changed the no-`--date` default
to `today + 1 day` for the forecast chart/table, while the detection image
still always uses today's own ~8am crop (`detection_date`, independent of
the forecast date) — the two were previously the same `target_date`
parameter, which meant shifting the forecast date to tomorrow would have
broken the detection image (no crop exists yet for a future date).
`--date` still pins both to the same explicit date, for backfill/testing.

Refactored the per-hour quantile-model prediction into a shared
`predict_for_hour()`/`predict_nearest_hour()` closure in `main()` so the
detection image's "Predicted: ..." text is computed directly for its own
hour via `by_hour` (which covers today+tomorrow, `DAYS=2`) rather than
matched from the forecast chart's day-scoped DataFrame — the old matching
logic would have silently used the wrong day's prediction once the two
dates diverged. Verified live: forecast chart correctly shows tomorrow
(Aug 29) with dawn/dusk computed for that date, detection image still
shows today's (Aug 28) 7:56am crop with a "Predicted" figure now sourced
from today's own hour instead of tomorrow's.

Also changed detection-box/label color from red to lime green (`#9de35a`,
matching the dark theme's tide-line/wave-energy-bar color), same 0.75
alpha-blended transparency as before.

### `data/` reorganized into predictions/predictor_vars/reviews; new top-level analysis/ folder (2026-08-29)

Cleaned up `data/`, which had accumulated flat CSVs and inconsistently-named
review folders directly at its root as the project grew. New structure:

- `data/predictions/predictions.csv` (was `data/predictions.csv`).
- `data/predictor_vars/surfline_predictors.csv` and
  `data/predictor_vars/openmeteo_weather.csv` (were both directly under
  `data/`).
- `data/reviews/<name>/` for every human-review dataset, one subfolder per
  dataset with a name distinguishing it from the others (previously each
  had its own top-level `data/` folder with an inconsistent naming
  convention): `count_review/` → `reviews/count_60sec_var/` (renamed to
  reflect what it's actually reviewing — the frame-timing-variability
  60-second-clip study), `fog_review/` → `reviews/fog_quality/`,
  `model_review_50/` → `reviews/model_spotcheck_50/`.
- `data/training_features.csv` stays directly under `data/` — it's a
  derived join of the predictions/predictor_vars data, not raw source
  data itself.
- New top-level `analysis/` folder: each one-off analysis (not part of
  the scheduled pipeline) gets its own subfolder holding whatever mix of
  CSVs, charts, and the script(s) that produced them, instead of the
  previous scatter (CSVs/PNGs under `data/`, scripts under `code/`).
  Three so far: `analysis/frame_timing_variability/` (the 2026-08-27
  14-clip lag/averaging-window study), `analysis/hourly_variability_8to9am/`
  (the 2026-08-28 12-clip within-hour study, both the 5-frame sparse
  sample and the full 1-frame/second version), and
  `analysis/weekday_weekend_patterns/` (the weekday/weekend charts
  embedded in `README.md`).

Updated every literal path in `code/` that pointed at a moved file
(`detect_surfers.py`, `get_surf_predictors.py`, `backfill_openmeteo_weather.py`,
`backfill_tide.py`, `build_training_features.py` — 6 path constants total)
and fixed the moved analysis scripts' `sys.path`/`_PROJECT_ROOT`
calculations, since they're now one directory deeper (`analysis/<name>/`
instead of `code/`) — verified each of the four moved scripts still
imports `detect_surfers`/`get_cropped_frame`/`get_clips` from `code/`
correctly, and re-ran all four chart-producing scripts in place to confirm
they regenerate identical output at their new paths. `.gitignore` updated
to the new paths (kept as explicit per-file entries rather than
whole-folder ignores, since the `analysis/` and `data/reviews/`
subfolders also hold real, git-tracked `.py` scripts alongside their
gitignored data outputs). Nothing here was previously git-tracked except
the two `weekday_weekend_*.png` files (moved with `git mv` to preserve
history) and `README.md`'s references to them, which were updated to the
new `analysis/weekday_weekend_patterns/` path.

### New code/train_model.py replaces detect_surfers_v2.ipynb as the model-retraining path (2026-08-29)

While investigating what's needed to rebuild the detector (see the
`model_out/yolov8s.pt` path-mismatch finding above), decided the training
notebook was better as a proper script — matches how the rest of the
pipeline works, and makes it a real one-command entry point for whenever
there's a new or larger CVAT annotation export to train on, rather than
something to click through cell-by-cell.

`code/train_model.py` reimplements the notebook's three real stages
(COCO tiling, COCO→YOLO conversion, YOLO fine-tune + validation) as
functions with a CLI. Two things it does differently from the notebook,
both deliberate:

- Tile dimensions (`TILE_W`/`TILE_H`/`STEP_X`/`NUM_TILES`) are imported
  directly from `detect_surfers.py` instead of being re-hardcoded, so
  training tiling can never silently drift out of sync with production
  inference tiling the way two independent copies could.
- Each run writes to fresh, dated output folders
  (`cvat_out_coco/splits_tiled_<run-name>/`, `cvat_out_yolo_rebuilt_<run-name>/`,
  `model_out/<run-name>/`) instead of overwriting the current production
  training data/weights in place — refuses to proceed if a run-name's
  output folders already exist, unless `--force` is passed. Nothing
  production-facing changes until `MODEL_PATH` is manually pointed at the
  new weights, after reviewing the printed validation metrics.

Verified the tiling + COCO→YOLO conversion stages are correct by running
them against the current `data/cvat_out_coco/splits/` export into a
throwaway run-name and diffing the output against what's on disk today:
tiled image/annotation counts matched exactly (128/60/40 images,
1268/356/188 annotations, same as the notebook's original run), and a
sample of generated YOLO label `.txt` files were byte-identical to the
existing `cvat_out_yolo_rebuilt/labels/`. One real discrepancy found and
fixed: the notebook's source cell wrote `data.yaml`'s class name as
`'Surfer'`, but the actual file on disk today reads `'surfer'` (lowercase)
— matched the script to the current on-disk convention rather than the
stale notebook source (no functional effect either way, single-class
model, purely a label string). Did not run the full training stage
(would take real compute time for no additional verification value beyond
what `ultralytics`'s own training loop already does).

Also attempted to fix the `yolov8s.pt` path directly in the notebook's
training cell via a notebook-editing tool — that stripped the cell's
stored output, which was the *actual* historical training log (real
per-epoch losses, model summary, final metrics — the source
`plot_daily_prediction.py`'s `DETECTOR_PRECISION`/`DETECTOR_RECALL`
constants cite as "actual training log"). Reverted immediately via
`git checkout`; the notebook is untouched except its `docs/PROJECT_FILES.md`
description being corrected to point future readers at `train_model.py`
instead.

`data/cvat_out_coco/splits/`, `cvat_out_coco/splits_tiled/`,
`cvat_out_yolo_rebuilt/`, and `model_out/20251013/` are all currently
git-tracked (864 files, ~184MB for `model_out/20251013/` alone) — an
existing convention `train_model.py`'s future dated output folders would
also follow if/when a retrained model is adopted, but nothing about
committing new run folders is automatic; that stays a deliberate decision
each time.

### Fixed: README's detection image disappeared entirely between local_pipeline.sh runs (2026-08-29)

Reported by Joel: the detection image was missing from the GitHub README.
Root cause was the previous day's fix (forecast defaults to tomorrow,
detection stays on today) — `find_nearest_hour_crop()` only ever searched
`detection_date` itself (usually "today"). `local_pipeline.sh` runs twice
a week, not daily, so on any day it hasn't run yet, no crop exists for
"today" and the whole detection section vanished from README even though
`data/charts/latest_detection.png` from a previous day was still sitting
on disk, valid and useful.

Fixed `find_nearest_hour_crop()` to search backward through up to 7 days
before falling back to nothing, so it now always shows the most recent
available detection image instead of disappearing between pipeline runs.
Verified live: with `local_pipeline.sh` last run 2026-08-28, today's
(2026-08-29) `plot_daily_prediction.py` run correctly fell back to and
found the 8/28 crop.

Caught and fixed two knock-on bugs while making this change:
- The dated output filename used the search-anchor date
  (`detection_date`) instead of the crop's actual date, so a
  fallback would save as e.g. `detection_2026-08-29.png` while
  containing an 8/28 image. Now named from the row's real `date`.
- The "Predicted: ..." text's live-forecast lookup
  (`predict_nearest_hour`) was also keyed on the search-anchor date
  rather than the crop's actual date — on a fallback to a past day, it
  would have silently shown *today's* live forecast prediction next to
  an *older* day's detection image, a real mismatch. Now keyed on the
  crop's actual date; correctly prints "not available for this hour"
  when that date has no live forecast entry (as any past date won't),
  rather than showing a wrong number.

### Real human count vs. detector: 49 actual vs. 27/28 detected on a foggy frame (2026-08-29)

Joel was in the water at ~7:30am on 2026-08-29 and asked for a detection
image to compare against his own count. Pulled the nearest real clip
(7:29am), ran it through the actual production crop + detect pipeline
(not a simplified version), and got 28 surfers on the primary frame /
27 on the production 3-frame average (`crop2026-08-29_07-29-00.jpg`).
Joel counted 49 in the same (somewhat foggy) image. Recorded 49 as
`human_count` on that row in `predictions.csv`.

Zoomed into the raw crop vs. the boxed version to see where the gap came
from: surfers sitting further out in flatter water were mostly boxed
correctly, but a whole line of small dark figures sitting in or right
against the whitewater/breaking-wave foam had almost no boxes on them —
a visually clear, consistent pattern across the width of the frame, not
scattered/random misses. Logged as a new open item in `bugs.md`, linked
to the existing "two-step candidate-then-verify detection" feature idea
in `model_and_feature_ideas.md` (lower confidence threshold specifically
in candidate-blob regions) — this is a concrete real example of exactly
the failure mode that idea was meant to address. Single data point so
far; worth checking whether the pattern holds on other foggy/whitewater-
heavy frames before investing in a fix.

### Refined the 2026-08-29 undercount breakdown; started a two-agent blob-detection experiment (2026-08-30)

Joel refined the miss breakdown on `crop2026-08-29_07-29-00.jpg`: of the
gap between 27/28 detected and 49 actual, 7 were missed in the
whitewater band and 9 were missed in flatter water above it — all 9
prone (lying flat, paddling), a distinct failure mode from the
whitewater-contrast one. Logged the posture-classification idea
separately in `model_and_feature_ideas.md` (filed under Feature Ideas,
not Model Ideas, since it's about the detector — Model Ideas in that doc
is specifically the count-*prediction* model).

Started two background agents to evaluate the "two-step candidate-then-
verify detection" idea from `model_and_feature_ideas.md` — Agent A
establishes the naive-baseline cost of just globally lowering
`CONF_THRESH` (real precision/recall/F1 at 0.10/0.12/0.15 vs the current
0.195, on the real tiled val set at `data/cvat_out_coco/splits_tiled/val/`);
Agent B implements and evaluates the actual candidate-blob approach
(classical CV blob detection for dark-blob-on-smooth-background
candidates, then a targeted lower-threshold YOLO rescan only in those
regions), same real val set, same metrics, so the two can be compared
directly. Both explicitly instructed not to modify the repo, not to
retrain, not to commit, and to report only real computed numbers — no
fabricated stats. Results pending as of this entry; will be logged here
once both report back.

### Two-step candidate-blob experiment results: dead end (2026-08-30)

Both agents reported back with real numbers against the tiled val set
(`data/cvat_out_coco/splits_tiled/val/`, 60 tiled images, real GT boxes).

**Agent A (naive global threshold lower)**: precision/recall/F1 at
several thresholds vs the production 0.195:

| Threshold | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|
| 0.195 (production) | 0.863 | 0.802 | 0.831 | 38 | 59 |
| 0.15 | 0.859 | 0.815 | 0.837 | 40 | 55 |
| 0.12 | 0.844 | 0.819 | 0.831 | 45 | 54 |
| 0.10 | 0.839 | 0.822 | 0.831 | 47 | 53 |

Lowering the threshold to 0.10 buys back ~2 points of recall at the cost
of a ~24% increase in false positives (38→47). On the real motivating
frame (`crop2026-08-29_07-29-00.jpg`), box count barely moved (28→29 at
conf=0.10) and the extra box did not land in the whitewater band — the
model isn't suppressing candidates there even at conf=0.10, it's simply
not proposing them.

**Agent B (actual candidate-blob two-step)**: local-background-
subtraction blob detection (median-blur background estimate, size-
filtered 3-48px × 6-30px, local-smoothness-gated), YOLO rescan at
conf=0.10 in flagged candidate windows, merged via the same production
NMS. Real result: F1 0.819→0.762 (worse than baseline), recovering only
**+1 true positive out of 356 real GT boxes** while adding 55 more false
positives (62→117) — confirmed not a tuning artifact via a 5-point
parameter sweep (best alternate config: F1=0.784, still below baseline).
On the real frame: 4 extra boxes, all 2-7px (well under real surfer box
size), none corresponding to an actual surfer on visual inspection —
3 of 4 clustered near the known tree-bough false-positive zone.

**Root cause, structural not tunable**: the candidate detector's premise
— a missed surfer sits against a locally *smooth* background — directly
contradicts the whitewater-band failure mode it was meant to fix.
Whitewater is high-variance foam texture by definition, so the same
smoothness gate that's supposed to exclude foam-texture false positives
also excludes real surfers sitting in the foam. This is a structural
mismatch, not a parameter-tuning problem — confirmed by the sweep finding
no configuration came close to baseline F1.

**Conclusion**: closing this angle for the whitewater-contrast problem.
Both approaches (naive threshold, candidate-blob) cost meaningfully more
false positives than the recall they buy back, and neither one recovers
detections in the actual region that motivated the experiment. Logged
the untried alternative (motion/optical-flow-based candidate detection,
since whitewater moves coherently with the wave while a surfer's head
doesn't) in `model_and_feature_ideas.md` for future consideration — not
attempted this round.

### Round 2: tested (and disproved) the smooth-water hypothesis for the two-step approach (2026-08-30)

Joel's hypothesis after round 1: the two-step method failed specifically
because it was tested against whitewater (a structural conflict with the
smoothness gate) — it should work on undercounts in smooth, non-
whitewater water instead. Resumed both agents against real data to test
this directly: the earlier 50-image human spot-check
(`data/reviews/model_spotcheck_50/review_counts.csv`) has 12 rows where
`my_count` (human) exceeds `model_count`, two of them large and
explicitly noted as smooth water — `crop2026-08-03_10-02-00.jpg`
(model=3, actual=30) and `crop2026-08-09_07-29-00.jpg` (model=19,
actual=46) — plus several explicitly-textured/prone-surfer cases used as
negative controls.

Agent B (two-step) found and fixed a real methodological bug in its own
evaluation first: its earlier predictions ran YOLO on in-memory arrays,
but production always predicts from a written temp JPEG file, and the
two give meaningfully different results on some tiles (one real example:
7 boxes from an array vs 12 from the file). Fixed by routing every
prediction through the same file round-trip production uses; re-verified
baseline now reproduces `review_counts.csv`'s real `model_count` almost
exactly, and the round-1 val-set conclusion held (F1 0.820 baseline vs.
0.769 two-step, consistent with the original finding — not affected by
the bug).

**Result on the two flagship smooth-water cases: zero new boxes from
two-step, on both.** An ablation with the smoothness gate fully disabled
also produced zero rescued boxes — ruling out gating as the bottleneck.
Raw inference at conf=0.05 (vs production 0.195) barely moved box counts
(3→4, 23→25 pre-filter): the trained model simply never proposes a
candidate at these locations, at any confidence, confirming this isn't a
threshold or gating problem at all — in smooth water OR whitewater.
Across the other 10 spot-check images, two-step did add boxes, but
inspection showed the large majority (53 of ~57 new boxes) were
duplicate sub-boxes landing inside an already-detected surfer's box, not
real recoveries — a real risk of count inflation, not just a null
result. Naive threshold-lowering (Agent A) showed the identical pattern
on the same two flagship images (3→4 and 19→20 boxes against 30/46
actual) — confirming this isn't specific to the candidate-blob method
either.

**Conclusion: the smooth-water hypothesis is disproved by direct test.**
Water texture (whitewater vs. smooth) isn't the real differentiator —
fog/low-contrast conditions appear to suppress the model's features on
certain surfers regardless of background, a representation-level gap no
inference-time threshold or candidate-region trick can fix. This raises
the bar for the whole two-step research angle: a real fix likely needs
better/more training data for foggy, low-contrast conditions (see
`code/train_model.py`, the retraining path), not further inference-time
engineering. Updated `model_and_feature_ideas.md`'s "Two-step
candidate-then-verify detection" entry with the full round-2 numbers and
verdict.

### Found and fixed why GitHub stopped updating: an uncaught network exception silently killed a whole daily_chart.sh run (2026-09-03)

Joel noticed GitHub hadn't been updating. `git log` showed local and
origin were actually in sync as of the 2026-09-02 auto-commit — so it
wasn't a push failure. Diffing `data/daily_chart.log`'s
"starting"/"complete" markers across recent days found the real gap: the
2026-08-31 19:00 run crashed with an uncaught
`requests.exceptions.ConnectionError` (DNS resolution failure —
`services.surfline.com` unreachable, machine likely offline/asleep at
that exact moment) and never got anywhere near its git commit/push step,
because `get_surf_predictors.py`'s `build_predictor_map()` only caught
`requests.exceptions.HTTPError` around each Surfline endpoint fetch —
and `ConnectionError` is a sibling exception, not a subclass of
`HTTPError` (verified directly: `issubclass(ConnectionError, HTTPError)`
is `False`; `issubclass(ConnectionError, RequestException)` is `True`).
So a transient network hiccup propagated all the way up through
`main()` uncaught, and `daily_chart.sh`'s `set -e` killed the whole
script right there — no chart, no README update, no log marker beyond a
raw traceback, and no alert of any kind (unlike `get_clips.py`'s
auth-failure email pattern). Runs on 09-01 and 09-02 succeeded normally
afterward, so this was a single silently-skipped day, not an ongoing
failure — but a real gap with no visibility until someone happened to
check the log.

Fixed `build_predictor_map()`'s except clause to catch the broader
`requests.exceptions.RequestException` (matches the pattern
`fetch_openmeteo_forecast()`'s error handling already used, a few lines
below — that one was already correct). Also hardened `daily_chart.sh`
itself: wrapped the python invocation so a future failure of any kind
logs an explicit grep-able `ERROR: ... chart NOT generated` line instead
of silently dying via `set -e` with nothing but a bare traceback —
directly informed by how much manual log-diffing it took to find this
one. Verified the fix is real (not just plausible) by checking the
exception hierarchy directly, then ran `daily_chart.sh` manually to
confirm it completes normally and catches GitHub up immediately rather
than waiting for tonight's cron — pushed successfully
(`e83fd5a`, forecast for 2026-09-04). Detection image still shows
2026-09-01 (last local_pipeline.sh success) — expected, not a bug; the
scheduled clip run was due later that same evening.

### Added retry-with-backoff so a short home-internet outage recovers same-evening (2026-09-03)

Joel confirmed the 2026-08-31 outage was his home internet being down,
and asked for resilience to that specific case rather than only relying
on the next day's cron. Two more fixes, same root cause as the one
above:

- `get_surf_predictors.py`'s `fetch()` already had a 3-attempt retry
  loop, but it had the identical narrow-exception bug —
  `except requests.exceptions.HTTPError` doesn't catch the
  `ConnectionError`/`Timeout` a real connectivity failure raises, so the
  retries never actually fired; the first attempt would propagate
  immediately. Broadened to `RequestException`, verified the same way
  (`issubclass(ConnectionError, RequestException)` is `True`).
- `daily_chart.sh` now retries the whole `plot_daily_prediction.py`
  invocation up to 4 times with increasing delays (0, 5, 15, 30 min —
  ~50 min total window) before giving up for the day. A short-to-medium
  home-internet blip (the common case) now recovers within the same
  evening instead of waiting a full 24h for the next scheduled run;
  longer outages still fall back to that next-day retry as before, no
  regression there. Verified the bash retry/break logic in isolation
  with a simulated fail-fail-succeed sequence before trusting it, and
  reran `plot_daily_prediction.py` directly to confirm the broadened
  `fetch()` exception handling doesn't break the normal (network-up)
  path.

### Human validation of frame-spacing accuracy (2026-09-04)

Joel filled in `data/reviews/count_60sec_var/review_counts.csv` with real
counts (70 usable points across 7 clips; the 8th, `05_50`, was fogged
throughout with lens condensation, unusable) and added a `notes` column.
This was the pending piece from the 2026-08-28 frame-timing variability
study — that study found wider-spread frame averaging cut the detector's
own noise, but only measured self-consistency (stdev), not real accuracy.

Wrote `analysis/frame_timing_variability/validate_against_human_counts.py`,
matching Joel's human counts against the model's already-computed
per-second counts (`frame_variability_analysis.csv` has every second
0-62 for all 14 clips) for several real frame-selection strategies —
real numbers, no re-running detection needed:

| Strategy | MAE | Bias | RMSE | std(err) |
|---|---|---|---|---|
| single frame | 1.24 | -0.36 | 1.74 | 1.72 |
| k=3, tight (~2s, today's production) | 1.18 | -0.45 | 1.54 | 1.49 |
| k=3, spread (30s) | 1.14 | -0.35 | 1.54 | 1.51 |
| k=5, spread (30s) | 1.12 | -0.40 | 1.51 | 1.47 |
| k=5, wide (58s) | 1.30 | -0.39 | 1.60 | 1.56 |
| k=10, wide (58s) | 1.20 | -0.38 | 1.49 | 1.45 |

**Real finding: every strategy undercounts by roughly the same amount
(~0.35-0.45 mean bias) regardless of averaging window — wider/more-frame
averaging mainly reduces variance (std(err) 1.72→1.45-1.56), not the
systematic bias.** This is the expected statistical behavior (averaging
narrows spread around a mean, it doesn't move the mean toward truth) but
is a real, direct answer to the open question: the accuracy gain from
wider spread is real but modest (best MAE 1.12 vs. single-frame 1.24,
~10%), and going wider than ~30s stops helping (k=5@58s is worse than
single-frame on MAE, though still lower std(err)). Logged full numbers
and the practical takeaway (worth a modest default change, but doesn't
fix the underlying undercount bias — that needs the model-side fixes
already logged, not frame-averaging tuning) in
`model_and_feature_ideas.md`. n=70 across 7 clips — real but modest
sample size, numbers are directional.

### Removed the HAR-based predictor backfill script (2026-09-05)

Removed `code/backfill_predictors_from_har.py` — the HAR-parsing
alternative to `backfill_historical_predictors.py`'s token-based live
requests. Not used in practice; `backfill_historical_predictors.py`
covers the same real need. Also dropped the "personal account session
token" detail from README.md and PROJECT_FILES.md's descriptions of
`backfill_historical_predictors.py` — public docs don't need to spell
out exactly what kind of credential a manual one-off script uses.

### Training-data-expansion plan: Phases 1 and 3 implemented (2026-09-05)

Started implementing the training-data-expansion plan (see
`/Users/jfs-m3/.claude/plans/dazzling-rolling-lemon.md` for the full
plan — the current CVAT-labeled set is only 57 images from 5 days in
Jul-Aug 2025, zero overlap with the actual automated pipeline or any
2026 data, which is the real root cause behind several accuracy findings
logged this month).

**Phase 3 (`train_model.py` multi-class readiness)**: `coco_to_yolo()`'s
`data.yaml` template hardcoded `nc: 1` / `names: ['surfer']`; now derives
both from the COCO export's actual `categories` list (sorted by id),
with a hard error if the three splits' category lists don't agree (an
inconsistent CVAT export, not something to silently paper over). Ready
for a future multi-class (e.g. posture) export with no further code
changes. Regression-tested against the current single-class export:
`nc: 1` / `names: ['Surfer']` (note: correctly reflects the COCO json's
actual capitalized name now, vs. the old hardcode's lowercase `'surfer'`
— purely cosmetic, no functional effect on a single-class model), and
tiled counts still match exactly (128/60/40 images, 1268/356/188
annotations) — no regression in tiling/conversion.

**Phase 1 (`code/select_labeling_candidates.py`)**: produces
`analysis/training_data_expansion/labeling_candidates.csv`, combining
an error-driven tier (top 15 of 38 usable `model_spotcheck_50` rows by a
count-weighted score, `|pct_diff| x human_count` — capping was needed
because uncapped, all 38 usable rows got included regardless of how
small the miss was, starving the gap-fill tier) with a gap-fill tier (42
images sampled from `training_features.csv`, quota-weighted to
oversample underrepresented months/tide-tails/high-count/RAIN-FOG
buckets, excluding anything already in the current CVAT export). Real
run output: 57 total candidates (matching the existing set's size, per
Joel's scope call), months 3/5/7/8/10/11/12 represented (vs. only Jul/Aug
in the current CVAT set), count buckets roughly balanced (11/13/11/10/12
across the 5 buckets vs. the full corpus's heavy skew toward low counts),
tide tails and FOG/RAIN meaningfully oversampled relative to their real
base rates. Every one of the 57 candidate filenames verified to exist on
disk. Output CSV is a starting shortlist for Joel to review/prune before
CVAT upload, not an auto-decision.

Phases 2 (posture attribute + retro-tagging the existing 57), 4 (merge +
stratified re-split), and 5 (retrain + evaluate) remain — 2 and part of 4
depend on Joel's manual CVAT labeling pass.

### Inventoried all CVAT export copies; built a reimport package for retro-tagging (2026-09-05)

Joel wanted to start Phase 2 (posture attributes) with the existing 57
images, but asked first what all the CVAT-related copies in the project
actually are and whether any are redundant — real question, not
previously documented anywhere. Verified directly (not assumed):

- `archive/data/cvat_out_dataset_2025_09_24_coco 1.0.zip` (COCO, 57
  images, one flat `instances_default.json`) has the exact same 57
  images as `data/cvat_out_coco/splits/` — diffed the filename lists,
  byte-identical. Genuinely redundant with what's in `data/`.
- `archive/data/cvat_out_yolo_detect_1.0.zip` (YOLO, 57 images, untiled,
  single flat "train" folder) is also redundant content-wise, AND — more
  importantly for this task — confirmed that YOLO's `.txt` label format
  has no field for attributes at all (a real line is just
  `class x_center y_center width height`), so neither this zip nor
  `data/cvat_out_yolo_rebuilt/` can ever carry posture data regardless of
  redundancy. COCO format's `attributes` dict (already populated with
  CVAT's default `occluded`/`rotation` keys in every existing annotation)
  is the only viable path — confirmed present and identical in both the
  COCO zip and `data/cvat_out_coco/splits/`.
- Established `data/cvat_out_coco/splits/` (COCO, matches what actually
  trained the current model) as the source of truth to work from, not
  either archived zip.

The original CVAT task for these 57 images no longer exists (deleted
after the original export), so a fresh CVAT task is needed to add the
posture attribute. New `code/prepare_cvat_reimport.py` merges the three
split files back into one flat COCO export matching CVAT's own export
layout exactly (`annotations/instances_default.json` + `images/default/`)
— verified the splits are a clean, non-overlapping partition first
(image ids 1-57, annotation ids 1-1451, zero collisions across
train/val/test, so no id-remapping was needed). Real run: 57 images,
1451 annotations merged with no loss, written to
`data/cvat_out_coco/reimport_existing_57.zip` (gitignored, regenerable).
Script prints the concrete next steps: create a CVAT task, add a
`posture` (standing/sitting/prone/unknown) attribute to the `Surfer`
label, import this zip's boxes via CVAT's "Upload annotations" (COCO
1.0), tag each of the 1451 boxes, export.

Joel didn't have a CVAT project set up yet and asked whether the
instructions actually matched the current CVAT Online product rather
than general/possibly-stale knowledge — fetched the real current docs
(docs.cvat.ai) and pricing page to verify rather than guessing:

- CVAT Online organizes as **Project → Task → Job**; labels and their
  attributes live at the Project level and are inherited by every Task
  under it — the original instructions skipped straight to "create a
  task," missing this. Updated to create the Project first (defining
  `Surfer`'s `posture` attribute there), so a later second task for the
  new gap-fill/error-candidate images (Phase 1's output) inherits the
  same attribute without redefining it.
- **Free tier limits, confirmed from the real pricing page**: 1 project,
  3 tasks, 1GB storage. Fits comfortably (57 images ≈ 2.3MB; the ~57
  Phase-1 candidates would be similar) with room for a 3rd task later if
  needed.
- **Free tier task-dataset export is "annotations only" — no images
  bundled in the export zip.** Not a problem here since every source
  image already exists locally; noted in `prepare_cvat_reimport.py`'s
  printed instructions that the future Phase 4 merge will match exported
  annotations back to local files by filename rather than expecting
  images inside the CVAT export.

Updated `prepare_cvat_reimport.py`'s printed next-steps to reflect all
of this.

### README Exploratory Findings: moved interp text out of the charts, added per-month weekend ratio finding (2026-09-07)

Reworked the weekday/weekend charts and their README section:

- `analysis/weekday_weekend_patterns/plot_daily_counts.py` no longer
  bakes interpretation bullets into the PNGs (removed the separate
  gridspec text-panel below each chart) — that text now lives as real
  prose in README.md instead, split into two `####` subsections
  ("Weekday vs. Weekend" and "Daily Mean Count Kernel Density Estimate
  (KDE)") under the existing "Exploratory Findings" section.
- Monthly bar chart now shows std-dev error bars per bar (`errorbar="sd"`
  in `sns.barplot`), making within-month weekday/weekend spread visible
  directly on the chart rather than only in prose.
- New first bullet, replacing the old "no clear seasonal trend" one:
  the weekend-to-weekday ratio varies by month — computed real per-month
  ratios directly (`weekend_mean / weekday_mean` per calendar month):
  Oct 2025 1.55x, Nov 2025 1.98x, Dec 2025 1.51x, Mar 2026 1.18x, May
  2026 1.16x, Jul 2026 1.17x, Aug 2026 1.48x. Genuine range 1.16x-1.98x,
  not a flat effect — some months show a much more pronounced weekend
  effect than others. Flagged that several calendar months are still
  completely unrepresented (see the 2026-08-30 training-data-gap
  findings above), so whether this pattern holds needs more months of
  data before treating it as settled.

### Daily prediction chart redesigned: continuous 10-90% fan, wave-energy bars removed, "How to Read" section (2026-09-07)

Reworked `code/plot_daily_prediction.py`'s main chart per Joel's request:

- **Removed wave-energy bars** entirely (the purple/lime bars along the
  bottom).
- **Replaced the fixed 33%/66% quantile bands with a continuous 10-90%
  prediction-interval fan.** Fits 9 real GBT quantile models
  (`FAN_LEVELS = [0.10, 0.20, ..., 0.90]`, median at 0.50) instead of the
  old 5 (0.17/0.335/0.5/0.665/0.83) — a real, verified cost increase
  (9 vs 5 quantile-model fits per run) but still well within the daily
  cron's time budget. At render time, interpolates between the 9 fitted
  quantiles at each hour (`np.interp` across 41 finer levels) and draws
  40 thin stacked `fill_between` bands with alpha peaking at the median
  and fading toward the 10%/90% edges — a real continuous-looking
  gradient built from actual model output, not a stylistic approximation
  with made-up shading. Verified visually: smooth center-to-edge fade,
  no banding artifacts at normal viewing size.
- **Side table** now shows the 10th-90th percentile ("80% Range")
  instead of the old 33% range, matching the new fan.
- **Y-axis** now scales off the day's max 90th-percentile value (was
  83rd) with the same 1.18x headroom margin, so high-count days' full
  upper band stays visible.
- **Detection image's "Predicted: ..." text** updated to the same 80%
  range (10th-90th) for consistency.
- **New "How to Read the Daily Chart" section in README.md**, placed
  right after the `DAILY_CHART_END` marker (outside the auto-regenerated
  block, so it survives daily overwrites) explaining every visual
  element, and explicitly distinguishing *prediction interval* (the
  correct term — uncertainty around one future observation) from
  *confidence interval* (uncertainty around an estimated average) since
  Joel asked for the concept explained, not just labeled. Prominently
  restates the real calibration finding (nominal 80% coverage, actual
  ~65-67%, already documented elsewhere in this file) right where a
  reader would need it, not just buried in the existing Caveat line.

### Added detector training-metrics chart; reordered README sections (2026-09-07)

Joel asked for a visualization of training loss + precision/recall.
Clarified this is really the YOLOv8 *detector's* territory (epochs,
precision/recall), not the surf-count GBT *prediction* model (a
regression model — no epochs in the same sense). Found the real data was
already sitting unused: `data/model_out/20251013/train/runs/detect/train13/results.csv`,
60 real per-epoch rows (train/val loss + precision/recall/mAP50/mAP50-95),
and Ultralytics had already auto-generated a `results.png` from it —
just in a light background that didn't match the site's dark theme, and
never linked from anywhere in the docs.

New `analysis/detector_training_metrics/plot_training_metrics.py`
restyles that same real data (10-panel grid: 3 train losses + precision +
recall on top, 3 val losses + mAP50 + mAP50-95 on bottom, aqua/lime dark
theme, 5-epoch rolling-mean overlay) — no re-training, no new numbers,
just making already-real data visible in the project's own style. Final
epoch values print/render exactly matching `plot_daily_prediction.py`'s
existing `DETECTOR_PRECISION`/`DETECTOR_RECALL` constants (0.87843/0.80618),
confirmed as a sanity check. New "## Detector Training Metrics" README
section embeds it.

Also reordered README top-to-bottom: "Pipeline Scripts" (the detailed
per-script bullet list) moved from right after "What This Repo Does" to
after "Exploratory Findings" (end of the "Surfer Count Prediction Model"
section), so a reader hits the daily chart, its explainer, the detector
metrics, and the prediction-model findings before the more
implementation-detail-heavy script-by-script listing.

### Built the surf-count model's own calibration plot; found the documented "closer to 65% than 80%" figure is stale (2026-09-07)

Joel asked for a calibration/coverage viz for the surf-count GBT model
itself (as a complement to the detector training-metrics chart above,
which is detector territory — precision/recall/loss — not this
regression model's). New `analysis/surf_count_model_calibration/plot_calibration.py`
reuses the exact same pipeline `fit_quantile_intervals()` in
`code/fit_surfer_count_model.py` already uses (`load_and_prepare()`,
`train_test_split(test_size=0.2, random_state=42)`, `standardize()`,
`fit_quantile_model_robust()`) — fits all 9 of `FAN_LEVELS`' quantile
models, enforces monotonicity, and measures real empirical coverage on
the held-out test split for the four symmetric intervals derivable from
them (20/40/60/80%).

**Real result surprised**: the 80% interval measured **82.8% empirical
coverage** on today's data — not the ~65-67% figure documented on
2026-08-27 (this file, "quantile coverage 65.5%→65.1%") and repeated in
README's Caveat line and "How to Read the Daily Chart" section ever
since. The below-lower miss rate for that interval was only 0.4%
(target 10%), closely resembling the *symptom* of the original
degenerate-lower-quantile-model bug documented earlier this file (a
model that always predicts 0 can never be undershot). Treated this as a
real discrepancy needing verification before publishing anything, per
this project's standing "no fabricated stats" rule — not assumed to be
either number without checking:

- Re-ran the ORIGINAL, unmodified `fit_quantile_intervals()` directly
  (bypassing the new script entirely) — got the identical 82.8%/0.4%
  result, ruling out a bug in the new script's own monotonicity/interval
  logic.
- Inspected the raw q=0.10 model's predictions on the test set directly:
  real per-row variation (std ≈2.4, range up to ~11.4), not a flat
  constant — it passes the `fit_quantile_model_robust()` self-check
  (`train_std > 0.5`) and is using the already-corrected hyperparameters
  (`l2_regularization=0.0`, `max_depth=3`). So *not* a repeat of the
  original collapse-to-constant-0 bug — the model has real signal.
- Checked the real y_test distribution: **12.0% of test rows are
  genuinely `surfer_count==0`**, and the real empirical 10th percentile
  of y_test is exactly 0.0. A lower bound of 0 mechanically cannot be
  undershot (counts can't go negative), so a correctly-fit 10th-
  percentile model on this genuinely zero-inflated data will
  structurally show a near-0% below-lower miss rate — this is a real
  property of the data, not a sign of a broken model.
- The other three intervals (20/40/60%) don't show this pattern and
  instead run a few points *under* nominal (18% vs 20%, 36.1% vs 40%,
  51.1% vs 60%) — ordinary mild overconfidence, consistent with the
  general finding that this model's intervals aren't perfectly
  calibrated, just not in the direction the old 65% figure implied for
  the wide band specifically.
- Row count today (1164, post-drop) is nearly identical to the
  2026-08-27 measurement's, so the shift isn't explained by a much
  larger dataset. The most likely real explanation is the real-weather-
  backfill / daily-chart-automation work landed in between
  (`e8b7077`, after 08-27) changing which predictor columns and values
  feed `training_features.csv` — not confirmed with a diff, since
  `training_features.csv` is gitignored and no historical copy exists
  to compare against.

**Conclusion**: trusted the current, twice-independently-verified 82.8%
number as the real current state, over the stale 65-67% figure, and
updated README's Caveat and "How to Read the Daily Chart" text plus
added a new "Model Calibration" section with the plot and this
explanation — rather than either silently keeping the old (now
contradicted) number or silently overwriting history without saying so.
This is exactly the kind of surprising-metric situation the project's
working-preferences note about not trusting a metric without deeper
investigation is meant for, applied to this project's own prediction
model rather than the detector.

### Added a plain-language project intro to README (2026-09-07)

Joel asked for a high-school-reading-level explanation of the whole
project up top, for a reader with no CV/ML background — camera → still
images → trained object detector counts surfers → hourly counts feed a
forecast for later in the day. Per his request, the new intro doesn't
name the camera's data source; the rest of the README (env var names,
script descriptions, filenames) is untouched. Added as a new "What This
Project Does, In Plain Terms" section before the existing technical
paragraph, which is now labeled "Technical Overview" so both audiences
have a clear entry point.

### Shrunk calibration chart; trimmed README prose; scrubbed remaining brand mentions; wired up glossary/reference links (2026-09-07)

Follow-up round of README polish per Joel's feedback:

- `analysis/surf_count_model_calibration/plot_calibration.py`'s figure
  shrunk twice (8x8in → 4.8x4.8in → 4.0x4.0in at 150dpi = 600x600px,
  Joel's exact requested size); the in-plot annotation explaining the
  80% interval's floor effect was removed (it overlapped the trend
  line) since the same explanation already lives in prose in README's
  "Model Calibration" section.
- "How to Read the Daily Chart" shortened significantly — combined the
  gradient/side-table bullets (they show the same range two ways),
  cut the inline confidence-vs-prediction-interval explainer down to a
  link, and added 3 outbound links (`HOW_IT_WORKS.md#glossary`,
  `HOW_IT_WORKS.md#main-resources`, `#model-calibration`) instead of
  spelling everything out inline.
- "What This Repo Does" rewritten with more real technical depth (tile
  count and why tiling helps, why 3 frames not 1, real dawn/dusk vs.
  fixed clock times) since the new plain-language intro up top already
  covers the beginner-level version — this section no longer needed to
  duplicate that.
- Remaining prose mentions of the camera/data provider's brand name
  scrubbed from README (the earlier pass only covered the new intro
  paragraph) — reworded to "the camera provider," "the surf-forecast
  provider," etc. Left the literal env var names
  (`SURFLINE_CAMERA_ID`/`SURFLINE_ACCESS_TOKEN`/`SURFLINE_HISTORICAL_TOKEN`)
  and the `surfline_predictors.csv` filename untouched — renaming actual
  required config keys/filenames was out of scope for a wording change
  and would break `.env.example`/existing setups.
- Added new glossary entries to `HOW_IT_WORKS.md` (GBT, GLM, MAE,
  prediction interval vs. confidence interval + quantile regression) —
  that file already had a repo-wide glossary and a "Main resources"
  section with real YOLOv8/CVAT links, so new README terms/acronyms
  link out there instead of duplicating a second glossary in README
  itself.

### Added an "Object Detection" section to README; further readability pass (2026-09-07)

Third round of README feedback from Joel:

- New "## Object Detection: Model, Training Data & Tools" section
  (placed between "What This Repo Does" and "Surfer Count Prediction
  Model," i.e. right after the pipeline-mechanics section and before
  the forecast-model section) — a plain-language paragraph on what
  object detection is generally, then two subsections: "The Model:
  YOLO" (YOLOv8s specifics, why that variant, single-pass detection,
  the CPU/tiling connection) and "Training Data & Labeling: CVAT" (the
  real, verified numbers: 57 hand-labeled training images, 1,451
  annotations, split 32/15/10 train/val/test — counted directly from
  `data/cvat_out_coco/splits/instances_{train,val,test}.json` rather
  than assumed from memory). The existing "Detector Training Metrics"
  chart moved inside this section as its third subsection, near the
  end, per Joel's request.
- Stripped the `code/` folder prefix from every script reference in
  prose/bullets throughout README (kept it in the two literal runnable
  command blocks, and as the href in one markdown link) — added a
  one-line note at the top of "Pipeline Scripts" and "Surfer Count
  Prediction Model" that everything named there lives in `code/`,
  instead of repeating the prefix on every line.
- First-use acronym pass: GLM, GBT, and MAE now link to
  `HOW_IT_WORKS.md`'s glossary on their first appearance (in the
  `fit_surfer_count_model.py` bullet) rather than appearing unexplained;
  confirmed no raw ROI/NMS/IoU acronyms remain unspelled anywhere in
  README (checked via grep, not just visual scan).

### Fourth README round: deleted Pipeline Scripts, wrote steps 6-8, exact glossary anchors, caught a real auto-overwrite bug (2026-09-08)

Joel made several direct edits to README himself this round (a fuller
plain-language intro with a "why this matters" framing, a merged
"Technical Overview" replacing "What This Repo Does" with numbered
steps, richer captions on the two daily-chart images) and asked for:

- **Deleted "## Pipeline Scripts"** (the detection-pipeline script list)
  — redundant with the Technical Overview's step-by-step list and the
  Object Detection section. Added links to `HOW_IT_WORKS.md` and
  `PROJECT_FILES.md` at the end of "Surfer Count Prediction Model"
  instead, covering what that deleted section used to.
- **Wrote real content for Technical Overview steps 6-8** (left as
  placeholder text by Joel): predictor-data collection, the forecast
  model + its output, and the daily automated image/chart update to
  README — matching the style and detail level of steps 1-5.
- **Exact glossary anchors**: added `<a id="term-xxx">` to every entry
  in `HOW_IT_WORKS.md`'s Glossary and repointed every README glossary
  link (prediction interval, precision, recall, GLM, GBT, MAE, ROI) at
  its specific entry instead of the top of the glossary section. GitHub
  renders raw HTML anchor ids and honors URL fragments to another file
  in the same repo, so this works without needing to copy the glossary
  into README itself.
- **Found and fixed a real bug while checking flow**: Joel's new H4
  headers + descriptive captions on the two daily-chart images sit
  *inside* the `<!-- DAILY_CHART_START/END -->` markers, which
  `plot_daily_prediction.py`'s `update_readme()` fully regenerates every
  day — and that function still hardcoded the old H2 headers with no
  captions at all. Without a fix, the next scheduled `daily_chart.sh` run
  would have silently wiped out Joel's new captions and heading level.
  Updated `update_readme()`'s hardcoded template to emit H4 headers plus
  static caption text matching what Joel wrote, so the daily automation
  preserves them going forward. Two caveats on that fix, called out to
  Joel rather than decided silently: the caption text is now baked into
  every day's regeneration, so (a) the original caption's specific
  callout of "the wind sock at the bottom center of the photo" was
  dropped (that's a detail of one particular image, not something true
  of every day's `latest_detection.png`), and (b) "recently the
  predictions have been low compared to actual counts, so more images
  are being collected" was dropped from the forecast caption since it's
  a time-bound claim that would go stale baked into permanent template
  text — both are preserved verbatim if this file is checked at this
  commit, for reference.
- Also fixed two stale/broken bits found during the flow read-through:
  a cross-reference to the now-deleted "What This Repo Does" heading
  (repointed to "Technical Overview"), and a malformed
  precision/recall link in "How to Read the Daily Chart" that wasn't
  valid markdown (bracketed text with no URL, plus a dangling
  parenthetical after it) — rebuilt as two real links to their glossary
  entries.

### Explained the Detector Training Metrics charts panel-by-panel (2026-09-08)

Joel asked for the "Detector Training Metrics" section to actually
explain the 10-panel chart, not just caption it. Added a new glossary
entry to `HOW_IT_WORKS.md` for "Loss" (covering box/class/DFL loss
together, since YOLOv8 tracks all three and they're easiest to explain
as one concept) and rewrote the README section as 4 bullets matching the
chart's real 2x5 layout: top-row training loss (aqua), bottom-row
validation loss (aqua), top-row precision/recall (lime), bottom-row
mAP@0.5/mAP@0.5:0.95 (lime) — verified the row/column/color assignment
directly against `plot_training_metrics.py`'s `PANELS` list and its
`color = LIME if "metrics" in col else AQUA` logic rather than assuming
from memory, and against the rendered chart image itself for the actual
shape of each curve (the ~epoch 10-15 dip in precision/recall, the
~epoch 40 flattening). Also added a line explaining why mAP@0.5:0.95
(37.3%) looks so much lower than mAP@0.5 (84.4%) in the same caption —
stricter averaged IoU thresholds, not a worse model.

Separately noticed while re-reading: the README's daily-chart captions
(inside the auto-regenerated markers) still contain the wind-sock and
"recently predictions have been low" sentences that were trimmed from
`plot_daily_prediction.py`'s hardcoded template two commits ago — Joel
appears to have restored them by hand in the README directly. Flagged
to Joel rather than silently resolved either direction, since the
template and the live file now disagree and the next scheduled
`daily_chart.sh` run will overwrite whichever version is only in the
README.

### Surfline retired `forecasts/wave`; replaced with `surf` + `swells` (2026-09-09)

While checking how the comparable `crowdfactor` project talks to Surfline
(2026-09-08 repo-benchmarking work, see `model_and_feature_ideas.md`),
tested this project's own `REQUEST_HEADERS` against all 7 endpoints in
`get_surf_predictors.py`'s `ENDPOINT_PATHS`: six returned 200 and **`wave`
returned a plain nginx 404** on every parameter variant tried (days=1,
days=2, +intervalHours, spotId alone). Surfline removed it.

- **It had been failing silently.** `build_predictor_map()` catches the
  per-endpoint exception and continues without that endpoint (the correct
  behavior added 2026-09-03 for network outages), so the run completed and
  wrote *nulls* rather than crashing. Real impact in
  `surfline_predictors.csv`: all 13 rows on 2026-09-03 have null
  `primary_swell_height_ft`/`_period_s`/`_direction_deg` while `tide_ft`
  and `rating_value` on the same rows are fine; last date with real swell
  data was 2026-09-01.
- **`wave` supplied two different things, so it took two endpoints to
  replace**: `surf` (→ `surf_min_ft`/`surf_max_ft`) and `swells`
  (→ the `primary_swell_*` fields). Both are hourly, matching the old
  cadence.
- **Not a blind path swap — the subtle part.** The `swells` endpoint
  returns 6 fixed partition slots per hour, ordered by partition rather
  than by size, so `swells[0]` — exactly what the old code treated as
  "primary" — was nonzero in only **11 of 48** hours, while the
  max-height swell was nonzero in **48 of 48**. Just renaming the path
  would have written mostly-zero swell heights, which is *worse* than the
  nulls it replaced, since zeros read as real measurements downstream.
  New `primary_swell()` helper takes the max-height swell instead, with
  the reasoning recorded in its docstring so it doesn't get "simplified"
  back to `[0]` later. The retired `wave` branch is kept in
  `merge_into_by_hour()` (its list genuinely was size-ordered) so any
  already-saved response still merges identically.
- **Verified**: all 8 endpoints 200; `surf_min_ft`, `surf_max_ft`, and all
  three `primary_swell_*` fields 48/48 present and nonzero across the live
  forecast window; `primary_swell()` unit-checked against empty/None/
  all-zero/missing-key/None-height/junk inputs; new `surf`+`swells` path
  confirmed byte-identical to the old `wave` path on equivalent data; a
  real `get_surf_predictors.py` run completed and left the CSV unmodified
  (0 rows written — the 64 pending rows predate the forward-looking
  window, the known limitation, not a regression).
- **Not fixed**: the 13 already-written null rows stay null (`main()`
  skips filenames already present, and these endpoints can't serve past
  dates without the premium historical token).

### Nightly pipeline; predictor audit found the training table frozen 12 days (2026-09-09)

Joel asked to move clip collection to 9pm nightly, then audit what
predictor data is missing and whether it can be backfilled.

**Schedule.** Moved from twice a week to nightly, later in the evening.
Joel applies schedule changes himself, so the change was staged rather than
applied. The timing matters
for a specific reason now documented at the top of `local_pipeline.sh`:
Surfline's forecast endpoints are forward-looking only, serving today
and tomorrow but never a past date without a premium token, so a clip
gets predictors **only if the pipeline runs the same day it was
recorded**. On Tue/Thu, everything captured the other five days aged out
before Step 5 ever saw it.

**The audit found a bigger problem than the schedule.** Neither
`backfill_openmeteo_weather.py` nor `build_training_features.py` was in
any pipeline — both were manual-only. So:

- `openmeteo_weather.csv` was frozen at **2026-08-28**, 12 days stale.
- `training_features.csv`, which needs those `real_*` columns, was
  therefore also frozen at 2026-08-28 (1,179 rows).
- `plot_daily_prediction.py` calls `load_and_prepare()`, which reads
  `training_features.csv` — so **the daily chart had been retraining on
  a frozen table** while 161 new quality_ok rows piled up unused.

Fixed by adding both as Steps 6 and 7 of `local_pipeline.sh` (now 8
steps), each `|| log WARNING` so neither can fail the run and cost the
irreplaceable detection data. Both are full-rewrite/idempotent, so
running them nightly is safe. Ran them manually to catch up:
Open-Meteo +200 rows (through 2026-09-08, 0 unmatched, no nulls),
training features 1,179 → 1,219 rows.

**Remaining gaps, measured:**

| Gap | Rows | Cause |
|---|---|---|
| No Surfline predictors at all | 206 across 16 dates (2026-08-22 → 09-07) | Tue/Thu schedule vs. forward-only API |
| Null `surf_*`/`primary_swell_*` | 27 | the retired `wave` endpoint (fixed 2026-09-09) |
| Null `energy_*` | 15-17 | scattered, from 2026-07-23 |

The 206 missing dates map exactly onto the non-Tue/Thu days (2026-08-27
and 09-01 are the partial ones — the pipeline ran those days). Only 40
of the 161 newly-available rows made it into the training table for this
reason.

**What's backfillable, tested rather than assumed:**

- **Tide — yes.** NOAA CO-OPS (station 9413745, free, no auth) via the
  existing untracked `backfill_tide.py`. Checked against Surfline's own
  `tide_ft` on 888 overlapping rows: **r=+0.972, MAE 0.34 ft**, max
  divergence 1.46 ft. Same physical quantity. This matters more than
  everything else combined — `tide_ft` is the single strongest predictor
  (permutation importance 0.603).
- **Weather — yes, already done.** Open-Meteo archive, now automated.
- **Swell/surf — no, not safely.** Open-Meteo's marine archive is free,
  no-auth, and returned 240/240 complete hours for exactly the missing
  range, so availability isn't the problem — agreement is. Against
  Surfline on 615 overlapping hours: swell height **r=+0.43** (means
  4.45 vs 2.57 ft), swell period **r=-0.12** (essentially uncorrelated,
  slightly negative), direction **r=+0.26** with 60° MAE, surf height
  **r=+0.17**. Different models of different things (spot-transformed
  spectral partition vs. coarse offshore grid point). Writing these into
  the same columns would teach the model *which source produced a row*
  rather than real conditions — and the swell variables were already the
  weakest group (all |r|<0.11 with count). Not adopted.
- **Rating / energy / consistency — no free equivalent.** Surfline
  proprietary scores; only recoverable via the premium historical token
  (`backfill_historical_predictors.py`).

### Premium token verified good; historical `swells` slot-ordering is worse than live (2026-09-09)

Joel asked whether the premium token was stale, noting
`SURFLINE_HISTORICAL_TOKEN` and `SURFLINE_ACCESS_TOKEN` are the same
value (confirmed: both present, both 40 chars, identical).

**Not stale.** `forecasts/rating` with `start=2026-08-22&days=3` and an
`x-auth-accesstoken` header returned HTTP 200 and 72 real records for
that past date — a 400 would have meant expired/invalid/non-premium.

**All 8 endpoints work historically**, including the `surf` and `swells`
that replaced the retired `wave` earlier the same day — previously
flagged in `bugs.md` as unverified against dated requests, now exercised
for real (72 records each; tides 85, being finer-grained).

**The finding worth keeping**: the `swells[0]` trap is *worse* on the
historical endpoint than the live one, in a way that would have been
easy to miss. Live, slot 0 is frequently an empty partition (nonzero
only 11/48 hours) — an obvious failure, since it writes zeros.
Historically, slot 0 is *always* populated (72/72 nonzero), which looks
correct — but it is **not the dominant swell**: it differed from the
max-height swell in **62 of 72 hours**, understating it several-fold
(0.72ft in slot 0 where the real primary was 3.43ft; 0.79ft vs 4.59ft).
A slot-0 read would therefore have written plausible, non-null,
systematically ~5x-too-small swell heights across the entire backfill —
the kind of wrong data that survives review precisely because it doesn't
look broken. `primary_swell()`'s max-by-height selection is required on
both endpoints, for opposite-looking reasons.

Also corrected in passing: a throwaway label printed during this check
asserted the historical list "IS size-ordered," which its own numbers
(62/72 mismatches) contradicted — noted here rather than left standing,
since the earlier `wave`-endpoint entry in this file does still describe
that (now-dead, untestable) endpoint's list as size-ordered.

### Full-history swell re-backfill: closed every predictor gap, and a real swell signal appeared (2026-09-10)

Ran `backfill_historical_predictors.py --start 2025-10-11 --end 2026-09-08
--chunk-days 7 --force` (48 chunks, 384 requests, ~2 hours) to re-fetch
every predictor row under the corrected `primary_swell()` rule.

**Ran clean.** 383/384 requests succeeded; the one failure was a
transient 20s read timeout on `consistency` in chunk 29 (2026-04-25 →
05-01) — a window with zero crops, so it cost nothing. No 400s, no 429s,
no throttling across two hours at 7-day chunks.

**The concurrency fix earned itself immediately.** The run straddled the
20:30 pipeline, which appended 16 rows mid-run; the re-read-before-write
change added hours earlier preserved them (`note: 16 row(s) were added
... preserving them`). Under the previous stale-snapshot rewrite those 16
rows would have been silently deleted.

**Results.** 1,608 rows replaced, 2 added, 0 duplicates, **0 nulls
anywhere**, and the **151 physically-impossible all-zero swell rows are
gone (151 → 0)**. Those rows now read mean 8.06ft @ 14.4s, which is
finally coherent with the 2,524 kJ offshore energy and 2.97ft surf they
always reported.

**The controls confirm the change was isolated to swell selection**, not
a source or scale shift: `tide_ft` **0%** of rows changed, `surf_min/max`
**0%**, `energy_offshore_kj` 1.6%, `rating_value` 6.4% (the last two
presumably minor retrospective forecast revisions). Meanwhile the swell
columns changed in **~49%** of rows — matching the independently measured
49% max-power/max-height disagreement rate almost exactly. Mean swell
period moved **9.04s → 12.99s**, since the old rule systematically
favoured short-period trains.

**Every predictor gap is now closed**: `build_training_features.py`
reports **1,457 of 1,457** quality_ok rows matched (was 1,219 of 1,425
with 206 unmatched this morning).

**A real swell signal emerged where there had been noise** — correlations
with `surfer_count`, before vs. after:

| feature | r before | p before | r after | p after |
|---|---|---|---|---|
| `primary_swell_period_s` | +0.015 | 0.58 | **+0.158** | <0.0001 |
| `primary_swell_height_ft` | -0.074 | 0.005 | **-0.134** | <0.0001 |
| `primary_swell_direction_deg` | +0.006 | 0.83 | **-0.111** | <0.0001 |
| `energy_offshore_kj` (control) | -0.088 | 0.0009 | -0.087 | 0.0009 |
| `tide_ft` (control) | -0.331 | <0.0001 | -0.332 | <0.0001 |

Swell *period* went from indistinguishable from zero (p=0.58) to a real,
highly significant **positive** association: longer-period groundswell,
more surfers. Height moved further **negative**. Those pull in opposite
directions, which is physically sensible — clean long-period swell draws
people out, big raw swell height doesn't — and the old wrong-train
selection had been blending the two into noise. This partly answers the
open "wave-size vs. surfer-count negative correlation" question in
`model_and_feature_ideas.md`: the negative height relationship is real
and got *stronger*, but it was masking a genuine positive period effect.
Effect sizes are still small (r² ≈ 2%) and `tide_ft` (-0.33) remains far
and away the dominant predictor. Correlational only — not yet re-checked
against GBT permutation importance.

### NegBin convergence hardened; swell now ranks #2; the 82.8% calibration mystery resolved (2026-09-10)

Follow-up to the swell re-backfill, answering "does swell actually
matter to the model now?"

**1. `fit_surfer_count_model.py` no longer dies on NegBin non-convergence.**
It happened to converge on the corrected data (alpha=0.703, AIC 8364 vs
Poisson's 13878), so the crash logged in `bugs.md` isn't currently
reproducible — but the fragility was real: a single failed `bfgs` attempt
raised outright and killed the whole script, discarding the GBT results,
permutation importance and quantile intervals below it, i.e. everything
production actually uses, over one of three comparison models. Now tries
`bfgs` → `nm` → `powell` in turn and, if all fail, prints that NegBin is
unavailable and continues with Poisson/GBT instead of aborting. Verified
both paths: forcing all three optimizers to fail runs the script to
completion (and caught a second latent crash — the "best GLM" selection
at the end still indexed `results["negbin"]` unconditionally); the normal
path's output is byte-identical to before the change.

**2. Wave/energy variables now matter, and the offshore/nearshore split
is the story.** GBT permutation importance (MAE increase when shuffled):

| feature | importance |
|---|---|
| `tide_ft` | 4.863 |
| **`energy_nearshore_kj`** | **1.444** |
| `hour_cos` | 0.769 |
| `is_weekend` | 0.608 |
| `consistency_wave_count` | 0.395 |
| `energy_offshore_kj` | 0.163 |
| `primary_swell_height_ft` | 0.080 |
| `primary_swell_period_s` | 0.060 |

Nearshore energy is now the **second** most important feature, ahead of
`is_weekend`, and is **~9x more important than offshore energy** — direct
empirical support for Joel's point that Surfline distinguishes deep-water
swell from what actually reaches the beach. Previously wave variables
didn't appear in the top 15 at all. (Absolute importances aren't
comparable to the earlier run — different row count and corrected data
change the scale, `tide_ft` itself reads 4.863 vs 0.603 — so the
*ordering* is the meaningful comparison.)

**3. The 82.8% coverage figure from 2026-09-08 was an artifact, and the
mechanism is now pinned down.** Re-running the calibration check on
current data gives **71.6%** for the nominal 80% interval, with all four
intervals now consistently *under* nominal (21/20, 35/40, 52/60, 72/80) —
ordinary overconfidence, no anomalous point. What changed is not the
data's zero-inflation (still 11.3% zeros, y's 10th percentile still
exactly 0.0) but the **lower-quantile model itself**:

| q=0.10 model | 2026-09-08 | 2026-09-10 |
|---|---|---|
| prediction std | 2.396 | 3.439 |
| fraction < 1 surfer | **92.3%** | **19.9%** |
| median prediction | ~0 | **5.47** |
| below-lower miss rate | 0.4% | 17.1% |
| resulting 80% coverage | 82.8% | 71.6% |

With sparse/incorrect swell features the 10th-percentile model had
collapsed toward zero, and a bound pinned at 0 can't be undershot — so
nothing fell below it and coverage looked inflated. Given real signal it
became a genuine discriminating estimate, which can be (and is) missed
low. **Coverage got worse precisely because the interval got more
informative** — a good reminder that a metric moving in the "right"
direction can mean the opposite of what it looks like. This also
vindicates the originally-documented ~65-67%, which was closer to the
truth than the 82.8% that briefly replaced it. README's Model
Calibration section updated accordingly.

### A credential-free real-time collection path; and what the 371 committed crops are (2026-09-11)

Joel asked two things: what the crops committed to the repo actually are,
and for a reproducible version of the collection script that pulls
real-time data during daylight for as long as the machine is running.

**The 371 committed crops.** `data/j_shore_cam/surf_crops/` holds 4,917
crops locally but only 371 are tracked in git, from two commits:

- `991f8c2` (2025-10-16, "code to auto-pull clips, pull frames, and crop
  roi; adds 5 days of cropped imgs") — 70 crops, 2025-10-11 to 10-15.
- `6762433` (2026-02-25, "improved detections") — the other 301, extending
  the run to 2025-11-10.

Together they are a contiguous 27-day stretch, 2025-10-11 → 2025-11-10, at
14 crops/day. So: **early pipeline output, not a curated set** — not fog
research, and not training data. Confirmed not training data directly:
**zero of the 371 appear in the CVAT labeled set**, whose 57 images come
from pre-pipeline manual captures in Jul-Aug 2025. The directory was added
to `.gitignore` on 2026-08-28 (`86868ea`), which is why the tracked set
stops at 2025-11-10 while collection continued; the 371 were already
committed by then and stayed.

**`watch_live.py`.** The production path needs `SURFLINE_CAMERA_ID` +
`SURFLINE_ACCESS_TOKEN` — a paid account — so nobody else can run this
repo end to end. The new script needs no account and no environment
variables at all:

- The spot's live HLS playlist comes from the public
  `kbyg/spots/reports` endpoint keyed by the already-public spotId.
  Verified tokenless on 2026-09-11: 200, and the stream itself plays
  without a token. The browser-like `REQUEST_HEADERS` are still required —
  Cloudflare 403s plain requests regardless of token.
- The stream is **1280x720**, the same resolution the clip pipeline
  produces, so the hardcoded ROI crop and the tiled detector apply
  unchanged. `check_clip_dimensions()` asserts this every run rather than
  assuming it, since a resolution change would silently crop the wrong
  patch of water instead of failing.
- The production model weights are already committed
  (`train13/weights/best.pt`), so a clone has everything it needs.

**It records a clip, not a single frame.** The first version grabbed one
frame per cycle, and four consecutive test grabs 30 seconds apart returned
7, 11, 13 and 17 surfers — the same within-clip variance the 2026-08-25
entry documents and that `run_inference_multi()`'s 3-frame averaging exists
to damp. A one-frame live feed would have been noisier than every row
already in the dataset and not comparable to it. It now records ~6 seconds
(`-c copy`, ~1s wall time), cuts frames at the same 1.0/2.5/4.0s offsets
`get_cropped_frame.py` uses, and calls the same `run_inference_multi()`, so
`frame_count_1/2/3`, `frame_count_mean` and `frame_count_stdev` are
populated identically. The clip is deleted as soon as the crops are cut.

**Deliberate limits.** It writes to `data/live_watch/` — its own frames dir
and its own CSV with the same columns as `predictions.csv` — so a demo run
can never mix into the real dataset, and crops use a `live` prefix rather
than `crop` so nothing that globs or parses filenames can confuse them. It
waits outside the dawn/dusk window (sharing `get_clips.py`'s
`get_light_window()`). It cannot backfill: a live stream has no rewind,
which is the flip side of needing no token.

Sleep/wake was treated as the normal case, not an edge case — the script is
meant to run for hours on a laptop. `sleep_until()` re-reads the wall clock
every 20 seconds instead of counting down a single long sleep, so a suspend
and resume is absorbed rather than skipped past; the stream URL is
re-resolved hourly in case the CDN path rotates; and a failed cycle logs and
continues rather than ending a multi-hour run.

**Verified**: a full run with `SURFLINE_CAMERA_ID`/`SURFLINE_ACCESS_TOKEN`
unset from the environment completed end to end and wrote
`9 surfers (frames 9/10/7, sd 1.25)`; the written header matches
`detect_surfers.CSV_HEADER` exactly; the crop is 1280x180 and visually
frames the same water as the pipeline's crops; a forced quality-gate
rejection still wrote its row, did not call inference, and cleaned up its
clip; consecutive cycles fired at the requested interval; and `sleep_until()`
returns immediately on a past target.

### Both models made externally checkable; two reporting errors found doing it (2026-09-11)

Joel asked whether publishing the modeling test set would be better than the
live-collection demo, so a reader could check labels against predictions.
The answer split in two, because the two models were in very different
states.

**The detector test set was already public** — `instances_test.json` (10
whole frames, 148 boxes), the 40 tiles cut from them, the full tiled YOLO
dataset, and `train13/best.pt` are all committed. Nothing needed publishing;
what was missing was the evaluation. New `eval_detector.py` reports two
things:

- **Tile-level** precision/recall/mAP through Ultralytics' validator. It
  writes its own `data.yaml` rather than using the committed one, which has
  absolute paths from the machine that built it
  (`/Users/.../sum-surfers/...`) and therefore resolves on no other clone —
  a reproducibility hole that had gone unnoticed because nothing outside
  training ever read that file.
- **Whole-frame count accuracy**, which is what the forecast actually
  consumes. Tile metrics score boxes; the pipeline only uses the *number* of
  surfers per 1280x180 crop after tiling, cross-tile NMS and
  false-positive-zone filtering. This runs the production `run_inference()`
  path against ground-truth box counts. Test: **MAE 1.30, mean bias −0.90,
  139 predicted vs 148 labeled (−6.1%)**. Val: MAE 2.20, bias −0.73, −3.8%.
  The undercount is consistent and shows on both splits, which is the same
  bias the human-count studies found and the training-data expansion plan is
  meant to address.

**The README was quoting metrics for a checkpoint that was never
deployed.** Running `--split val` returned precision 0.85634 / recall
0.82047 against a published 0.87843 / 0.80618. The published pair is the
**epoch-60** row of the training log; `best.pt` — the weights actually in
production — is **epoch 51**, the best mAP@0.5:0.95 epoch, whose logged
P/R is 0.85641 / 0.82094, matching the fresh measurement to ~5e-4. So the
deployed detector is slightly less precise and slightly more sensitive than
advertised, and every daily chart footer has carried the wrong pair.
`DETECTOR_PRECISION`/`DETECTOR_RECALL` and the README now use the deployed
checkpoint's numbers, with `eval_detector.py` named as the way to re-derive
them.

**The forecast model had nothing public**, so this needed a real release.
`export_model_release.py` writes `data/model_release/`: the fitted point and
q0.10/q0.90 models plus the train-set standardization statistics and feature
order, the 292 held-out rows with **raw** (readable) predictor values, and
split/version metadata. `eval_surf_count_model.py` is what a reader runs —
it imports no training code and reads no training data, verified by moving
`training_features.csv`, `predictions.csv` and `predictor_vars/` aside and
running it clean.

Shipping the fitted model, not just a scored CSV, was the deliberate part: a
predictions-versus-actuals table is self-reported, and recomputing MAE from
it proves nothing about whether the model saw those rows. With the model
included, the rows it never trained on can be re-scored by anyone, and the
1,165 training rows still stay unpublished. Held-out results: **MAE 6.33,
RMSE 8.71, bias +0.01, 80% interval coverage 70.9%** — and bucketed by how
crowded the day actually was, `+3.85` on 0-4 surfers against **−10.31 on
30+**, the regression-to-the-mean the aggregate bias of +0.01 completely
conceals.

**The reproducibility self-check earned its place immediately.** The eval
script re-predicts from the CSV and compares against the shipped
predictions before reporting anything; on the first run it reported
MISMATCH, max drift **0.89 surfers on 277 of 292 rows**. The feature matrix
round-tripped to 1e-16, so the cause was not the data: pandas' default C
float parser is not correctly rounded, and `HistGradientBoostingRegressor`
**bins** its features, so a 1e-16 difference can push a value across a bin
edge and change which leaf a row lands in. `float_precision="round_trip"` on
the read fixes it exactly. Worth keeping in mind anywhere this project's
tree models are fed data that has been through a text format.

Two smaller things fixed while here: `is_night`/`is_weekend` were being
written twice into the released CSV (once as context, once as features),
which `read_csv` silently renames to `is_night.1` and makes column selection
ambiguous; and the release reports 80% coverage as **70.9%** where the
README's calibration chart says **71.6%** — both correct, since the chart
fits a 9-level quantile ladder with monotonicity enforced across all levels
while the release ships the q0.10/q0.90 pair alone. That is 2 rows out of
292, and the reconciliation is recorded in `release_metadata.json` and
printed by the eval script so the two numbers do not read as a
contradiction.

### Charts stamped with their training snapshot; the fit scatter shows what the bias hides (2026-09-11)

Two follow-ups to the release work, both prompted by Joel asking why
`fit_surfer_count_model.py` retrains every run instead of persisting a model.

**Why it retrains** (recorded here because the question will come up again):
the script is a validation report, not a serving path — nothing imports it to
produce a prediction. It fits on 80% and scores the held-out 20%, and that
answer legitimately moves as rows arrive. The serving paths,
`predict_surf_count.py` and `plot_daily_prediction.py`, deliberately fit on
*all* rows rather than the split, since the split already established
generalization. So there were never two copies of one model to persist; the
validated fit and the serving fit are different fits by design. It is also
cheap: one quantile model takes 0.51s and `load_and_prepare()` 0.01s, so the
daily chart's nine models plus the importance model run in well under a
minute inside a job that already runs YOLO on CPU. `git log -S"joblib"` and
`-S"pickle"` confirm no persistence step ever existed and was removed.

**The cost, now mitigated.** Because the chart refits nightly against a table
that grows, the model behind any past chart is not recoverable — last week's
chart cannot be reproduced. `plot_daily_prediction.py`'s footer now stamps
`Refit this run on N detection-hours, <first date> to <last date>`, so a
published chart is at least attributable to a data snapshot and an
odd-looking older one is diagnosable. (The flip side of nightly refitting is
worth keeping: it is why the swell backfill propagated to the forecast with
no redeploy.)

**New `analysis/surf_count_model_fit/`.** Predicted vs. actual for the GBT
point model on the held-out rows, with the 1:1 line and a mean-prediction
trend binned by actual count. The aggregate numbers actively mislead here —
mean bias is **+0.01 surfers**, which reads as unbiased. Binned, the model
is nothing of the sort:

| actual (mean) | n | mean predicted | error |
|---|---|---|---|
| 0.4 | 50 | 4.4 | +4.0 |
| 7.1 | 42 | 12.0 | +5.0 |
| 12.3 | 40 | 12.7 | +0.4 |
| 21.6 | 23 | 21.0 | -0.6 |
| 34.4 | 34 | 26.0 | -8.4 |
| 45.9 | 14 | 31.0 | -14.8 |

It over-predicts quiet hours and under-predicts crowded ones, crossing over
around **22 surfers**, and the two errors cancel into a bias near zero. Plain
regression to the mean, and invisible in every headline metric the project
publishes. It compounds with the detector's own measured undercount on
crowded frames (`eval_detector.py`: -6.1% overall, worst on the busiest
images), so the two biases point the same direction on exactly the hours the
forecast most needs to get right.

Chart colors reuse the repo's existing palette rather than an independently
chosen one. That pair sits slightly outside the ideal dark-mode lightness
band, but clears CVD separation (dE 15.9 protan), normal-vision separation
(dE 28.7) and 3:1 contrast on this surface — and a lone chart in different
colors would be worse than one slightly off-band. First render put the
crossover callouts behind the legend; they now anchor to the empty strip
above the x-axis.

### The labeled set's crowding distribution: the gap is in val/test, not in labeling (2026-09-11)

Joel asked whether the labeled crops are evenly distributed across low,
medium and high crowding, up to and past 45 surfers. Counted directly from
`instances_{train,val,test}.json` (57 images, 1,451 boxes), against the
production corpus (1,457 quality_ok frames in `predictions.csv`):

| boxes/frame | labeled images | % | production frames | % |
|---|---|---|---|---|
| 0-4 | 2 | 3.5% | 410 | 28.1% |
| 5-14 | 12 | 21.1% | 394 | 27.0% |
| 15-29 | 20 | 35.1% | 393 | 27.0% |
| 30-44 | 16 | 28.1% | 198 | 13.6% |
| 45+ | 7 | 12.3% | 62 | 4.3% |

Labeled mean 25.5, median 24, max 54. Production mean 15.7, median 12, max
74.

**So the answer is no, but not in the direction the training-data expansion
plan assumed.** That plan recorded high-crowd frames as an under-represented
gap to fill. They are not under-represented in the labeled set — they are
*over*-represented: 40% of labeled images are 30+ against 18% of production,
and 12.3% are 45+ against 4.3%. What the labeled set is actually starved of
is the quiet end: **2 images** in the 0-4 bucket against 28% of production.
The plan's Phase 1 gap-fill priorities should be revisited before labeling
time is spent on them.

**The real problem is the split, and it invalidates a claim made earlier
today.** Crowding is distributed across train/val/test as badly as it could
be:

| split | n | mean | max | >=45 |
|---|---|---|---|---|
| train | 32 | 31.7 | 54 | 7 |
| val | 15 | 19.2 | 35 | 0 |
| test | 10 | 14.8 | 24 | 0 |

Every crowded frame is in train. The test split **tops out at 24 surfers**
and has nothing above 30 at all. So `eval_detector.py`'s MAE 1.30 / bias
-0.90, added to the README this morning, is measured entirely on ordinary
conditions and says nothing about the crowded frames where the detector is
suspected to fail. The README now states that limit, and the script prints
the split's actual count range plus a per-bucket breakdown, with an explicit
warning when a split contains no frames above 30 — so the same claim cannot
be made unqualified again.

**The evidence that it does fail there comes from elsewhere.** Two real
measurements bracket it:

- On the **train** split, where all the crowded frames live, counts are
  near-exact even at 45-54 (MAE 1.19, bias +1.00 across 32 frames). The
  architecture can count crowded scenes — on images it memorized.
- On `model_spotcheck_50`'s **human-counted production frames** (43 numeric
  rows, never trained on), bias by crowding is **+0.1 / -0.6 / -0.6 / -5.4**
  across 0-4 / 5-14 / 15-29 / 30+. Mean human 39.8 vs model 34.3 on the 30+
  group — a ~14% undercount that appears only above 30.

That -5.4 is the same direction as the forecast model's -8.4 to -14.8 on the
same crowd levels (recorded in the fit-scatter entry above), so the two
biases compound rather than offset. Labeling more crowded frames is not the
first move; the first move is getting crowded frames into val/test so the
failure is measurable at all, which is what Phase 4's stratified re-split
was already meant to do.

### The forecast model is predictor-limited, not algorithm-limited (2026-09-11)

Joel asked whether other model families or data transforms were worth
trying, and whether the GBT's hyperparameters had ever been tuned. The
second question had a short factual answer: **no**. There is no grid search,
no cross-validation and no sweep anywhere in the repo — the production
hyperparameters were hand-picked once and never revisited. New
`analysis/surf_count_model_selection/` settles the rest, selecting by 5-fold
CV on train only and scoring the held-out rows once at the end. Full numbers
in that directory's `results.md`.

- **Tuning is exhausted.** 72 combinations of depth / learning rate /
  iterations / L2 improved CV MAE from 6.238 to **6.201** — 0.6% — and that
  winner is *worse* on held-out data (6.385 vs 6.326). The hand-picked
  parameters were already on the plateau.
- **No family helps.** sqrt(y) ties at 6.213; log1p, squared_error,
  absolute_error, RandomForest and ExtraTrees are all worse; the linear
  models are far worse (8.802 / 9.078 against a mean-baseline of 11.559,
  recovering less than half the signal the GBT does).
- **Nothing touches the crowd bias.** Every variant tested lands between
  **-10.31 and -13.48** on 30+ hours. The under-prediction documented in the
  fit-scatter entry is not a hyperparameter, loss-function or target-scale
  artifact — it survives every algorithm change.
- **And it is not label noise.** Within-clip measurement noise
  (`frame_count_stdev` over the three frames of one clip, n=1,144) averages
  **0.97 surfers** — 0.37 on quiet hours, 1.66 on 30+. The target is
  measured several times more precisely than the model predicts it, so the
  ~6.3 gap is real unexplained variance.

Everything converging on MAE 6.2-6.4 against an 11.6 mean-baseline is the
signature of predictors that have been fully exploited. The lever is new
information, not new algorithms — with the swell re-backfill as the
precedent, where correcting a single feature moved period's correlation with
count from r=+0.015 to +0.158.

**Bearing on Phase 4 of the training-data plan.** Re-splitting does not
improve predictions; it only makes the detector's crowd failure measurable.
But the two are linked in one direction worth stating: the forecast model
trains on **detector counts**, and those counts run ~14% low above 30
surfers, so part of the forecast's -10 crowd bias is a label problem
inherited from the detector rather than a modeling problem. Fixing the
detector at high crowd would move the forecast; re-splitting alone would
not.

Two concrete adjustments the crowding audit implies for Phase 4's selection
step, both contradicting what that plan currently says:

1. **The gap-fill priority is inverted.** The plan oversamples high-count
   frames. The labeled set already has 40% at 30+ (production: 18%) and
   12.3% at 45+ (production: 4.3%). What it has almost none of is the quiet
   end — **2 images** below 5 surfers against 28% of production. Sampling
   should target 0-14, not 30+.
2. **Stratifying the existing 57 by crowd bucket costs real training
   signal.** A proportional 56/26/18 split would put 4 of the 7 45+ images
   and 9 of the 16 30-44 images in train, moving the rest to val/test. That
   is the right call for measurement, but it strips the only crowded
   examples the detector has to learn from, so it should be paired with
   newly labeled crowded frames to backfill train — not done alone.

Also worth noting for whatever gets labeled: the labeled set tops out at 54
boxes while production frames reach **74**, so the busiest real conditions
have never been labeled at all.

### Crowd failure is rare-and-catastrophic, not gradual; and what that costs to measure (2026-09-12)

Joel asked whether labeled crops should be sampled equally across crowding
levels or matched to production frequency. Working the numbers for that
answer corrected a characterization made here yesterday.

**Image counts are not the training signal — boxes are.** The labeled set
looks roughly spread across crowding by image, but the detector's loss
operates per box:

| bucket | images | img % | boxes | box % |
|---|---|---|---|---|
| 0-4 | 2 | 3.5% | 4 | **0.3%** |
| 5-14 | 12 | 21.1% | 116 | 8.0% |
| 15-29 | 20 | 35.1% | 408 | 28.1% |
| 30-44 | 16 | 28.1% | 587 | 40.5% |
| 45+ | 7 | 12.3% | 336 | 23.2% |

**63.7% of all training boxes come from 30+ frames**, and quiet frames
contribute **4 boxes out of 1,451**. So the set is far more crowd-weighted
than the image split suggests, and it has almost no supervision for the
negative case — empty water, shadows, birds, glare with nothing in it. That
is an argument for labeling quiet frames that does not depend on matching
production frequency at all.

**The correction.** Yesterday's entries recorded the detector's 30+ bias as
**-5.4 surfers**, described as an undercount that widens with crowding. The
mean is right; the description is wrong. Broken out, all nine human-counted
30+ frames:

| | error |
|---|---|
| `crop2026-08-03_10-02-00` (human 30, model 3) | **-27** |
| `crop2026-08-09_07-29-00` (human 46, model 19) | **-27** |
| the other seven | -3, -2, -2, +2, +3, +3, +4 |

Excluding those two: **mean +0.71, sd 2.93**. The detector is not
degrading gradually with crowding — it is accurate at 30+ in 7 of 9 cases
and **catastrophically wrong in the other 2**, both of which are the same
frames the training-data expansion plan already flagged as its hardest known
cases. The failure mode is rare-and-total, not gradual-and-systematic. The
README's wording has been corrected.

**This changes what there is to measure, and the cost.** Estimating a mean
bias against sd 12.48 needs ~30 crowded test frames for a +/-4.5 CI — about
half the entire current labeled corpus. Estimating a *failure rate* is a
different and much cheaper question:

- Catastrophic rate at 30+ is **2/9 = 22%** (Wilson 95% CI 6-55%, so the
  rate itself is barely pinned down by n=9).
- Probability that a test set of n crowded frames contains at least one
  catastrophic case, if the true rate is 22%: n=5 -> 72%, n=8 -> 87%,
  **n=12 -> 95%**, n=20 -> 99%.
- Pinning the rate itself to +/-10 percentage points would need n ~= 66.

So **~12 crowded test frames buys a 95% chance of catching the failure mode
at all**, which is a regression tripwire and is affordable. Pinning down how
often it happens is not affordable from labeling, and should come from the
human-count review sets instead — those are already production-distributed
and far cheaper per frame than drawing boxes.

**Theory, for the original question.** The two halves have different
answers. For **test**, neither pure option is right: stratify to sample
(so rare buckets are individually measurable) and reweight per-bucket
metrics by production frequency to recover an unbiased deployment estimate,
reporting both the reweighted aggregate and the per-bucket table. Equal
weighting alone answers a question about a distribution that does not exist;
production weighting alone puts zero frames in the rare buckets, which is
precisely how the current test split ended up capped at 24 surfers. For
**training**, frame-level frequency matching has little theoretical payoff
here — a detector learns appearance, not a prior over counts — so the goal
is coverage of each appearance regime with enough absolute examples, which
for this set means adding quiet frames without removing crowded ones. The
forecast model is unaffected either way: it trains on every production row,
so it is production-weighted by construction.

### Labeling-candidate selection re-weighted toward quiet frames (2026-09-12)

Acting on the box-level finding above, `select_labeling_candidates.py`'s
gap-fill tier no longer oversamples crowded frames. Two changes were needed,
because the first one alone did not work.

**1. The count-bucket quota boost moved from `30-39`/`40+` to `0-9` (+3) and
`10-19` (+1).** The tide-tail and RAIN/FOG boosts are unchanged — those gap
arguments were never in question.

**2. A hard per-count-bucket cap, allocated to the production
distribution.** The quota change alone barely moved the output: still
`0-9=12` against `30+=22` out of 60. The cause is the selection loop's
rarest-key-first ordering. That ordering is correct for the condition axes —
a rare weather/tide combination should get first pick of its few rows — but
it inverts the count axis, because composite keys containing `40+` are rare
*precisely because crowded sessions are rare*, so they were visited first
and consumed the budget before quiet keys were reached. Caps bound each
count bucket directly, leaving the ordering alone where it helps.

Gap-fill tier before and after, against production:

| bucket | before | after | production |
|---|---|---|---|
| 0-9 | — | 19 (42%) | 42% |
| 10-19 | — | 10 (22%) | 23% |
| 20-29 | — | 8 (18%) | 17% |
| 30-39 | — | 5 (11%) | 11% |
| 40+ | — | 3 (7%) | 7% |

(Combined picks by count bucket went from `0-9=12, 10-19=15, 20-29=11,
30-39=9, 40+=13` to `0-9=22, 10-19=16, 20-29=10, 30-39=6, 40+=6`.)

The error tier is deliberately left crowd-weighted — it ranks by a
count-weighted score and its top two picks are the two catastrophic failures
(30 counted as 3, 46 counted as 19). Those are the specific frames worth
labeling regardless of distribution.

Verified: 60 candidates, no duplicates, every filename present in
`surf_crops/`.

**Still stale:** the plan file at
`~/.claude/plans/dazzling-rolling-lemon.md` continues to describe Phase 1 as
"oversampling >30 count frames," and `build_stratified_splits.py` (Phase 4)
does not exist yet. Neither was touched here.

### Phase 4 built: splits stratified by crowding (2026-09-12)

`code/build_stratified_splits.py` now exists, and the plan file's Phase 1 and
Phase 4 sections have been corrected to match what was actually learned.

On the current 57 images, with nothing new labeled yet:

| bucket | total | train | val | test |
|---|---|---|---|---|
| 0-9 | 7 | 4 | 2 | 1 |
| 10-19 | 16 | 9 | 4 | 3 |
| 20-29 | 11 | 6 | 3 | 2 |
| 30-39 | 11 | 5 | 3 | 3 |
| 40+ | 12 | 7 | 3 | 2 |
| **TOTAL** | **57** | **31** | **15** | **11** |

Test now spans every crowding bucket, with a maximum of **48 boxes on a
frame against 24 before**, while 12 crowded frames stay in train. The
detector's crowded-frame behaviour becomes measurable without stripping the
regime out of training.

Three design points worth recording, all of which differ from what the plan
originally specified:

- **Crowding is read from the labels, not from `training_features.csv`.**
  The original 57 are pre-pipeline manual captures from Jul-Aug 2025 with no
  row in the feature table, so the metadata join the plan called for could
  not have stratified them at all. Boxes per image is ground truth for every
  labeled image by definition, and it removes the join entirely.
- **Count-bucket is the only balanced axis**; month is printed but not
  balanced on. With 57-140 images, two axes leave buckets of one. (In the
  current pool this shows immediately: only two months exist, and test draws
  entirely from 2025-08.)
- **`--test-crowded-min` had to be made authoritative.** First implementation
  pinned N crowded frames to test and then let the proportional split
  allocate the *rest* of the crowded buckets normally on top — asking for 4
  produced 7. Crowded buckets are now allocated train/val-only beyond the
  pinned frames, so the flag means what it says. Every crowded frame not
  needed for the tripwire is worth more as training signal, being the
  scarcest regime in the set.

Default is 5 crowded test frames (~72% odds of containing at least one
catastrophic case at the measured ~22% rate) rather than the 12 that would
reach ~95%, since 12 is more than half of every crowded frame labeled.

Verified: 57 images and 1,451 boxes in, 57 and 1,451 out, none dropped;
contiguous image ids per split; no dangling annotation references; image
files on disk match the JSON records in every split; output layout matches
what `train_model.py --cvat-coco-dir` expects. `splits_v2/` is gitignored —
it is regenerable from `splits/` and deterministic given `--seed`.

Not done: no retrain has been run against it. That is Phase 5, and it is
worth waiting for the new labels rather than spending a training run on a
re-split of the same 57 images.

### Pose tags on the original 57, corrected boxes, and the prone-surfer gap confirmed (2026-09-14)

Joel finished Phase 2's retro-tag in CVAT and exported COCO 1.0
(`posture_export_57_coco.zip`, gitignored; normalized contents in
`data/cvat_out_coco/posture_57/`).

**What came back.** Same 57 images, filenames matching the originals
exactly. The attribute is named `pose` and has six values rather than the
four the plan specified. Joel's definitions, all counted as `Surfer`:

| pose | boxes | meaning |
|---|---|---|
| sitting | 617 | |
| prone | 512 | |
| unknown | 295 | pose unclear, but definitely a surfer |
| standing | 31 | |
| SUP | 4 | stand-up paddleboarder |
| wipeout | 4 | sometimes just a board (surfer underwater), or a surfer in the water holding the board |

Every box carries a pose; no box is rotated.

**Boxes were corrected in the same pass.** 1,451 → 1,463: nine images
gained 1-2 boxes and one lost one (`jacks_20250809_0854`, 46 → 45). Of the
1,449 boxes that still match an original one-to-one, 1,313 are identical and
**136 were redrawn** — median area 0.77x the original, 78% smaller, mean IoU
0.70 against the old box. That is tightening, as Joel described, not
relocation.

**Handling.** CVAT prefixes `file_name` with `images/default/`; every
consumer here joins `file_name` onto an image directory, so the stored copy
uses bare filenames, and `build_stratified_splits.py` now strips the prefix
itself too. `posture_57/` is the new default input for that script; `splits/`
stays untouched because it records the split the deployed `best.pt` was
trained on. `splits_v2/` was rebuilt: 31/15/11 with 1,463 boxes conserved,
test still spanning every crowding bucket.

**Deployed detector re-scored against the corrected boxes.** This has to
keep the *original* split membership — the weights trained on the original
train split, so scoring them on a re-split would partly score them on their
own training images. `eval_detector.py` gained `--coco-dir`/`--yolo-dir` for
this; the corrected labels were re-tiled with `train_model.py`'s own
functions.

| | old labels | corrected labels |
|---|---|---|
| val precision | 0.85634 | 0.86221 |
| val recall | 0.82047 | 0.81240 |
| val mAP@0.5 | 0.85552 | 0.84259 |
| val mAP@0.5:0.95 | 0.40053 | 0.39615 |
| test precision | 0.84668 | 0.86975 |
| test recall | 0.78723 | 0.80423 |
| test mAP@0.5 | 0.82351 | 0.85317 |
| test mAP@0.5:0.95 | 0.32921 | 0.33739 |
| test count MAE / bias | 1.30 / -0.90 | 1.40 / -1.00 |
| val count MAE / bias | 2.20 / -0.73 | 2.40 / -1.07 |

Small shifts in both directions; nothing changes the picture. Counts move
slightly more negative because the added boxes were surfers the detector
also missed. Published figures (README, `plot_daily_prediction.py`) still
cite the old-label numbers and have not been changed.

**The point of the exercise: recall by pose.** Greedy one-to-one matching of
production-path predictions to labeled boxes, on the 25 held-out images
(original val + test):

| pose | boxes | recall@0.5 | recall@0.3 | mean conf |
|---|---|---|---|---|
| sitting | 202 | 87.1% | 92.6% | 0.694 |
| prone | 151 | **75.5%** | 81.5% | 0.659 |
| unknown | 79 | **75.9%** | 79.7% | 0.653 |
| standing | 8 | 87.5% | 100.0% | 0.564 |
| SUP | 2 | 100.0% | 100.0% | 0.714 |
| wipeout | 0 | — | — | — |

The detector misses prone surfers about twice as often as sitting ones (24.5%
vs 12.9%). Because boxes within one frame are not independent, the gap was
checked with an **image-level bootstrap** (5,000 resamples of whole images;
24 of the 25 contain both poses): sitting-minus-prone recall gap **95% CI
+4.9 to +18.9 points**, gap <= 0 in 0.1% of resamples. `unknown` shows a
similar shortfall (CI +0.4 to +24.1 against sitting). On the training images
all poses sit at 93-100%, so the held-out gap is a generalization problem,
not something the model never saw.

This confirms, with labels rather than inference, what the 2026-08-29
flat-water case suggested: prone surfers are a real, measurable blind spot.
`standing`, `SUP` and `wipeout` are too rare (8, 2 and 0 held-out boxes) to
say anything about.

### Batch 01 staged for CVAT: 60 candidates plus 13 verified-empty frames (2026-09-14)

`labeling_batch_01_images.zip` (73 images, 10.7 MB) is ready for a new task
in the existing CVAT project.

**Three candidates replaced.** Joel rejected `crop2025-11-05_07-29-00`
(fogged lens), `crop2026-07-22_06-17-00` (dense fog) and
`crop2026-08-02_05-32-00` (pre-dawn noise). **All three had passed the
automatic quality gate** — brightness 99.5 / 119.7 / 75.5 and Laplacian
variance 332.8 / 16.3 / 1045.0 against thresholds of 75.4 and 12.7 — so the
gate does not catch a fogged lens, dense fog, or a noisy pre-dawn frame. Not
changed yet; worth revisiting after labeling. Replacements
(`crop2025-11-05_15-35-00`, `crop2025-10-22_09-17-00`,
`crop2026-08-28_10-38-00`) were checked by eye before swapping in, and
rejections now live in `analysis/training_data_expansion/rejected_candidates.txt`,
which `select_labeling_candidates.py` excludes on every run.

**Empty frames added.** None of the 57 labeled frames is empty, and only 11
of 228 tiles (4 of 128 in train) are background, while the model counts
zero on about 10% of production frames. Ultralytics recommends roughly 0-10%
background images to suppress false positives. Joel reviewed 16 clear
daylight frames and kept 13 as genuinely empty:

- all **8 of 8** the model counted as 0;
- **5 of 8** the model counted as 1-2 — `crop2025-10-12_12-44-00` (1),
  `crop2025-11-05_16-29-00` (2), `crop2025-11-14_08-32-00` (2),
  `crop2026-08-13_13-47-00` (1), `crop2026-09-04_17-50-00` (1). These are
  **verified false positives** on empty water, the most useful negatives to
  train on.

These carry `source_tier=empty-verified` in the candidate CSV, so a frame
with zero boxes in the export reads as confirmed-empty rather than
forgotten. Assuming every one of the other 60 has at least one surfer, the
combined 130-frame pool tiles to at least 63 of 520 background tiles
(12.1%) — slightly above the guideline, which `build_stratified_splits.py`
can trim if it matters.

### Daily chart chained onto the pipeline instead of a separate job (2026-09-15)

The chart job silently produced nothing on the night of 2026-09-14: no chart
file, no commit, and **no log lines at all** for its slot, which means it was
never started rather than started and failed. The pipeline's own run that night
completed normally, and the power log shows the machine heading for sleep a few
minutes later — the laptop had been packed up for a trip.

The structural problem, not the closed lid: the two jobs sat 45 minutes apart,
the pipeline held the machine awake only while it ran, and the scheduler in use
then could neither wake a sleeping machine nor catch up a run it had missed. Any
sleep inside that gap dropped a day's chart.

`daily_chart.sh` is now a step inside `local_pipeline.sh` rather than a separate
scheduled job, so it runs within the pipeline's existing wake window and the gap
no longer exists. As a side benefit it now trains on detections written minutes
earlier instead of the previous night's. It stays runnable by hand, and its
failure is non-fatal to the pipeline — a chart is regenerable, the clip and
detection data above it is not.

Worth noting for the trip: clip collection is the only step with a deadline.
`get_clips.py` backfills `CLIP_LOOKBACK_DAYS` (default 5) days, so up to five
missed nights are recoverable by the next run; past that the footage is gone
unless the camera still serves it at a larger lookback. Predictors backfill
from history, detection rebuilds from clips, and charts are regenerable.

### Scheduler swapped so missed runs catch up (2026-09-15)

Reviewing the schedule surfaced the more important fact: **nothing was waking
this machine for the nightly run.** The only repeating wake belonged to another
project, on weekday evenings and hours earlier, and idle sleep was enabled. The
pipeline had been running on the chance that the laptop happened to be awake,
with no coverage at all at weekends.

Retargeting that wake was rejected at the time: a machine has one repeating wake
event, and taking it would have removed the one the other project depended on.
(Resolved much later, on 2026-09-23, when that project moved to the same time.)

The pipeline moved to a scheduler that **runs a missed job at the next wake**,
which the previous one did not do — the exact failure mode that lost
2026-09-14's chart. The job still runs on time when the machine is awake;
otherwise it runs when the lid next opens, and clip backfill
(`CLIP_LOOKBACK_DAYS`, default 5) covers the delay. Setup specifics live in the
private ops notes.

Open risk at the time: the existing file-access grants covered the old
scheduler and the Python binary, and it was not obvious they would cover a job
launched a different way. A denial would surface as `Operation not permitted`
in the pipeline log. One manual triggered run answers it — and, as the next two
entries record, it did not go smoothly.

### The 10% band is genuinely zero; chart no longer dies on it (2026-09-16)

The 2026-09-15 run produced no chart at all. Step 9 fired correctly at 20:31 —
the chaining worked — but `plot_daily_prediction.py` raised out of
`fit_quantile_model_robust(quantile=0.1)`, then retried four times over 50
minutes and failed identically each time.

**This one is the data, not a bad fit.** At 1,533 rows, **11.8% of hours have
zero surfers**, which puts the true 10th percentile of `surfer_count` at
exactly **0.00**. "Predict 0 everywhere" is therefore the correct answer at
that level. A sweep of `min_samples_leaf` from 20 to 600 returns a flat zero
at every value except 400, a fluke that scrapes past the 0.5 std threshold
with a maximum of 2 surfers. The 20th percentile is 2.0 and fits normally
(std ~6.1-6.9), so only the bottom band is affected.

That makes it unlike the two earlier collapses, which were hyperparameter
problems (l2, depth) hiding real signal. The guard was right to refuse a
silent trivial model then, and is wrong to kill the chart now.

Changes, per Joel's call:

- **`ConstantQuantileModel` + `allow_degenerate=True`** in
  `fit_surfer_count_model.py`. Opt-in, and only display code opts in:
  calibration and coverage reporting keep the default and still raise, since a
  flat band would quietly flatter those numbers. The constant comes from the
  collapsed fit's own mean prediction rather than being hardcoded to zero, so
  a future collapse at some other value is visible.
- **The chart says so on its face.** A third footer line reads "10% band flat:
  12% of recorded hours had no surfers, so that percentile is 0". A band
  pinned flat is a statement about the data, not a fitted curve, and should
  not read as one. The hourly range table now shows `0-N` for every hour,
  which is what the model is actually claiming.
- **Deterministic failures no longer retry.** `plot_daily_prediction.py` exits
  **3** on a `RuntimeError`, and `daily_chart.sh` breaks out of its retry loop
  on that code instead of burning the full 50-minute window. The retry ladder
  still covers the transient network case it was built for (2026-08-31).
- **Footer margin now scales with line count.** The third line collided with
  the "Time" axis label. `tight_layout`'s `rect` is ignored on this figure (it
  warns that the twinx and table axes are incompatible), so the bottom margin
  is set explicitly with `subplots_adjust` afterwards.

Verified by generating the chart: the 0.1 level reports as degenerate, the
band renders flat at zero, the footer note appears, and nothing overlaps.

### A scheduled job that fails before it starts (2026-09-16)

The first triggered run returned silently and wrote nothing anywhere. The
scheduler's own status output told the real story: a configuration exit code and
"spawn failed". Nothing reached the pipeline log because the job never started.

A throwaway probe job, writing to an unprotected directory, isolated two
independent problems:

1. **The scheduler itself could not open a log file inside a protected folder.**
   The probe with an unprotected log spawned cleanly while the real job failed
   before running. That file is opened by the scheduler, not by the job, so
   granting the *job* file access does not help. Fixed by having the shell open
   the log itself after starting, and pointing the scheduler's own output at an
   unprotected path purely to catch pre-redirect failures — the exact case that
   was silent here.
2. **The spawned shell could not read the project directory either.** The probe
   could create a new file but not list the directory. The pipeline globs those
   directories constantly, so it would have failed immediately even once
   spawned.

Worth keeping in mind generally: a file-access grant to one scheduler does not
carry to another, and a scheduled job whose log lives in a protected folder
fails in the most unhelpful way available — no log line, no stderr, just an exit
code visible only from the scheduler's status command.

### File-access grants attach to the process the scheduler starts (2026-09-16)

After granting the shell file access, the job still failed — denied on both the
log and the script itself — while the throwaway probe, re-run unchanged, now
succeeded. So the grant had taken effect; something about the real job was
different.

The difference was the **lead process**. The real job wrapped the shell in a
sleep-suppression utility, so the scheduler started *that*, and macOS attributes
a job's file access to the executable the scheduler starts — not to whatever
runs later in the chain. The grant on the shell was irrelevant, because the
wrapper had none. The probe worked precisely because it ran the shell directly.

Fixed by making the shell the lead process and keeping the sleep assertion as a
backgrounded child that waits on it. That holds off idle sleep for the whole run
exactly as the old wrapper did, while leaving the shell as the process the
system judges. Backgrounded rather than exec'd, since exec would put the wrapper
back in front.

Verified end to end: a triggered run completed all nine steps, wrote 1,534
training rows, generated the chart, committed and pushed it, and exited 0.

The general lesson is the one worth carrying: these grants are per-executable
and none implies another, so the question is always *which binary does the
scheduler actually launch*.

### README restructured; detection animation, simpler chart, failure-only email (2026-09-16)

Four changes Joel asked for, plus one problem found while making them.

**The README's auto-generated markers were wrapping hand-written prose.**
Joel's edits had left `<!-- DAILY_CHART_START -->` / `END` enclosing not just
the two images but the whole plain-language list and Technical Overview.
`update_readme()` regenerates everything between those markers on every run,
so the first chart run of the day deleted all of it — and did, three times,
before this was noticed. The markers now wrap only the two image blocks, and
every hand-written section lives outside them.

**Overviews combined.** The separate plain-language and technical lists are now
one nine-step section, each step a short key phrase, then a one-sentence
plain-language description in bold italics, then the technical detail and a
link to the relevant `HOW_IT_WORKS.md` section.

**The single detection still is now a day-long animation.** One frame at ~8am
showed one hour's crowd; fifteen frames show the shape the forecast model is
trying to predict. Built from every quality-passed frame of the most recent
complete day, one second each, looping. Two details worth recording:

- **The outer 40% of the frame is cropped away** (20% per side) and the rest
  upscaled 2x to 1536px. At full 1280px width, GitHub scales the strip down to
  its content column and surfers become nearly invisible; trading away the
  edges buys enough resolution to see the middle. Boxes are drawn *after*
  cropping and upscaling so outlines and labels are crisp rather than
  enlarged.
- **A day needs at least 6 usable frames** to be animated, falling back to
  earlier days otherwise. A 7am test run had produced a one-frame
  "animation" from that morning's single clip.

Also: `cv2`'s Hershey fonts are ASCII-only and silently rendered the em dash in
the frame label as `???`.

**Chart simplified to one 80% band.** The 40-band alpha gradient interpolated
across nine fitted quantiles read as busier than the model is precise, so
`FAN_LEVELS` is now just `[0.10, 0.50, 0.90]` — three fits per run instead of
nine — drawn as a single shaded interval. The side table gained a `Predicted`
column before `Range`; it previously showed only a range, leaving no single
number to act on.

**Email now fires only on failure.** Steps run through a `run_step` helper that
records a failure and continues rather than aborting under `set -e` — a
mid-script abort previously ended the run with no notification at all. Anything
that failed is emailed once at the end, with the last 25 log lines, and the run
exits non-zero. A clean run sends nothing, so an email always means something
needs doing. The clips-storage limit moved from 2.0 GB to 5.0 GB in both `.env`
and the code default; the folder is at 3.3 GB, so the old limit had been
emailing on every run.

One bug caught in that helper before it shipped: `local rc=$?` captures
`local`'s own exit status, not the command's, so every real failure was
recorded as "exit 0". Assigning on the failure path (`"$@" || rc=$?`) fixes it.

Verified: a full `local_pipeline.sh` run completed all nine steps, exit 0, sent
no email; the chart renders with one band and the new table column; the
animation is 15 frames, 1536x406, 3.6 MB.

### The detection animation now requires a busy day (2026-09-16)

The first animation landed on 2026-09-15 — a foggy, near-empty day where only
**13% of frames had more than 2 surfers**. It demonstrated nothing about
detection, which is the whole point of the image.

A day now has to clear two bars to be animated: at least 6 usable frames, and
**more than 2 surfers in at least 60% of them**. Looking back from 2026-09-16,
that skips 09-16 (3 frames) and 09-15 (13%) and lands on **2026-09-14** (15
frames, 60% — exactly at the bar). Lookback widened from 7 to 14 days so a
flat spell cannot run the search off the end.

**A day that misses the bar leaves the existing animation alone** rather than
replacing it with a worse one, which is what Joel asked for. That needed a
sidecar: `data/charts/latest_detection.json` records which day the published
GIF covers, so a run that finds no qualifying day can skip regeneration and
still caption the README truthfully with the older day's date instead of
dropping the image or mislabelling it. Verified by stubbing `find_day_crops` to
return nothing: the run reported it was keeping 2026-09-14, returned that date,
and left the GIF byte-identical.

Worth noting the bar is deliberately about the *subject*, not the model: it
selects days with surfers in the water, not days the detector did well on. A
day where the detector plainly misses people is still fair game, and still
worth showing.

### Winter frames pinned to test; monthly crowd averages tabulated (2026-09-16)

**Coverage audit.** Usable-frame coverage by calendar month: Jan, Feb, Apr and
Jun have **no footage at all**; Dec (7 days), Mar (5) and May (5) exist only as
single short bursts. Jul/Aug/Sep/Oct/Nov are healthy at 16-26 days each. 116
days covered out of 341 elapsed since collection started. The gaps are three
collection outages, not empty surf: 2025-12-07 → 2026-03-12 (95 days),
2026-03-16 → 05-06 (51), 2026-05-10 → 07-03 (54).

**Winter frames pinned to the test split.** December 2025 is the only cold-water
footage that exists and cannot be backfilled — the camera has no rewind that far
back, so it refills only as the calendar comes around. Three Dec frames were
already in labeling batch 01; seven more were staged as
`labeling_batch_02_winter_images.zip` (a separate CVAT task, since a task's
images are fixed once created) spanning five different days and 1-52 surfers.

`build_stratified_splits.py` now also reads
`analysis/training_data_expansion/force_test.txt`, so the pin list can grow
without editing code. The pins report as "not in the labeled pool" until the
frames are actually labeled, which is correct — they take effect on the next
rebuild after the export lands. Without them a random split would likely bury
the only winter frames in training, leaving no cold-water check at all.

One of the seven (`crop2025-12-03_08-50-00`, model count 1) is a hard case
rather than a dud: low winter sun throws a bright glare path straight down the
middle of the water. Kept deliberately — that is exactly the lighting the
detector has almost no training data for.

**Monthly averages table** in `data/tables/` (`monthly_surfer_averages.csv` +
`.md`): average surfers per daylight hour (6am-7pm, quality-passed frames),
split weekday vs weekend, with the four missing months interpolated from the
nearest month either side and labelled as such.

The weekday/weekend split is the striking part. Weekday averages swing hard
with the season — 20.0 in March down to **8.3 in November** — while weekend
averages barely move, 16.4 to 23.5 all year. Weekend crowds look close to
season-independent; weekday crowds do not. Worth noting the same caveats apply
as everywhere else: these are detector counts, which run low on crowded frames,
and four of the twelve rows are interpolated from two adjacent months rather
than measured.

### Good-tide daylight feature added; surf height and rating already ranked (2026-09-16)

**Asked and answered: surf height and condition rating were already predictors.**
`rating_value`, `surf_min_ft` and `surf_max_ft` have been in the feature set all
along, and they are near the bottom of it — permutation importance ranks them
**17th (+0.059), 19th (+0.054) and 28th (+0.000)** of 31, against `tide_ft` at
**+4.679**. `rating_value` barely varies (903 rows at 2, 584 at 3, 49 rows
across 1 and 4 combined), which is most of why it carries so little.

**New feature: good-tide daylight hours.** This spot surfs better under about
3.5 ft, so `build_training_features.py` now derives three day-level columns —
`good_tide_hours`, `good_tide_frac`, and `good_tide_hours_left` (hours still
ahead at that moment). The point is that no per-hour column carries this: a
tree can split `tide_ft` at 3.5 for the current hour, but cannot see that the
good window runs eight hours today and two tomorrow.

Three things were wrong on the first pass and worth recording:

- **Counting rows, not hours.** Days with repeat clips in one hour (the
  2026-08-27 variability study collected 31 frames) produced 20 "daylight
  hours" in a 14-hour window. Keyed by hour now.
- **A fixed 6:00-19:00 daylight window**, which Joel caught: it caps the count
  at 14 and undercounts summer, where dawn-to-dusk runs past 15 hours. Now uses
  the same `get_light_window()` the clip collector uses, so daylight means one
  thing across the project. Observed daylight hours per day reach 16, so the
  observed maximum of 12 good-tide hours is tide-limited, not window-limited.
- **A silent train/serve mismatch.** `build_feature_row()` fills numeric
  columns from the live predictor dict, which has no `good_tide_*` keys, so the
  live model would have taken the "missing" branch on every split using them,
  every day, while training on real values. `predict_surf_count.py` now
  computes the same features from the live hourly tide.

**The feature does not help, and that is the finding.** Across seven
train/test splits, mean MAE change is **-0.038** — better on five, worse on
two, which is noise. Permutation importance puts the three at 14th, 16th and
20th. Kept, since the effect is neutral-to-marginally-positive and the columns
are needed for the tables below, but it is not a win and should not be
described as one.

**Two tables in `data/tables/`.** `monthly_good_tide_hours.*` gives average
daylight hours under 3.5 ft per month, weekday vs weekend: 10-11 hours in
March-May falling to **4.0 in October** and 2.5 on December weekends. Set
against `monthly_surfer_averages.*` from earlier today, the two do not move
together — November has the fewest weekday surfers (8.3) but more good-tide
hours than October, which has more surfers. Whatever drives the seasonal
weekday collapse, it is not tide availability. Both tables carry small-sample
caveats: March and May rest on 2-3 days each, and four months are interpolated.

### Wind and air temperature: already predictors, weak, and badly confounded (2026-09-16)

Joel asked whether wind speed, wind direction and air temperature had been
checked. All six related columns have been in the feature set throughout;
permutation importance, of 34 features:

| rank | feature | importance |
|---|---|---|
| 10 | `real_temperature_f` | +0.166 |
| 13 | `wind_dir_sin` | +0.108 |
| 15 | `wind_dir_cos` | +0.064 |
| 16 | `wind_speed_mph` | +0.062 |
| 20 | `temperature_f` | +0.055 |
| 27 | `wind_gust_mph` | +0.002 |

For scale, `tide_ft` is +4.488. Raw correlations over 1,360 daylight rows are
small but real: wind speed **r=-0.087**, gusts **-0.151**, observed air
temperature **+0.124**.

**The wind-direction result is a time-of-day artifact, not a finding.** Bucketed
by octant, offshore directions look terrible for crowds — N 11.6, NE 9.7, E 9.5
surfers against S 19.5 and SW 16.9. But the mean hour for those octants is
**8.4-9.2**, against 12.7-12.8 for S/SW: offshore here happens at dawn, when
almost nobody is out yet. Restricted to 10:00-15:00 the offshore octants
essentially disappear (fewer than 20 rows each), so this dataset cannot say
what offshore wind does to the crowd at a comparable hour. Any future
onshore/offshore feature needs that stated up front.

**Within-hour, wind speed has no stable sign**: r=-0.212 at 08:00, +0.183 at
10:00, -0.258 at 14:00, -0.250 at 16:00. The afternoon negatives are consistent
with wind chop thinning the crowd; the morning positive is not, and the whole
thing is a small effect either way.

**Air temperature holds up better**: within-hour r=+0.297 at 08:00, +0.272 at
14:00, +0.194 at 16:00, near zero midday. Warmer weather brings more people out
at the edges of the day. That is the strongest of the three and it is still an
order of magnitude below tide.

Nothing changed in the model — all six are already there. The takeaway is that
none of them is an untapped lever, which matches the broader finding that this
model is predictor-limited in a way new *weather* columns have not fixed.

### Batch 01 labeled: the pool is now 130 images, 2,599 boxes (2026-09-18)

Joel finished labeling all 73 batch-01 frames with poses and exported COCO 1.0.
Normalized into `data/cvat_out_coco/batch01_73/`, which is now a default input
to `build_stratified_splits.py` alongside `posture_57/`.

**The export is clean.** 73 images, **1,136 boxes**, every box carrying a pose,
no rotation, 15 boxes flagged occluded (used in this batch only, as Joel said
he might). All 73 staged frames came back — nothing lost.

**Empty frames survived the export**, which was the open question: an image with
no annotations does appear in COCO's `images` list, so all 13 `empty-verified`
frames came through as genuine zero-box frames. That settles it for future
batches.

**Five more frames came back empty than were staged as empty**, and they are the
most interesting rows in the batch — frames Joel judged to have no surfers that
the detector had counted:

| frame | model said | conditions |
|---|---|---|
| `crop2025-11-07_10-11-00` | **30** | clear, 10:11 |
| `crop2025-11-08_11-14-00` | **18** | clear, 11:14 |
| `crop2025-11-05_08-23-00` | 2 | rain |
| `crop2025-11-05_09-17-00` | 1 | rain |
| `crop2025-11-06_10-11-00` | 0 | fog |

Checked the two big ones by eye rather than assuming a labeling slip: the 11-07
frame is heavy sun glitter on chop with nothing in it, and the detector called
**30 surfers** on sparkle. That is the single worst false positive on record
here, and it is now a labeled negative. The 11-08 frame has two small dark
shapes at the very bottom edge that may be people standing in the shore break —
if they are not surfers on boards, empty is right, but it is the one call in
the batch worth a second look.

**Pose distribution across the whole pool:**

| pose | the 57 | batch 01 | total |
|---|---|---|---|
| sitting | 617 | 507 | 1,124 |
| prone | 512 | 379 | 891 |
| unknown | 295 | 198 | 493 |
| standing | 31 | 30 | 61 |
| wipeout | 4 | 17 | 21 |
| SUP | 4 | 5 | 9 |

`wipeout` went from 4 to 21 and `standing` from 31 to 61 — both still far too
thin to measure per-pose recall on, but no longer nonexistent.

**Splits rebuilt: 75 train / 34 val / 21 test**, 2,599 boxes conserved with
none dropped. Test now spans every crowding bucket (7 frames at 0-9 up to 2 at
40+), 23 crowded frames remain in train, and **both catastrophic-failure frames
are labeled and pinned to test** — `crop2026-08-03_10-02-00` at 30 boxes and
`crop2026-08-09_07-29-00` at 46, matching the human counts from the
spot-check study almost exactly (30 and 46).

Not done: the seven winter frames are still unlabeled, so their `force_test.txt`
pins report as not-in-pool. Splits will be rebuilt once that batch lands.

### Winter batch labeled — and it exposed a glare false-positive mode (2026-09-19)

The seven winter frames are labeled and merged (`data/cvat_out_coco/winter_7/`,
now a default input to `build_stratified_splits.py`). CVAT had refused to export
until Docker was restarted — worth remembering that "no data" from a
self-hosted CVAT can mean the backend is down, not that the task is empty.

**Pool: 137 images, 2,705 boxes.** Splits rebuilt to **75 train / 35 val / 27
test**, conservation checked. All seven winter frames landed in test as pinned,
putting December at 8 of 10 labeled frames in the held-out set — the only
cold-water check that exists, and it is now genuinely held out.

**Four of the seven came back with 0-3 boxes against model counts of 49, 18 and
16.** Those were checked by eye rather than assumed to be skipped labeling: all
are low winter sun throwing a broad glitter path across the water, with no
surfers in them. The labels are right and the detector was hallucinating.

**That is a second, opposite failure mode to the one already documented.**
Across the 80 labeled frames that also have a model count:

| frame | labeled | model | error |
|---|---:|---:|---:|
| `crop2025-12-04_09-44-00` | 0 | 49 | **+49** |
| `crop2025-11-07_10-11-00` | 0 | 30 | **+30** |
| `crop2025-11-08_11-14-00` | 0 | 18 | +18 |
| `crop2025-12-02_10-38-00` | 5 | 22 | +17 |
| `crop2025-12-05_10-38-00` | 0 | 16 | +16 |
| `crop2025-12-07_08-50-00` | 3 | 18 | +15 |
| `crop2025-11-04_17-23-00` | 9 | 15 | +6 |

Every one is November or December, between 08:50 and 17:23 — low-angle sun.
In total, **21 labeled frames are empty and the detector claimed 124 surfers on
them**. Meanwhile the pool's overall totals nearly cancel: 1,242 real boxes
against 1,262 detections, a net of **+20**. An aggregate check would have
called this detector unbiased.

So the detector has two separate problems pulling in opposite directions:
**undercounting crowded summer lineups** (measured at -14% above 30 surfers)
and **over-counting empty winter water** (up to +49 on a single frame). They
were invisible together because the earlier human-count study sampled
summer frames.

**Consequences worth chasing later**, none acted on yet:

- The forecast trains on these counts, so late-autumn and winter training rows
  may be inflated by glare. `monthly_surfer_averages.*` reports November
  weekday crowds at 8.3 and December at 11.8; if glare is inflating those,
  the real winter drop is steeper than the table shows.
- The image-quality gate passes these frames — brightness and Laplacian
  variance both read fine on a sharp, bright, glittery sea. Glare is a
  different defect from fog or darkness and the gate has no test for it.
- These 21 empty frames are now labeled negatives, so a retrain gets its first
  real chance to learn that sparkle is not a surfer.

### Glare check added to the image-quality gate (2026-09-19)

Acting on the previous entry's finding. `compute_image_quality()` now measures
the fraction of pixels brighter than 240 and rejects a frame above 0.002 with
the reason `sun_glare`.

**Calibrated, not guessed.** Across the 80 labeled frames that also carry a
model count, the six worst over-counts sit at 0.0029, 0.0070, 0.0075, 0.0122,
0.0315 and 0.0841, while **every other frame reads exactly 0.0000** — including
the two worst under-counts (-27 each). Correlation between glare fraction and
count error is +0.42. Sparkle-density and window-brightness measures were tried
first and separated worse: one clean frame scored the highest sparkle value of
the whole set.

**Cost, measured on 500 random quality-passed frames:** the threshold rejects
**6.6%**, and every rejected frame falls in October-December. No summer frame is
touched, which is what a low-sun explanation predicts and a generic
"too bright" rule would not have produced.

**What it costs in real data**, stated plainly: two labeled frames that trip the
gate did hold real surfers (3 and 5). Those counts are now lost rather than
wrong. That is the intended trade — a missing hour is recoverable, a phantom 49
trains the forecast on a crowd that never existed.

Verified: all six known glare frames now fail with `sun_glare`, and five known
good frames still pass — including `crop2025-12-07_16-02-00` (56 labeled boxes)
and `crop2025-12-01_16-02-00` (28), so genuine winter afternoons are not
collateral damage.

**Not done: the history is still contaminated.** The gate only runs on frames
detected from now on. Every already-counted glare frame keeps its inflated
count in `predictions.csv`, and therefore in `training_features.csv` and the
forecast model. Re-running detection over the archive with `DETECT_MODE=all`
would rewrite those rows, and the October-December months are exactly the ones
the crowd-average tables call thin. Worth doing before the next retrain.

### Correction: glare is recorded, not gated (2026-09-19)

The gate added earlier today was wrong and is reverted. Joel asked to see the
frames it would reject and doubted both that they were uncountable and that the
effect was seasonal. Checking both, he was right on the first count and partly
right on the second.

**The measure cannot separate glare from foam at the low end.** Staged twelve
rejected frames across the range (`data/cvat_out_coco/glare_review/`) and looked
at them:

- `crop2026-03-12_11-59-00`, glare **0.0020**, model said 34 — sunlit
  **whitewater** with about 30 plainly countable surfers. The gate would have
  thrown this away.
- `crop2025-10-23_10-11-00`, glare **0.0032**, model said 31 — a genuine sun
  path with no surfer visible anywhere.
- `crop2025-11-23_09-35-00`, glare **0.0189**, model said 23 — likewise.

Two attempts to tell the cases apart both failed: small-blob share is **0.96**
on the countable foam frame against 0.90-0.96 on glitter, and local-context
brightness overlaps just as badly (foam 134.6/115.4 against glitter
151.2/98.0). A cheap pixel statistic does not appear to distinguish "sun path
on dark water" from "sunlit foam with people in it".

**On seasonality the earlier claim was overstated.** Measured across all 1,622
quality-passed frames rather than a 500-frame sample, flagged frames run Oct
8.0%, Nov 27.3%, Dec 38.9%, Mar 4.3%, and **0% across May-September**. So it is
concentrated in low-sun months *that data exists for* — and there is no
January, February, April or June footage at all, so the true seasonal shape is
unknown and Jan/Feb are likely worse than December. It is also strictly a
morning phenomenon: every flagged frame falls between 07:00 and 11:00.

**What shipped instead**, at Joel's direction: `compute_glare_frac()` writes a
`glare_frac` column to `predictions.csv` and nothing acts on it.
`compute_image_quality()` is back to its two original checks and its four-value
return, deliberately, so the three `analysis/` scripts that unpack it keep
working. The column was backfilled across all **1,807** existing rows — every
crop is still on disk, so none is blank — and 110 rows exceed 0.002.

The real fix is training data rather than filtering: 21 labeled empty glare
frames are now in the pool, so a retrain can learn that sparkle is not a
surfer. The column makes already-contaminated rows findable in the meantime.

### Glare batch labeled: the failure is hallucination, not degradation (2026-09-19)

Twelve glare frames labeled and merged (`data/cvat_out_coco/glare_12/`). Joel
uploaded the `glare_review/` diagnostic folder rather than the staged batch, so
the filenames carried the `glare0.0020_model34_` prefixes I had added for
review; stripped on import so they join `predictions.csv` and cannot
double-count against the existing pool. No duplicates.

**Pool: 149 images, 2,771 boxes.** Splits rebuilt to 82 train / 38 val / 29
test, all conserved.

**The result is cleaner than expected.** Of the twelve, nine are genuinely
empty and three hold surfers — and on the three that hold surfers the detector
is essentially right:

| glare | labeled | model | error |
|---:|---:|---:|---:|
| 0.0020 | 36 | 34 | -2 |
| 0.0070 | 21 | 21 | 0 |
| 0.0815 | 9 | 9 | 0 |
| 0.0032 | 0 | 31 | **+31** |
| 0.0189 | 0 | 23 | **+23** |
| 0.0277 | 0 | 40 | **+40** |
| 0.0368 | 0 | 38 | **+38** |

Across the twelve: **66 real boxes against 205 detections, +139**. But every
bit of that error is on empty water. **Glare does not degrade counting when
surfers are present — it invents surfers when they are absent.** That is a
much more tractable failure than "the model can't see through glare", and it
is exactly what a retrain on labeled empty glare frames should fix.

It also retires the gate idea for good. A filter keyed on glare would have
thrown away the 36-, 21- and 9-surfer frames the model already counts
correctly, to suppress errors on frames that contain nothing worth counting.

Joel also noted the 0.0020 frame is mostly **foam, not glare** — consistent
with the earlier finding that the measure cannot separate the two, and with
the detector handling it fine (34 against 36).

**Balance in the pool is now 5 glare-with-surfers frames (74 boxes) against 16
empty ones.** Still skewed toward empty, which is the direction that risks
teaching suppression, but the 74 boxes now include a 36-surfer and a 21-surfer
frame rather than the 8 boxes it held this morning. Worth re-checking after the
retrain: if recall drops specifically on glare frames with surfers, the balance
needs more of them.

### Five more glare-with-surfers frames; yesterday's clean story was too clean (2026-09-20)

Joel picked the five frames from batch 03 that actually contained surfers and
labeled them (`data/cvat_out_coco/glare_more_5/`, **145 boxes**). One,
`crop2026-03-12_11-59-00`, had already been labeled in the glare_12 batch; the
newer pass (37 boxes against 36) supersedes it and the older copy was removed,
so the pool holds no duplicate.

**Pool: 153 images, 2,880 boxes.** Splits 85 / 39 / 29.

**The correction.** Yesterday's entry concluded from three frames that glare
"does not degrade counting when surfers are present — it invents surfers when
they are absent". With 25 glare frames now labeled, that is too clean. Mean
detector error on glare frames, by how many surfers are really there:

| real surfers | frames | mean error |
|---|---:|---:|
| 0 | 16 | **+15.9** |
| 1-15 | 4 | **+15.2** |
| 16+ | 5 | +3.2 |

For contrast, non-glare labeled frames average **-1.8**.

So glare adds a roughly fixed quantity of phantom detections — on the order of
15 — regardless of whether anyone is out. It looks harmless on a crowded frame
because 15 phantoms against 37 real surfers is swamped, and catastrophic on an
empty one. The worst case in the new batch is
`crop2025-11-10_10-20-00`: **10 real surfers, 39 detected, +29**.

Two things that do *not* explain it: glare fraction itself (correlation with
error **-0.175**, i.e. none) and anything monotonic — the two heaviest-glare
frames in the pool, at 0.0815 and 0.0841, score errors of **0** and +15. The
measure says how much bright water is in frame, not how much the detector will
hallucinate on it.

**Balance is now 9 glare-with-surfers frames (183 boxes) against 16 empty**, up
from 2 frames and 8 boxes two days ago. That is a reasonable footing for a
retrain: enough empty glare to teach "sparkle is not a surfer", and enough
populated glare — including 37-, 31- and 30-surfer frames — to stop it learning
"glare means nobody is there".

### Birds stay unboxed; first one recorded (2026-09-20)

Joel found a bird at the top of `crop2026-08-09_08-23-00.jpg` and asked whether
it needed a pose value or its own CVAT label. Neither: every box exports as
class `Surfer` regardless of attributes, so a `bird` pose would train the
detector that birds are surfers, and a separate `Bird` label would make this a
two-class problem that `detect_surfers.py` would count anyway. Leaving it
unboxed makes it background, which is exactly the lesson wanted from a known
false-positive source.

Recorded in `analysis/training_data_expansion/known_bird_frames.txt` so a
retrain can be checked for bird false positives on a frame where one is known
to be. The bird is **foreground-sized at top-right**, consistent with the
earlier finding that birds here are not reliably small — so a box-size filter
would not catch it.

### Perspective: surfers are 2x bigger at the bottom, and recall is worst at both edges (2026-09-20)

Joel asked whether the depth/scale gradient in the frame could be exploited,
and noted that detail is also lower toward the top. Measured on the 2,880
labeled boxes.

**The scale gradient is real and large.** Median box height runs 7.3px in the
top 30 rows to 13.5px in the bottom 30 — roughly double. `sqrt(area)`
correlates with row at **r=+0.612**, fitting
`sqrt(area) = 0.0652*y + 7.78` with a residual sd of 3.19px.

**Using it as a false-positive filter is a dead end.** Scoring each detection
by how far its size departs from the expected size for its row, then running
the detector over the 30 labeled empty frames (every box a false positive): a
`|z|>2` rule removes **21 of 264** false positives, 8%, while also discarding
4.8% of genuine labeled boxes. The phantoms are not anomalously sized — median
z is -0.76, well within the normal spread. Glare sparkle apparently looks like
a plausibly-sized surfer for wherever it happens to fall.

**Recall by row is the useful result, and it is U-shaped** — held-out frames
only, IoU >= 0.3:

| rows | depth | boxes | recall |
|---|---|---:|---:|
| 0-30 | far | 52 | **61.5%** |
| 30-60 | far | 416 | 91.1% |
| 60-90 | mid | 359 | 91.6% |
| 90-120 | mid | 193 | 81.9% |
| 120-150 | near | 132 | 71.2% |
| 150-180 | near | 57 | **64.9%** |

Both edges fail and the middle is fine. The top band is what Joel described —
smallest targets and least detail, 7px objects in haze. The bottom band is the
**whitewater zone**, and this is an independent confirmation of the 2026-08-29
finding, where a line of surfers sitting in or against the breaking-wave foam
had almost no boxes on them. That observation was a single frame; it now has
57 held-out boxes behind it at 64.9%.

Both edges are also where the training data is thinnest: of 2,880 labeled
boxes, 233 fall in the top band and 139 in the bottom, against 969 in the
30-60 band alone. Thin data and hard conditions coincide, so the two
explanations are not separable from this evidence alone.

**Ranking against the standing priorities:** fog remains first (hazy frames
detect at 0.30 of truth, and the fog batch is staged but unlabeled). The
row-edge weakness is second and partly overlaps it — the top band's problem is
partly haze. No action taken; ideas recorded in
`model_and_feature_ideas.md`.

### Fog batch labeled: 19 frames, every one undercounted (2026-09-21)

The fog batch that motivated the whole retraining effort is labeled and merged
(`data/cvat_out_coco/fog_19/`): **19 frames, 546 boxes**, no duplicates, all
staged frames returned.

**Every frame was undercounted — not one exception.** The production detector
found **402 of 546** surfers, 74% of the real count, with per-frame errors from
-1 to -22. The canonical frame `crop2026-08-29_07-29-00` — the one Joel counted
49 on from the water on 2026-08-29 — labeled at 48 against 27 detected. The
bird frame `crop2026-08-09_08-23-00` came in at 46 against 24. This is the
opposite of glare (phantoms) and fully consistent with the earlier
image-haziness result (lap_var < 50 frames detecting at 0.30 of truth).

**Pool: 172 images, 3,426 boxes.** Splits 96 / 44 / 32. Hazy frames (lap_var <
50) now sit **11 in train, 5 in val, 5 in test** — up from zero in train, which
is what made the cancelled 2026-09-20 run unable to affect fog at all.

**Sequencing on CLAHE**, revising an earlier note: the 2026-08-25 result
(miss rate 74.9% → 43.4%) was CLAHE applied at *inference only* on a model
never trained on enhanced images. So training on plain images first is a valid
step. It measures what the fog labels alone buy; CLAHE at inference can then be
tested on the 10 held-out hazy frames with no further training, and training
*with* CLAHE is only worth doing if that test still shows a gain.

### Fog retrain results: the fog undercount is fixed; one mild regression (2026-09-21)

Trained `data/model_out/20260921_fog/` on the 172-image pool (96 train, with 11
hazy frames), same recipe as production (YOLOv8s, 60 epochs, 640px, same
augmentation), plain images with no CLAHE. Best checkpoint epoch 46; validation
precision 0.885 / recall 0.814 / mAP@0.5 0.868 / mAP@0.5:0.95 0.386 — on a
harder validation split than production's, so not comparable to its 0.856 /
0.820.

**Whole-frame counts, held-out frames neither model trained on (63 frames):**

| frames | n | real | old | new | MAE old → new |
|---|---:|---:|---:|---:|---|
| hazy (lap_var < 50) | 10 | 260 | 154 (59%) | 256 (98%) | 10.60 → 1.80 |
| glare | 10 | 45 | 153 (340%) | 37 (82%) | 11.20 → 0.80 |
| everything else | 43 | 723 | 652 (90%) | 728 (101%) | 2.49 → 0.77 |
| all | 63 | 1,028 | 959 (93%) | 1,021 (99%) | 5.16 → 0.94 |

**Test split only** — frames used neither for training nor for choosing the
checkpoint: hazy 48% → **95%** (MAE 14.60 → 2.20), all test frames MAE 8.00 →
0.88. The two catastrophic frames: `crop2026-08-09_07-29-00`, 46 real, old 19 →
new **48**; `crop2026-08-03_10-02-00`, 30 real, old 3 → new **24**.

**Other goals, held out:**

- **Prone recall 66.6% → 90.4%**; sitting 89.3% → 96.9%. The prone-sitting gap
  closed from 22.7 points to 6.5.
- **Recall improved in every image row**; the bottom (whitewater) band 45.3% →
  77.4% is still the weakest, the top band 77.2% → 89.9%.
- **Glare phantoms gone**: every empty glare frame now reads 0 (old model:
  +52, +15, +6 on three of them).
- **CLAHE is no longer needed.** At inference on the new model, hazy frames
  score 97% with CLAHE against 98% plain (MAE 2.00 vs 1.80). The fog labels did
  what enhancement used to, so neither inference-time nor train-time CLAHE is
  worth adding.
- **Bird frame**: neither model fires on the bird — but the frame is in the new
  model's training set, so this is not a generalization test.

**Independent human counts** — not CVAT labels, so they guard against the new
model merely learning the current labeling style:

- `model_spotcheck_50`, 36 frames excluding any in the new training set: human
  total 526, old 446 (85%), new **540 (103%)**. MAE 2.61 → **1.28**, bias
  -2.22 → **+0.39**. On 30+ surfer frames, bias -11.80 → **-0.80**.
- `count_60sec_var`, 70 frames — **the new model is worse here**: human 1,274,
  old 1,249 (98%), new 1,365 (107%). MAE 1.24 → **1.90**, bias -0.36 →
  **+1.30**. Per clip the new model runs +1.6 to +3.4 high on 5 of 7, where the
  old stayed within ±1.6. All 7 clips come from one clear day (2026-08-27), so
  this is effectively seven ordinary-condition scenes, not 70 independent
  frames.

**Two regressions, both mild:**

1. **A small overcount in clear, ordinary conditions**, ~+3-7% (103% on the
   spot-check set, 107% on the 60-second set). The old model sat *under* in the
   same conditions (85%, 98%), so the net error is still much smaller, but the
   sign flipped. The 0.195 confidence threshold was tuned for the old weights;
   re-tuning it on these weights is already on the list (per-row and per-hour
   threshold sweep) and is the natural fix.
2. **Slight suppression on glare frames that do contain surfers**: 37 real →
   31 (old 35); 3 real → 1 (old 20, which was mostly phantoms). The imbalance
   concern — 16 empty glare frames against 9 populated — showing up as
   predicted, at small scale.

Not adopted yet: production `MODEL_PATH` is unchanged pending Joel's decision.

### Retrained detector adopted into production (2026-09-21)

Joel approved the switch. `MODEL_PATH` in `.env` now points at
`data/model_out/20260921_fog/train/weights/best.pt`, so tonight's LaunchAgent
run — `local_pipeline.sh` and `daily_chart.sh` both load `.env` — detects with
the retrained model. Confirmed the pipeline resolves that path.

Also updated to describe the model actually running:

- **Chart footer** constants: precision 0.88461 / recall 0.81342 (epoch 46,
  training log), replacing the October model's 0.85634 / 0.82047. The footer
  names the Sept 2026 retrain.
- **README "Detector Training Metrics"**, including the chart, regenerated from
  the new run's log. The chart script now marks the *deployed* checkpoint with a
  dashed line and quotes its numbers rather than the final epoch's — the same
  epoch-60-vs-best.pt confusion fixed on 2026-09-11. The README also now
  records what the new chart shows: **validation DFL loss creeps up after about
  epoch 40** while training DFL keeps falling, a mild overfitting signal the
  October run did not have, and why the checkpoint comes from epoch 46.
- **Today's chart and detection animation** regenerated on the new model, so
  what the README shows matches what production runs.

**Deliberately not changed, pending Joel:** the code default `MODEL_PATH` and
the weights committed to the public repo are still the October 2025 model. The
retrained weights have not been published, and the README says so where it
explains `eval_detector.py`'s reconciliation. That decision is tied to a
dataset-publication problem found during this change (next entry).

`CLAUDE.md` gained a rule: never change a `.env` value without Joel's explicit
approval, every time.

### Old vs new detector on Sept 14 detections and the Sept 17 forecast (2026-09-21)

Joel asked to re-run the Sept 14 detection animation and the Sept 17 forecast
on the new detector, to look for undercount fixes and tighter forecast ranges.
Comparison-only, in `data/compare_detector_20260921/` (gitignored): production
`predictions.csv`, the training table and the README are untouched.

A forecast does not change just because the detector does — the forecast model
learns from `predictions.csv`, whose counts all came from the old detector. So
the full history (1,637 quality-passed frames, 11 minutes) was recounted with
the new detector, a second training table built from it, and both forecast
models trained on data through Sept 16 only, so the detector is the only
difference.

**Sept 14:** old 72 surfers across the day, new 66. A quiet day, so the fog and
crowding fixes do not show. At 12:35 PM the new model keeps 3 of the far-lineup
specks where the old kept 9; there appear to be more specks than either boxed.
Unresolved without a human count.

**Forecast ranges got wider, not tighter.** Sept 17: mean 80% width 17.3 → 23.7
(+37%), unchanged relative to the predicted count, point predictions nearly
identical (mean error 7.8 vs 7.7). Across the whole dataset, width 20.9 → 22.9
(+10%) while coverage goes **73.1% → 83.1%** against a claimed 80%. Two
mechanisms: removing glare phantoms raises genuine zero-surfer hours from 11.9%
to 15.4%, pinning the lower edge at 0; and fewer misses on busy hours raise the
upper edge. The old ranges were overconfident; the new ones are calibrated.

**Collection quirk found:** Sept 16 and 17 each have 30 frames — two clips per
hour, 9 minutes apart (06:17 and 06:26, 07:11 and 07:20, …). Sept 16 had several
manual pipeline runs during the LaunchAgent fixes, and each run chose its own
clip times; the extra frames have no predictor rows and drop out of training.
Clip times depend on when a run starts rather than a fixed schedule. Not acted
on.

### Double clip schedules explained and fixed; labeled data untracked (2026-09-21)

**The Sept 16-17 extra clips were not caused by manual runs**, as I said
earlier — correction. A day's first clip snaps to the Surfline window at or
before first light, and every later clip is chained from it. First light for
*today* comes from Surfline's live forecast; for the 5-day backfill it comes
from astral, which runs about 1.5 minutes earlier (06:28:53 vs Surfline's
06:30:16 on 2026-09-21). On Sept 16 and 17, astral's first light (06:24:44,
06:25:34) snapped to 06:17 while Surfline's snapped to 06:26, so each day was
collected once as "today" on the 06:26 schedule and again during backfill on
06:17. The same drift explains the permanent shift from a 06:17 schedule
(through Sept 15) to 06:26 (from Sept 18): first light moves about a minute a
day in September and crosses a 9-minute boundary roughly every 9 days.

**Kept the 06:26 schedule** on both days — the one collected as "today", which
the same rule also reproduces on every neighbouring day. It holds all 15
predictor rows per day; the 06:17 set held none and was in no labeled or review
set. Removed 30 rows from `predictions.csv` (1,822 → 1,792), with 90 crop files
and 30 clip folders moved to a local backup rather than deleted.

**Fixed so it cannot recur.** Without a fix, tonight's backfill would have
re-downloaded Sept 17's 06:17 set, since that day is still inside the 5-day
window. `get_clips.py` now continues a day's existing schedule when it already
has clips (`existing_first_clip()`), and only computes from first light for a
day with none, or with only failed downloads. Verified: Sept 16 and 17 now plan
06:26 onward; an empty day and a failed-download-only day both fall back to
first light.

**Labeled data untracked** (`15d3df5`), per Joel choosing to keep the dataset
local: `posture_57`, `batch01_73`, `winter_7`, `glare_12`, `glare_more_5` and
`fog_19` are gitignored with local copies intact. They remain in history from
their 2026-09-14 to 09-21 commits.

### Demo set and retrained weights published (2026-09-22)

Joel approved publishing a demo set and the retrained detector.

**`data/demo/`: 20 labeled frames, 498 boxes**, chosen from every labeled set to
cover the conditions that matter — 4 fog frames, 3 glare (1 with surfers, 2
empty), 5 from December, 3 of empty water, crowds of 0 to 56, light from 06:00
to 19:00, May to December. All 20 are frames the new detector never trained on
(11 from its test split, 9 from validation, which was used to pick the
checkpoint and so is slightly optimistic). Boxes are Joel's tightened
annotations, with poses. On the demo, the published detector finds **499
against 498 labeled**, average error 0.75 per frame. Runs with
`eval_detector.py --coco-dir data/demo --split test --skip-tile-metrics`.

**Retrained weights published** at
`data/model_out/20260921_fog/train/weights/best.pt`, with its `results.csv`,
and made the code default in `detect_surfers.py`. The October 2025 model stays
in the repo for comparison.

**A trap avoided while doing it:** the public `data/cvat_out_coco/splits/`
predate the retrain, and the new model trained on **9 of the 15 public val
images and 4 of the 10 public test images** (the re-split reshuffled the
original 57). Switching the default model without handling that would have let
anyone score it partly on its own training data. The run's training filenames
(names only) are now published as `train_filenames.txt`, and `eval_detector.py`
skips those frames in whole-frame counts and says so; it warns that
Ultralytics' per-box metrics cannot skip them. Verified on the public test
split: 4 of 10 frames excluded, 6 scored.

### Nested-box suppression added to the detector (2026-09-22)

Fixes the clear-day overcount traced to duplicate boxes on one surfer.
Cross-tile NMS suppresses by IoU (0.45), and a small box inside a larger one has
low IoU because the union is the whole large box, so both survived.
`suppress_contained()` in `detect_surfers.py` now runs after NMS and drops the
lower-confidence box of any pair whose overlap exceeds `CONTAINMENT_THRESH` of
the *smaller* box's area. Unit-checked: removes a nested pair, keeps separate
and merely touching boxes.

Threshold sweep, retrained model:

| threshold | held-out labeled (76) | 60-sec clear day (70) | spot-check human (36) |
|---|---|---|---|
| off | 100.5%, MAE 0.99 | 107.1%, MAE 1.90 | 102.7%, MAE 1.28 |
| 0.9 | 99.5%, 0.96 | 104.6%, 1.51 | 101.5%, 1.17 |
| 0.8 | 99.2%, 0.97 | 103.2%, 1.30 | 100.8%, 1.17 |
| **0.7** | **98.9%, 0.99** | **102.0%, 1.17** | **100.0%, 1.06** |
| 0.6 | 98.2%, 1.03 | 101.1%, 1.11 | 98.9%, 1.06 |
| 0.5 | 97.8%, 1.04 | 100.3%, 1.06 | 98.5%, 1.11 |

**Adopted 0.7.** Clear-day error down 38% (1.90 → 1.17), spot-check bias to
exactly 0.00, held-out labeled MAE unchanged. Below 0.7 the labeled and
spot-check sets start undercounting, which looks like merging genuinely
adjacent surfers.

**Stated plainly:** on the 20-frame demo set it is slightly worse — 491 against
498 labeled (was 499), MAE 0.75 → 0.85 — and the README's demo figures were
corrected to match what the default pipeline now produces. It helps both
independent human-count sets while costing a little on some labeled frames,
possibly where closely overlapping surfers were boxed separately. The threshold
was chosen on these same sets, so it is mildly tuned to them and should be
re-checked on fresh frames. It changes production counts from the next run:
about 1% lower on typical frames, about 5% lower on clear days.

### History recounted with the production detector (2026-09-22)

Joel approved rewriting historical counts. Every quality-passed row of
`predictions.csv` (1,623) was recounted with the production pipeline exactly as
it now runs — the September 2026 detector plus nested-box suppression at 0.7.
The comparison recount from 2026-09-21 was not reused, since it predated the
suppression step; reusing it would have left history and new rows counted two
different ways.

Only the count fields changed. Quality fields, `glare_frac` and the one
`human_count` (the 2026-08-29 frame, 49) were kept, rows stayed in order, and
the file was written through a temp file with a re-read of the live file first
so an overlapping pipeline append could not be lost (none occurred). Backup of
the previous file kept locally.

**1,128 of 1,623 counts changed; the total barely moved (-0.3%)**, because two
corrections offset each other:

| month | old | new | change |
|---|---:|---:|---:|
| 2025-10 | 12.7 | 12.0 | -0.7 |
| 2025-11 | 12.3 | 9.3 | **-3.0** |
| 2025-12 | 13.4 | 9.1 | **-4.3** |
| 2026-03 | 21.4 | 22.2 | +0.8 |
| 2026-05 | 16.8 | 16.7 | -0.1 |
| 2026-07 | 17.4 | 18.2 | +0.8 |
| 2026-08 | 16.4 | 17.7 | +1.3 |
| 2026-09 | 13.4 | 14.2 | +0.8 |

Winter falls by a quarter to a third — the glare phantoms coming out — and
summer rises as fog and crowd undercounts are fixed. Empty hours go from 10.9% to
15.3%. That confirms the 2026-09-19 suspicion that glare had been inflating the
winter rows and that the true winter drop is steeper than the tables showed.

Rebuilt from the recount: `training_features.csv` (1,622 rows), the monthly
averages table (November weekdays 8.3 → 6.1, December 11.8 → 7.7; September's
change also reflects six days added since the table was first built), and
today's chart, whose forecast retrains on this history each run.

Still describing the old counts, and recorded in `known_bugs.md` rather than
changed here: the README's calibration section and charts (B17), and the
published forecast release in `data/model_release/` (B18).

### Forecast write-ups and public release refreshed on the recounted history (2026-09-22)

Closes B17 and B18 in `known_bugs.md`.

**Calibration** (`plot_calibration.py`, same held-out split as before): 17%
vs 20%, 37% vs 40%, 52% vs 60%, **82% vs 80%** — up from 72%. But the 80%
figure is two offsetting tail errors: the real count falls below the band 4.6%
of the time (target 10%) and above it 13.5% (target 10%).

Checked with the same diagnostic that exposed the 2026-09-08 artifact rather
than taking the improvement at face value. The 10th-percentile model now
predicts **under 1 surfer for 72% of hours, median 0** — back most of the way
toward the floor (92.3% on 2026-09-08, 19.9% on 2026-09-10, both on the old
counts). It is not fully collapsed (prediction std 4.18, so the robust fitter's
check passes), but 68.6% of hours that do have surfers still get a lower bound
under 1. The cause is that the recount raised genuinely empty hours from 10.9%
to 15.3%, which pulls the 10th percentile toward zero. So the band's upper edge
is the informative one. The README section now says this directly, and it is
logged as B19 with a suggestion to model zeros separately (hurdle model).

**Fit** (`plot_fit_scatter.py`): held-out MAE **6.33 → 5.39**, bias -0.40, and
less regression to the mean — quiet hours +4.0 → +2.8, the ~46-surfer bucket
-14.8 → -11.3. Held-out sets differ in size (292 then, 325 now, with more data),
so these are directional. This corrects the 2026-09-12 claim that the
forecast's error floor was not label noise: frame-to-frame noise is small, but
systematic detector error — glare phantoms, fog misses — was part of the floor.
L01 amended.

**Public release** (`data/model_release/`) re-exported: 1,297 training rows
(unpublished), 325 held out, MAE 5.39, RMSE 7.58, 80% coverage 81.5%; verified
by `eval_surf_count_model.py` from the released files alone, reproducing its own
predictions to 5e-05. The export script had hardcoded a README coverage figure
(71.6%) into the release's `coverage_note`; it went stale the moment the counts
changed, so the note now explains the ladder-versus-pair difference without
quoting a number.

### Three-way comparison: how much of the gain came from the new images (2026-09-22)

Joel asked whether the detector's improvement can be attributed to the added
labels. Trained a third model to find out: **original 57 boxes in their
original split, plus the new images in their production split positions**
(`splits_ablation`, local only). It differs from production in two ways — the
57's looser boxes, and the stratified re-split — and from the October model in
one: the new images.

Scored on the **63 frames none of the three models trained on** (1,028 labeled
surfers), same post-processing for all three:

| condition | n | real | old (Oct 2025) | + new images | + new images & tighter boxes |
|---|---:|---:|---|---|---|
| hazy (lap_var<50) | 10 | 260 | 152 (58%), MAE 10.80 | 248 (95%), MAE 1.80 | 251 (97%), MAE 1.70 |
| glare | 10 | 45 | 149 (331%), MAE 10.80 | 30 (67%), MAE 1.70 | 37 (82%), MAE 0.80 |
| everything else | 43 | 723 | 647 (89%), MAE 2.47 | 731 (101%), MAE 1.16 | 721 (100%), MAE 0.88 |
| **all** | 63 | 1,028 | 948 (92%), **MAE 5.11** | 1,009 (98%), **MAE 1.35** | 1,009 (98%), **MAE 1.00** |

**The new images carry about 91% of the improvement** (MAE 5.11 → 1.35 of the
5.11 → 1.00 total); the tighter boxes plus the re-split carry the remaining 9%
(1.35 → 1.00). Fog and glare are fixed almost entirely by the added frames.

The box corrections earn their place on glare specifically: the middle model
**over-corrects**, finding only 67% of real surfers on glare frames against
production's 82%. Tightening the boxes appears to keep the glare correction
from overshooting into suppression.

Caveats: 63 frames, of which 10 hazy and 10 glare; the middle model differs
from production in two respects at once, so the 9% cannot be pinned on the box
corrections alone; and each model is a single training run, so run-to-run
variance is unmeasured.

### 2026-09-22 — Human review of the 46 out-of-window frames (B02)

46 frames recorded before first light or after last light had been passing the
quality gate. Joel reviewed every one by eye: **28 unusable**, **18 countable**
(a few grainy or blurry but still countable).

What the bad 28 had been contributing to training: **18 false zeros** — "nobody
out" from a frame nobody could see — plus **10 phantom counts totalling 17
surfers**. On the 18 countable frames the detector was fine: 86 against a human
96 (90%), MAE 1.22, bias −0.56, with one frame off by 6.

All 46 verdicts are now in the data. The 28 carry `quality_ok=False` /
`quality_reason=too_dark_human_review` with their counts cleared, and the 18
human counts are recorded. Quality-passed frames: 1,623 → 1,595; the training
table rebuilt to 1,594 rows.

**No automatic gate was added, because neither candidate rule survives contact
with the corpus.** A clock rule is wrong on its face — one frame 14 minutes
*before* first light is countable, while frames 0–4 minutes out are unusable;
usable light does not track the almanac. The image-based separator looked much
better: among these dim frames a *high* Laplacian variance means sensor noise
rather than detail, and `lap_var > 180` sorts 38 of the 46 correctly (22 of 28
unusable caught, 2 of 18 countable wrongly flagged).

Applied corpus-wide it collapses. `brightness < 90 and lap_var > 180` rejects
**462 of 1,595 quality-passed frames (29.0%)**, and the rejections are not at
night — they cluster in the **afternoon** (16:00 → 64, 17:00 → 52, 14:00 → 44)
and include **272 frames currently counting 5 or more surfers**, among them
2025-10-11 17:14 with 23. Overcast daylight is dim and real water texture is
sharp, so both conditions fire together constantly on good frames. Tightening
brightness only trades coverage for the same error: `< 85` still rejects 15.7%,
`< 80` 6.0%.

The separation is real but conditional on the population it was measured in.
Any future rule has to be scoped to frames outside the first-light/last-light
window, and that is the open part of B02.

**Gate shipped, scoped (same day).** `detect_surfers.py` now applies the rule
where it was measured and nowhere else: a frame recorded before first light or
after last light and carrying `lap_var > 180` is rejected as
`night_sensor_noise`. The light window is computed offline with astral rather
than the live Surfline fetch, so a backfill run makes no network call per frame.

Measured cost on the existing corpus: **2 frames** of 1,595 — the same two
countable frames the rule mis-sorts on the review set (2026-09-07 06:17 and
2026-09-09 06:17, counted 14 and 10 by hand). Their human counts stay as the
review recorded them; a human count outranks the heuristic, so no history was
re-marked. Everything else the rule would catch is already marked unusable.

### 2026-09-22 — Confidence threshold re-swept for the fog model (B05)

`CONF_THRESH = 0.195` was tuned on the October 2025 weights. `code/tune_confidence.py`
re-measures it on **76 held-out frames (1,419 labeled surfers)** from `splits_v2`,
with the fog model's 96 training frames excluded. Inference runs once per frame at a
0.02 floor and each candidate threshold is applied to the cached boxes; that is
equivalent to re-running detection, because NMS and containment suppression are both
score-ordered and the zone filter is per-box, so low-scoring boxes can never displace
high-scoring ones. The script asserts the equivalence against the production path.

**0.195 stands.** Whole-frame count MAE bottoms out at 0.200 (MAE 0.99, bias −0.22),
which is where production already is, and the F1 surface is nearly flat — 0.848 to
0.855 across the whole 0.125–0.425 range:

| conf | precision | recall | F1 | count MAE | count bias |
|---:|---:|---:|---:|---:|---:|
| 0.100 | 0.839 | 0.860 | 0.849 | 1.17 | +0.49 |
| 0.150 | 0.850 | 0.851 | 0.851 | 1.08 | +0.03 |
| **0.195** | **0.859** | **0.850** | **0.854** | **0.99** | **−0.20** |
| 0.250 | 0.863 | 0.841 | 0.852 | 1.11 | −0.47 |
| 0.350 | 0.878 | 0.832 | 0.855 | 1.32 | −0.97 |
| 0.450 | 0.890 | 0.815 | 0.851 | 1.82 | −1.58 |

F1 peaks at 0.350, but only by 0.001 over production while the count bias worsens from
−0.20 to −0.97. Counting is the product, so the MAE optimum wins.

**The row-gradient idea does not pay.** Recall by row band at production is bottom 78%,
middle 86%, top 84% — the whitewater band is genuinely weakest (B03). But loosening it
barely moves: a bottom-band threshold of 0.08 with 0.20 elsewhere gives MAE 0.96 against
0.99, a difference of **−0.026 with a 95% bootstrap CI of [−0.145, +0.092]**, changing
any prediction on only 19 of 76 frames. Linear gradients from a stricter top to a looser
bottom were slightly *worse* (MAE 1.08). B03 needs labeled whitewater examples, not a
threshold.

**The dawn/dusk threshold idea could not be tested.** The hourly breakdown is too thin:
25 of the 76 held-out frames are the original 2025 captures whose filenames carry no
time at all, and the remaining 51 spread across 13 hours, with only 2 frames each at
06:00 and 19:00. Testing it needs labeled frames sampled deliberately from the ends of
the day.

### 2026-09-22 — B19: the pinned lower bound un-pinned itself, and a hurdle model tested

B19 recorded that the forecast's 10th-percentile model predicted under one
surfer for 72% of hours, so the 80% band's apparent 82% coverage came partly
from a floor at zero rather than from knowledge. Re-measuring after the
night-frame review (B02) shows **the premise no longer holds**:

| | before the night fix | after |
|---|---:|---:|
| lower bound under 1 surfer | 72% of hours | **22%** |
| 80% band misses low (target 10%) | 4.6% | **11.9%** |
| 80% band misses high (target 10%) | 13.5% | **12.5%** |
| 80% band coverage (target 80%) | 82% | **75.5%** |

The 28 unusable frames removed by the review had been entering the record as
empty hours and phantom counts. Taking them out cut the excess zero-inflation
that was holding the lower quantile on the floor. Coverage *fell* because the
interval became informative — both edges can now actually be missed, and the
band is plainly overconfident rather than flatteringly wide. This is the second
time this number has moved for exactly this reason (the first was the 2026-09-08
swell-data correction), so the README now states the rule outright: a coverage
number near target is only good news once both edges can be missed.

**The hurdle model was tested anyway**, since zero-inflation is real at 15% empty
hours. `code/eval_hurdle_model.py` fits P(anyone out) as a classifier and the
count quantiles on the positive rows only, then composes them back: for a target
quantile q, predict 0 when P(empty) exceeds q, else the conditional quantile at
(q − p_zero) / (1 − p_zero).

It is consistently better on the proper scoring rule and consistently sharper:

| seed | baseline pinball | hurdle | delta | baseline MAE | hurdle MAE |
|---:|---:|---:|---:|---:|---:|
| 42 | 2.4197 | 2.3481 | −0.0716 | 6.11 | 6.03 |
| 7 | 2.4947 | 2.4238 | −0.0709 | 6.21 | 6.10 |
| 13 | 2.4270 | 2.2901 | −0.1369 | 5.97 | 5.80 |
| 2026 | 2.1657 | 2.1178 | −0.0479 | 5.50 | 5.34 |
| 99 | 2.3834 | 2.3255 | −0.0579 | 6.05 | 5.96 |

Better pinball on 5 of 5 seeds (mean −0.077, about 3%; on seed 42 the bootstrap
CI is [−0.112, −0.032], excluding zero) and better median MAE on 5 of 5. The
middle intervals also land closer to target — on seed 42, 23.2% against 17.9%
at the 20% level and 56.4% against 51.7% at the 60% level.

**Not adopted.** The 80% coverage moves the wrong way on 3 of 5 seeds (79.6% →
72.7% on one), so this is a sharper model rather than a strictly better one, and
the 80% band is what the public chart shows. Swapping the model family also means
re-exporting the public release. That trade is Joel's call, not a metric's.

### 2026-09-22 — Forecast release re-exported; comparison scenes rebuilt; birds confirmed

**Release re-exported** on the corrected data, now that the night-frame review has
removed 28 unusable frames. The published bundle was fitted before that fix and
still contained the false zeros. New figures: 1,275 training rows (unpublished),
**319 held out**, MAE 5.58, RMSE 8.05, bias −1.03, 80% interval coverage 75.2%.
MAE is nominally worse than the 5.39 it replaces, which is expected — removing
false empty hours takes away easy rows, so the same model is now being scored on
a harder and more truthful test set. README and `PROJECT_FILES.md` figures updated
(the latter was still quoting 292 held-out and 1,165 training rows from an older
export).

**Clear-day comparison scenes rebuilt.** `data/compare_detector_20260921/clearday_scenes/`
was produced inline at 08:49, half an hour before nested-box suppression was
committed, so the new-model panels showed surfers boxed twice. There was no script
to regenerate them, so `code/compare_detector_scenes.py` now exists and runs *both*
models through the same current post-processing, isolating the weights. Set 5 went
from 20/21 boxes to 18/19. The doubling still visible in that scene is side-by-side
splits of one surfer, which containment suppression cannot catch (B06).

**Birds confirmed on held-out data, and a reflection counted as a surfer.**
Joel spotted two low-flying birds in the top of `set5_09_26/sec_21.jpg` — a frame
from the 60-second review set that no model trained on — and noted the tell:
their reflections are **completely detached**, sitting below them with water
visible between, because they are flying over the water rather than floating in
it. Measured:

| model | boxes in the bird region | what they landed on |
|---|---:|---|
| old (Oct 2025) | 2 | one per bird, conf 0.223 and 0.313 |
| new (Sept 2026) | 2 | both on the *first* bird — the bird at conf 0.719 and its reflection below at conf 0.316; the second bird is missed |

This closes the open question under B10, which had been waiting for a bird in a
frame outside the training set: birds are counted, on unseen data, by both models.
The reflection detection is new and separate — the bird box (y 69–75) and the
reflection box (y 77–83) are vertically adjacent rather than nested, so nested-box
suppression leaves both, since it compares intersection against the smaller box's
area and these barely touch. Human count for the frame is 16; the new model
returns 19.

The fix is training data, not a filter, and specifically **not** a box-size filter:
`crop2026-08-09_08-23-00` holds a foreground-sized bird, so a size rule would miss
it while deleting genuine distant surfers.

All of this now lives in `docs/non_surfer_objects.md`, a catalog of everything in
frame that isn't a surfer — birds and reflections, the tree bough and wind sock,
shore walkers, sun glare — with the visual tells, current handling, and test
frames for each. Kept private alongside the bug register.

**Published the object catalog (same day).** `docs/non_surfer_objects.md` is
tracked rather than gitignored, linked from the README's detection caption next
to the wind sock it already pointed out. Register IDs were stripped from it,
since the register itself stays private, and a note explains that the frame
names refer to working data that is not committed, with `data/demo/` offered as
the runnable alternative.

Publishing it surfaced a live bug: `plot_daily_prediction.py` rewrites the
README's chart section on every nightly run from captions hardcoded in the
script, so the corrected forecast blurb and the new link would both have been
silently reverted that night. The captions in the script are the actual source
of truth for that section; they now carry the corrected text, verified by
re-running the job and diffing the README to confirm it comes back byte-identical.

### 2026-09-22 — Documentation sweep

Checked every doc against the code after the day's changes. What was stale:

- **`HOW_IT_WORKS.md`** described a de-duplication step that stopped at NMS,
  never mentioning nested-box suppression; a quality gate with two rules rather
  than three; and a confidence threshold whose guidance predated the retrain.
  All three sections rewritten, including *why* the out-of-window night rule is
  scoped the way it is, since that is the part someone would otherwise
  "generalize" into the version that rejects 29% of the corpus. Added a
  limitations note pointing at the new object catalog, and corrected the
  glossary's epoch entry — the deployed weights are the best checkpoint
  (epoch 46), not the last of the 60 trained.
- **`CLAUDE.md`** pointed at `data/predictions.csv` and
  `data/surfline_predictors.csv`; the real paths are
  `data/predictions/predictions.csv` and
  `data/predictor_vars/surfline_predictors.csv`. This cost real time earlier in
  the day — a script failed with `FileNotFoundError` on the documented path. It
  also described a six-step pipeline that has nine steps, and a scheduler that
  is no longer the one in use — the job moved to launchd some time ago, and the
  file still described the old arrangement.
- **`misc_notes.md`** still described the frame-variability study as in
  progress. It concluded: three frames per clip, averaged. Sampling several
  times *within* the hour remains genuinely open and is now recorded as such,
  with the tradeoff named (clip storage and detection time against hourly
  resolution).
- **`model_and_feature_ideas.md`** had three sections overtaken by the day's
  work — conditional confidence thresholds, night detection, and the clear-day
  overcount. Each now carries its outcome, including the two ideas that were
  *refuted* rather than shipped, since the reasoning is the reusable part.
- **`PROJECT_FILES.md`** was still quoting 292 held-out and 1,165 training rows
  from an old export. Every script in `code/` is otherwise accounted for.

Also removed six uses of "honest"/"honestly" from this file, one of them
written earlier today. The word asserts something the reader should judge.

### 2026-09-22 — Detection animation: consistent boxes, bigger view, play callout

Joel noticed the animation drew green boxes on some frames and gray ones on
others. Two compounding causes, both fixed:

1. **Boxes were composited at 65% opacity** (`cv2.addWeighted`), so every box
   was really a blend of green and whatever water sat under it — a different
   color on every frame.
2. **Each frame built its own GIF palette.** The code called
   `convert("P", palette=ADAPTIVE)` per frame, despite a comment claiming a
   shared palette. A 2px box line covers a tiny share of a 1280px-wide strip,
   so on frames with more varied water the blended green was dropped as an
   unimportant color and snapped to the nearest gray.

Boxes are now drawn at full opacity in one exact color, and the palette is
built once from all frames together with that green, the banner white and black
appended explicitly rather than left to survive quantization on merit.
Dithering is off so flat colors stay flat. Verified: every one of the 14 frames
contains pixels of the exact box color, where previously some contained none.
The file also got *smaller*, 3.0 MB to 2.4 MB at the intermediate setting,
because undithered flat color compresses better.

**Sizing — tried cropping, reverted to full width.** The crop, not the upscale,
is what makes a surfer bigger on screen: GitHub scales the image to its ~880px
column either way, so apparent size is 880 over the kept width. Trimming 20% off
each end renders at 1.15x native, 25% at 1.38x, 30% at 1.72x.

The cost is real detections leaving the frame. Measured against 2026-09-21's 186
detections: 0.20 keeps 83% of them in view, 0.25 keeps 73%, 0.30 keeps 56%. At
0.30 the animation's last frame read "0 surfers detected" for an hour that
actually had one, because that surfer sat outside the crop. A demonstration image
whose printed count contradicts the data it is demonstrating is worse than small
surfers, so **`SIDE_CROP_FRAC` is back to 0.0** and every frame's count now
matches `predictions.csv` exactly. `GIF_UPSCALE` is 1.5, putting the full 1280px
strip at 1920px — above 2x GitHub's column, so it stays sharp on high-DPI
displays without bloating the file. Final image 1920x316, 2.4 MB.

**Play callout.** GitHub does not autoplay a README GIF — it shows the first
frame with a small play button in the top-right corner that readers miss. The
first frame now carries "Click Play Here -->" in the same green, on a dark
plate, pointing at where that button appears. The first placement put the arrow
directly under the button, which covered it. A fixed 90px offset fixed it at one
width and broke again at another: GitHub's button is a fixed size in CSS pixels
while the image is scaled to fit the column, so the same pixel offset buys less
clearance as the image gets wider, and at full width the arrow was partly covered
again. `PLAY_BUTTON_CLEARANCE_FRAC` (0.13 of image width) replaces it — about 270
pixels at 1920 wide, roughly 124 on screen, which holds at any zoom level.

### 2026-09-22 — Evening forecast-vs-actual email

Each evening the pipeline now emails the day's forecast with the day's actual
hourly counts drawn over it (`code/email_daily_report.py`, step 10). The chart
shows the forecast median and 80% band with the real counts on top, and the body
carries an hour-by-hour table plus average miss, bias, and how many hours landed
inside the band.

**This required recording forecasts, which the project had never done.** A
forecast existed only as pixels in a PNG, so there was no way to ask afterwards
what had been predicted. `plot_daily_prediction.py` now writes
`data/forecasts/forecast_<date>.csv` when it makes a forecast — one row per hour
with the point estimate, both band edges, weather and tide. It never overwrites
an existing file, because the value of the record is that it was written *before*
the day happened; a later run on the same date would have more data and would
quietly flatter history.

Step 10 runs after step 9 for that reason: step 9 records tomorrow's forecast,
and tomorrow's email scores it.

For days predating the record, `--allow-reconstruct` refits on rows strictly
before the target date and predicts it. The chart footer and the email body both
state plainly when a forecast was reconstructed rather than recorded — it is a
re-enactment, and a model fit today has seen months the original had not.

The trial run (2026-09-21, reconstructed) reported an average miss of 3.8
surfers, bias −1.9, and 14 of 14 hours inside the 80% range. The band being that
reliable is partly its width: the afternoon range ran 7-35 surfers.

`send_email.py` gained optional attachments. A missing attachment raises rather
than sending the report without it, since a daily email whose chart silently
failed to attach looks the same as one with nothing to say.

**Report extended the same day.** Joel asked for tide on the report chart, on a
right-hand axis, to test whether the midday crowd peak the forecast keeps
missing tracks the tide. On 2026-09-21 it does, cleanly: the count peaked at 30
at 1:38 PM while the tide sat at 3.12 ft, against a day low of 3.06 ft at 2 PM
and a morning high of 4.00 ft. The forecast called 19.7 for that hour. Tide is
already the model's strongest predictor, so the miss is not that it lacks the
signal — it is that the model regresses to the mean on crowded hours (L02).

The actual-count line is coral rather than lime, because the tide line is lime:
two lime lines would defeat the one comparison the chart exists to support.

The email also attaches detector frames from the day's extremes — busiest hour,
an empty hour if there was one, and the quietest hour above zero — so the
counting can be judged by eye where it is least trustworthy. On 2026-09-21 that
is 1:38 PM (30 detected) and 7:02 PM (1 detected); no hour that day was empty,
and the email says so rather than silently omitting the frame.

**Animation tuning and page placement (2026-09-22, later).** Four changes at
Joel's request: 2 seconds per frame instead of 1, boxes at 90% opacity instead
of fully opaque, confidence numbers dropped as clutter, and the animation moved
to sit directly under the "Project Summary" heading at the top of the README,
with the forecast chart staying further down.

The opacity change needed care, since 65% opacity was half of what made boxes
render gray in the first place. Two things keep it safe at 90%: the shared
palette now holds 256 colors rather than 128, and 90% stays close enough to the
reserved green that quantization lands every blended box pixel on a single
entry. Verified frame by frame — frames 1-13 all render box pixels at exactly
(151, 215, 91), one uniform color, rather than drifting per frame. Frame 0
differs only because it also carries the pure-green play callout.

Moving the animation meant splitting the README writer. It used to rewrite one
marked block containing both images; now there are two marker pairs
(`DETECTION_GIF_*` and `DAILY_CHART_*`), rewritten independently, so either can
move on the page without the nightly run dragging the other back. Checked for
idempotency by running twice and diffing: the second run changes nothing.

**README header image (2026-09-22).** The top of the README now opens with a
still: two surfers riding a wave, cropped 3:2 from `crop2025-10-15_11-50-00` —
the labeled pair at x=524 and x=556 — with open water to their left. Chosen from
ten candidates Joel reviewed. `make_hero_crop.py` gained `subject_x`/`subject_y`
for that framing: 0.5 centers the subject, and higher values push it right,
leaving room on the other side. 0.62 keeps both riders clear of the right edge
while still giving the open water Joel wanted.

The image is soft, and that is inherent: the pair occupies 61x30 pixels in the
source, because the camera is far offshore. Joel accepted that explicitly.

The animation went back above the forecast chart, so the two-marker split made
for the brief period it sat at the top was reverted to the single rewritten
block. The hero image sits deliberately *outside* those markers, which is what
keeps the nightly rewrite from touching it — verified by running the job twice
and diffing.

Also fixed a rendering bug in the summary: the line about why crowd size matters
ended `expect. _**`, and the space before the closing underscore broke the
emphasis, so the literal underscores were showing on the page.

### 2026-09-22 (evening) — First nightly run of the report failed; two findings

The 20:30 run sent a failure email. Step 10, the new evening report, raised
`RuntimeError: No feature rows for 2026-09-22`. Steps 1-9 all succeeded.

**Immediate cause, and the real one underneath.** Surfline's `weather` and
`energy` endpoints both returned **403** during step 5, so five predictor columns
— `temperature_f`, `pressure_mb`, `weather_condition`, `energy_offshore_kj`,
`energy_nearshore_kj` — came back empty for every one of the day's 14 counted
hours. Those rows still reach `training_features.csv`, but `load_and_prepare()`
drops any row with a missing numeric feature, so the day vanished before the
report could reconstruct a forecast for it, and the script treated that as fatal.

**Fix 1 — the report degrades instead of failing.** A missing forecast now costs
the forecast overlay and nothing else: the email still carries the day's counts,
the tide line and the detector frames, and states plainly why no forecast is
shown, naming the empty columns. The chart footer says the same. Verified by
re-running against 2026-09-22.

**Fix 2 — B20 logged, not fixed.** The deeper problem is that a transient 403
permanently costs a day of training data: these endpoints are forward-looking
only, so no later run can refill 2026-09-22. It wants a retry inside the fetch
or an alternate source. First occurrence, so it is logged and watched rather
than solved on one data point.

Also corrected a wording trap in the frames: the banner said "28 detected" for
an hour whose recorded count is 29. Both numbers are right — the frame shows one
frame's boxes, while the hour's count is the mean of three — so the banner now
reads "28 in this frame (hour counted 29)".

**Animation becomes look-then-reveal (2026-09-22, Joel's idea).** Each hour now
appears twice: the bare frame for 2.5 seconds, captioned "how many surfers can
you spot?", then the identical frame with the boxes drawn for 2 seconds,
captioned with the count. It turns the animation from something to watch into
something to play along with, and it shows rather than asserts how hard these
detections are — the surfers really are just dark specks until they are marked.

Implementation notes. `render_detection_frame()` gained `draw_boxes` and an
optional precomputed `boxes` argument, so both halves of a pair come from one
inference pass and differ *only* by the annotation. The first version called the
renderer twice and ran the model twice per hour, roughly doubling an already
CPU-bound step. Per-frame durations replace the single `GIF_FRAME_MS`: the bare
frame holds longer because it is the half asking the viewer to do something.

The sidecar and the return value now report *hours*, not frames, since frames
are twice the hours and the caption is written in hours.

Cost: the file roughly doubled, 2.6 MB to 5.9 MB, for 14 hours at 1920x316.
`GIF_UPSCALE` then dropped 1.5 to 1.25 to claw some of that back — 1600x271
and 4.5 MB, still well above GitHub's ~880px column, so nothing is visibly
lost on screen.

### 2026-09-23 — `watch_live.py`: schema drift fixed, and it now asks before waiting

Joel asked whether readers of the repo can really spot-test the pipeline from
the live stream. Verified end to end with `SURFLINE_ACCESS_TOKEN` and
`SURFLINE_CAMERA_ID` removed from the environment: the stream resolves, records,
cuts three frames and runs the gate. **Yes — no account needed.**

Two things came out of checking.

**A silent column shift (F38).** When `glare_frac` joined the detection schema,
an existing `live_predictions.csv` kept its 15-column header while
`ds.append_row()` began writing 16 values, so every field from `glare_frac`
onward shifted by one — a reader got `glare_frac`'s value where `human_count`
should be, with nothing erroring. `migrate_csv_header()` now runs at startup and
rewrites the file to the current schema, re-keying pre-change rows by name and
already-shifted rows by position, keeping the original as a `.bak`. Verified on
the real file: the shifted row was repaired.

**Night behaviour now asks (Joel's call).** The camera streams around the clock,
but a night frame is unusable, so the script used to wait silently until first
light. For someone trying it out that looks like a hang, and it quietly assumes
they will leave a machine awake all night. It now says what time it is, that the
frame would be rejected, and asks whether to wait — naming the hours and the
requirement to stay awake. Declining exits cleanly. Non-interactive callers, and
`--wait`, keep the old waiting behaviour, since there is nobody there to answer.

**On whether the whole pipeline could drop the token:** it could, but the token
is not buying authentication so much as *rewind*. The live stream has no past.
Measured on this project's own data since 2026-08-15: 36 days have counted hours
while the pipeline only ran on 21 of them — **221 of 527 recent counted hours,
42%, exist only because a later run backfilled days the laptop slept through.**
A live-only pipeline would trade that for a machine that must be awake every
daylight hour, forever.

### 2026-09-23 — Forecast log, and two audits

**One file for forecasts and actuals.** The two halves lived apart: per-day
forecast records in `data/forecasts/forecast_<date>.csv` and counts in
`predictions.csv`. `code/build_forecast_log.py` now writes
`data/forecasts/forecast_log.csv` — one row per forecast hour with the
prediction, the band, the actual, the error, whether the actual landed inside
the band, and the lead time in days. It is **rebuilt from the sources rather
than appended to**, so it can never drift from them, and hours with no actual
yet are kept with empty columns so the file also shows what is outstanding. It
runs nightly from the evening report. Right now it holds 14 outstanding hours
and nothing scored, because forecast recording only started on 2026-09-22.

**Audit: are we retraining every day?** Yes — `plot_daily_prediction.py` refits
from scratch on every run: three quantile models, a point model, and a
15-repeat permutation importance whose only job is to print the footer's top
predictors.

Measured cost of that choice, which is not the CPU time. Fitting the median
model on data through 2026-09-21 and again through 2026-09-22 — **14 new rows,
0.9% of 1,594** — and comparing predictions on the same 101 recent hours:

| | |
|---|---:|
| mean absolute change from one extra day | **0.78 surfers** |
| largest single change | 3.35 |
| hours changing by more than 1 surfer | 33 of 101 |
| hours changing at all | 101 of 101 |

So a published forecast moves by about 0.8 surfers a day for reasons that have
nothing to do with changing conditions — roughly 15% of the model's own 5.4 MAE,
pure refit churn on a small dataset. The recommendation is to fit on a schedule
(weekly, or on N new rows), persist the model, and load it daily: the chart
already stamps a training snapshot in its footer, so the provenance slot exists.
Not implemented yet — it touches a file another task is editing.

**Audit: request volume against the 403s.** See the entry below.

### 2026-09-23 — Request-rate audit against the 403s

Every script that contacts `services.surfline.com`, and what one nightly run
actually sends. Counts are from the 2026-09-22 run's own log plus the call sites.

| step | script | requests to services.surfline.com | spacing |
|---|---|---:|---|
| 1 | `get_clips.py` | 1 `sunlight` + 1 POST per clip needing download (15 that night) | 0.35s + up to 0.25s jitter |
| 5 | `get_surf_predictors.py` | 8 (one per forecast endpoint) | **none** |
| 7 | `build_training_features.py` | 1 `sunlight` | n/a |
| 9 | `plot_daily_prediction.py` | 8 (**the same eight again**) + 1 `sunlight` | **none** |
| 10 | `email_daily_report.py` | 0 — reads local files only | n/a |

About 34 requests in roughly two minutes. The average rate is mild; the shape is
not. **The eight forecast endpoints are fetched back to back with no delay, twice
per run, about 50 seconds apart** — the same eight values, because step 9 re-fetches
what step 5 already wrote to `surfline_predictors.csv`. Half of that traffic is
redundant by construction.

`sunlight` was worse per unit of value: three identical requests a night for a
number that changes once a day, and in `watch_live.py` **one per collection
cycle — about 87 over a daylight day** at the default 9-minute interval. That is
in the script the README invites readers to run.

**So: no, the request pattern was not in line with the backoff.** The retry
schedule now waits 20s/60s/150s after a 403, but normal traffic still went out in
unspaced bursts. Politeness in the retry does not excuse impoliteness in the
request.

**Fixed now:** `get_light_window()` caches per process and per date, so the live
`sunlight` endpoint is asked once a day instead of three times a night and 87
times a day in the watcher. Verified: five calls for one date produce one fetch.
The fallback is cached too — if the endpoint is refusing us, asking again in nine
minutes makes it worse, and astral is within a couple of minutes of the live
value anyway.

**Not fixed yet, and the bigger win:** spacing the eight-endpoint loop, and
having the chart reuse step 5's CSV instead of re-fetching. Both touch files a
concurrent task is editing, so they wait for that to land. Together they would cut
forecast-endpoint traffic in half and turn each remaining burst into a paced
sequence.

### 2026-09-23 — Time-series research, and a leaky validation split (B21)

Commissioned research into whether a time-series model would help the forecast.
The answer to that question is mostly no, but the investigation turned up
something more important about how accuracy has been measured all along.

**The reported accuracy is measured on a leaky split.** `fit_surfer_count_model.py`
uses `train_test_split(..., random_state=42)`. At roughly 13 rows per day, a
random 20% split puts hours from the same day on *both* sides: the model learns
that specific day's level from its own hours, then is scored on the rest of it.

Reproduced independently in-session, with a separate implementation:

| split | MAE |
|---|---:|
| random 80/20 (current practice) | **5.53** |
| whole days held out (5 splits: 6.35, 6.35, 6.98, 7.40, 6.68) | **6.75** |
| train on past, test on future (3 cutoffs: 7.40, 7.80, 7.49) | **7.57** |

So the day-ahead number is about **2 MAE worse** than the figure in the README
and in `data/model_release/release_metadata.json`. Two mechanisms: same-day
leakage, and no forward-in-time constraint across a real level shift (October to
November day-means of 12.1 and 9.4 against July and August at 18.9 and 18.1).
This is the standard argument against random CV on temporal data
(Hyndman, [Cross-validation for time series](https://robjhyndman.com/hyndsight/tscv/);
[FPP3 §5.10](https://otexts.com/fpp3/tscv.html)). Logged as **B21, P1** — it
distorts the reported quality of every forecast and every past model comparison.

**On time series specifically: not worth building.** The research measured the
headroom rather than assuming it.

- Weekly seasonality does not exist here: same-hour-last-week r = **0.014**.
  That removes the main selling point of SARIMAX, Prophet and TBATS.
- The hourly grid is **17.2% occupied** — nights are structurally absent and
  there are gaps of 51, 54 and 95 days — which rules out anything needing a
  regular grid.
- The project's own recorded hypothesis, "busy by 7am means busy all day", is
  **false**: r = 0.069 across 114 days.
- Day-level residual persistence is r = 0.354, and an *oracle* day-level shift
  would cut MAE only 7.39 to 6.29. That is the entire prize, with perfect
  foresight.
- Lag features tested: best combination 7.27 against 7.52, a 3.3% gain that was
  worse in 2 of 5 folds. An online level correction made things worse.

**One temporal idea does pay, and it is a different product:** a same-day
nowcast, carrying the previous observed hour's residual forward shrunk by its
0.541 correlation, cut walk-forward MAE **7.39 to 6.17 (−16.5%)**, better in 5
of 6 blocks. Recorded in the ideas doc; it answers "how busy at 3pm" from noon,
which the evening-before forecast cannot.

**One cheap cross-sectional idea also worth trying:** day-mean weather instead of
instantaneous. Beachgoers plan from the day's forecast rather than the conditions
at the moment they arrive; tested here, 7.52 to 7.33. It may explain part of L05
("weather carries little signal"). The supporting paper is
[Castelldefels beach attendance from video counts](https://doi.org/10.3390/jmse13061181),
whose full text could not be fetched — the replication on this project's data is
the evidence that matters.
### 2026-09-23 — Forecast extended to seven days, and a 1-5 crowd level

Two changes to the forecast, plus the measurement each one rests on.

**How far Surfline will actually forecast for an anonymous request.** The
project deliberately calls `services.surfline.com/kbyg/spots/forecasts/*`
with no access token (passing one 403s `rating`), and had been asking for
`days=2`. Probed one request per endpoint per value, spaced ~20s apart
because these endpoints have been intermittently refusing with Cloudflare
403s:

- `days=17`: `weather`, `rating`, `tides`, `surf`, `swells`, `wind` and
  `energy` all return **HTTP 400 `{"message":"Parameters out of bounds"}`**.
  `consistency` alone returns 200, with a full 408 rows (17 x 24 hours),
  every one populated.
- `days=8`: **all eight return 200** — 192 hourly rows each, 224 tide
  samples (~28/day, finer than hourly). Merging them through the existing
  `merge_into_by_hour()` gives all 17 Surfline predictor fields populated
  for all 24 hours of all 8 days. No thinning with lead time, no nulls.
- Open-Meteo's forecast API (the `real_*` features) serves
  `forecast_days=8` with 192 rows and no nulls in any of the five fields.

So the horizon is a cap on the `days` parameter, not a per-field or
per-lead-time thinning: within the cap, day 8 is as complete as day 1.
Tide included — worth stating explicitly, since tide is the top predictor
by permutation importance and is astronomically predictable, but `tides`
refuses `days=17` exactly like the rest, so what bounds it is the API and
not the physics. The exact ceiling is somewhere in 9..16 and was not
bisected: each probe is another request against endpoints that have been
refusing, and 8 is all a 7-day forecast needs.
`get_surf_predictors.FORECAST_MAX_DAYS = 8` records "verified to work",
not "the maximum", and `build_predictor_map(days=...)` clamps to it rather
than letting a larger ask return nothing at all.

**A seven-day chart, not a wider daily one.** `data/charts/latest_week.png`
is a day x hour grid — one row per day, one column per hour from first
light to last light, each cell coloured by crowd level with the predicted
count printed in it — plus a "busiest hour each day" side table. The daily
chart already carries a median line, a shaded 80% band, a tide curve on a
second axis, per-hour weather markers and labels, night shading and its own
table, at a width the README embeds fixed; seven days of that is ~100
hourly points and seven tide curves in the same space. The two also answer
different questions — "what does tomorrow look like hour by hour" wants the
interval and the tide, "which day should I go" wants one comparable number
per day-hour — so the week got the form its question needs and the daily
chart was left alone. Both charts come out of the same run and the same
already-fitted models: no second refit, and no extra API requests, since
one `build_predictor_map()` call covers the whole horizon.

**Predictors that run out are marked, not absorbed.** A gradient-boosted
tree returns a number whatever is missing — it just takes the "missing"
branch at every split using that feature — so an hour scored on fewer
inputs than the model was trained on looks exactly like a good one.
`predict_for_hour()` now counts, per hour, how many of the model's numeric
features are actually present. Hours missing any get the same coral
cross-hatch the charts already use for "no training data this hour",
a count in the point label, a line in the footer, and
`n_missing_predictors`/`missing_predictors` columns in the forecast CSV.
Exercised deliberately by dropping three predictor fields from day 4
onward: 56 hours hatched, footer line printed. On live data today it reads
zero, which is the measured normal case, not an untested path.

**Crowd level 1-5.** `code/crowd_rating.py` defines the bands as the
quintiles of the 1,594 hourly counts the model is fit on: **1 Empty 0-2,
2 Quiet 3-8, 3 Steady 9-16, 4 Busy 17-27, 5 Packed 28+** (24.2% / 17.1% /
19.3% / 19.6% / 19.9% of recorded hours — level 1 is oversized because
14.4% of hours are exactly zero and a quintile edge cannot split a tie).

The rating is **not** read off the median point estimate, and
`code/eval_crowd_rating.py` is why. On 319 held-out hours, of which 21.3%
are genuinely level 5:

| read off | exact | within 1 | mean level error | level-5 recall | share rated 5 |
|---|---|---|---|---|---|
| q0.50 (median) | 50.5% | 92.2% | +0.09 | 25.0% | 7.8% |
| q0.55 | 52.0% | 92.2% | +0.25 | 47.1% | 13.5% |
| **q0.60 (adopted)** | **50.8%** | **91.5%** | **+0.32** | **54.4%** | **16.9%** |
| q0.70 | 42.3% | 86.2% | +0.60 | 76.5% | 29.5% |
| q0.90 | 31.7% | 75.5% | +0.97 | 91.2% | 47.3% |

L02's regression to the mean shows up here as a *frequency* error rather
than a bias in the level number: the median's mean level error is a
near-perfect +0.09, yet it calls only 7.8% of hours level 5 where reality
has 19.9%, and catches 25% of the genuinely packed ones — **it misses three
out of four crowds.** Reading the rating at the 60th percentile instead
costs nothing measurable in agreement (50.8% exact vs 50.5%, within-1 91.5%
vs 92.2%) and more than doubles level-5 recall to 54.4%, with the share of
hours rated 5 landing at 16.9% against reality's 19.9%. Past 0.65 the
agreement falls away fast for recall bought by calling half the week
packed. The 60th percentile is interpolated between the 0.50 and 0.90
models the chart already fits — no fourth model, since the chart refits
every run.

The level appears in the daily chart's side table (new `Crowd` column), in
every cell of the week grid, in the week chart's side table, and in both
forecast CSVs.

**Forecast records.** `forecast_row()` is now shared, so
`data/forecasts/forecast_<date>.csv` and the new
`data/forecasts/week_<made-date>.csv` have identical column meanings; the
week file adds `lead_days` so forecast skill by lead time can be measured
later. The new columns (`crowd_level`, `crowd_label`, `crowd_band`,
`crowd_level_quantile`, `crowd_level_value`, `crowd_level_low`,
`crowd_level_high`, `n_missing_predictors`, `missing_predictors`) are
appended after the originals, and `code/email_daily_report.py` reads that
file by column name, so it is unaffected.

The week outlook deliberately does **not** write seven
`forecast_<date>.csv` files. Those are write-once by design — "what was
predicted before the day happened" — so a run that wrote one for six days
out would make the run on the eve of that day skip it, quietly replacing
the freshest forecast (the one the evening report scores) with a week-old
one. One week file per run, named for the day it was made, keeps both
records meaning what they say.

**Not done:** forecast *skill* by lead time is unmeasured — the data to
measure it does not exist yet, and starts accumulating with the first
`week_*.csv`. Day 7 is currently presented with the same interval as day 1,
which is almost certainly too narrow; the chart says so in words but the
bands do not yet widen with lead time.

### 2026-09-23 — Three fixes: the split, the refit schedule, the request rate

**The split (B21 → F39).** `split_by_day()` now holds out whole days, forward in
time, and every path that reports a number uses it: `fit_surfer_count_model.py`,
`export_model_release.py`, the calibration analysis, and the chart's own
permutation-importance step. Restated on the corrected split:

| | before (random hours) | after (recent days held out) |
|---|---:|---:|
| MAE | 5.58 | **7.60** |
| bias | −1.03 | −1.84 |
| 80% interval coverage | 75.5% | **71.9%** |
| calibration, 20/40/60% bands | 18/36/52% | 15/26/36% |

The model is unchanged; only the measurement is. The release was re-exported
(1,242 train / 352 held out, the most recent days as a block) and verifies
against its own shipped predictions. Its metadata now *describes* the scheme
instead of naming a random seed, so a reader can see what was held out and why.
The README says plainly that the number went up without the model getting worse.

**The refit schedule.** The chart cached its fitted models: refit weekly, or
sooner if 100 new rows have arrived, and reused in between. A cache whose feature
columns no longer match is refused rather than silently used, since mismatched
columns would produce plausible nonsense rather than an error. `--refit` forces a
fit; `--no-cache` skips the cache entirely. The footer no longer claims "refit
this run" — it states when the model was fitted and that it is reused.

Measured effect: a full run went from **34.9s to 8.3s**, and — the point of the
change — a forecast now moves only when conditions move or the model is
deliberately refreshed, instead of drifting 0.78 surfers a day on refit noise.

**The request rate.** The eight forecast endpoints were fetched back to back,
twice a run. Now they are paced 2s apart with jitter (8 requests over ~17s
instead of ~1s), and the responses are cached for 90 minutes, which removes the
second burst entirely: the second call in a run makes **zero** requests. Verified
with a stubbed fetch — cache hit, correct refetch when a wider horizon is asked
for, and `use_cache=False` honoured. A cache holding nothing but failed fetches
is refused, so one bad run cannot pin its own emptiness in place for 90 minutes.

Combined with the light-window caching earlier in the day, a nightly run's
requests to `services.surfline.com` fall from about 34 to about 17, and the
bursts are gone.

### 2026-09-23 — Forecast log covers the week outlook; schedule investigated

**The log now includes week forecasts.** `build_forecast_log.py` read only
`forecast_<date>.csv` and ignored `week_<made-date>.csv`, so the seven-day
outlook accumulated without ever being scored. It now reads both, tags each row
`day_ahead` or `week`, and carries `lead_days` from the week files directly
(deriving it for day-ahead rows from `forecast_made_at`). `--summary` reports
MAE, in-band rate and mean band width **by lead time**.

That table is the instrument for the open question the week chart shipped with:
a day-7 forecast is currently drawn with the same 80% band as a day-1 forecast,
which is almost certainly too narrow. Nothing is scored yet — 126 outstanding
hours — but every run from here adds rows at seven lead times.

**Two things Joel asked for turned out to already be true**, verified rather
than rebuilt:

- The week chart already starts at *tomorrow* and covers seven days, so the
  chart posted after an evening run shows day-of plus six as the next day
  passes. `week_2026-09-23.csv` covers 2026-09-24 to 09-30 with `lead_days` 1-7.
- Week forecasts are already kept per run, named by the date they were *made*,
  so nothing is overwritten as a target date approaches. The same target hour
  accumulates up to seven forecasts at different lead times, which is precisely
  what makes the lead-time table possible.

**The pipeline is also already scheduled daily**, and has been. It does not
*run* daily: 21 of the 39 days since 2026-08-15. The cause is a sleeping laptop,
not a schedule — the machine was only being woken on weekday evenings, for
another project, and at a time about two hours before this pipeline fires. Of 22
runs since August 15, 14 happened at the scheduled time and 8 at other hours,
which is the scheduler running the missed job whenever the machine next woke.
**This closes something an earlier session had to reject.** When the LaunchAgent
was built, retargeting the machine's wake was considered and turned down for a
good reason: only one repeating wake exists for the whole machine, and taking it
would have removed the wake another project depended on. The workaround then was
to lean on launchd running a missed job at the next wake, which is why runs kept
appearing hours late. Joel resolved the conflict on 2026-09-23 by moving that
other project to the same time, so the wake could finally be retargeted. Fixed
the same day; the specifics live in the private ops notes.

Worth being clear about what a missed run costs: **not the counts**. Clip
collection backfills up to `CLIP_LOOKBACK_DAYS` (5), so the data arrives late but
arrives. What is lost is that evening's *forecast* — and now its forecast record,
which is the thing the lead-time table needs.

### 2026-09-23 — Lags, lunar tide and weekday: measured and rejected

Joel asked to augment the model rather than replace it: previous-*day* lags (not
previous-hour, which he deliberately held back), tide as a lunar cycle, weekday,
and an ensemble. All of it measured against the corrected 7.60 baseline.
**Nothing cleared the 0.5 MAE bar, and the way it failed is the useful part.**

The best combination scored **6.93 on the headline split, a 0.64 gain** — which
reads as a pass. Across **10 rolling origins** the same feature set is
**+0.011 MAE, paired-t p = 0.953**, better in 6 of 10, with per-origin deltas
from −0.67 to +1.10. Two of the 24 headline test days carry nearly the whole
apparent gain. Reproduced in-session: base 7.723, lean 7.734.

That is now recorded as **L09**: a single forward split is underpowered below
about 0.5 MAE. The B21 fix made the split correct; this says one instance of it
is still not enough evidence at this effect size.

**The lunar result is the one worth keeping in mind.** The astronomy is right —
`spring_neap` correlates **+0.745** with observed daily tide range over 116 days,
verified independently — and the features still hurt. The moon reaches the crowd
only *through* the tide, and `tide_ft` is already the dominant predictor
(importance +3.34), so re-expressing the same astronomy in a dozen coordinates
adds noise. The raw phase terms scored negative, the worst in the matrix.

Also settled: all seven one-hot day-of-week columns scored **exactly 0.0** —
`is_weekend` carries the entire weekday effect. And the ensemble has no interior
optimum: blending was monotone in the weight on the new-feature model, because
two gradient-boosted models on nested feature sets make the same errors.

Two findings survive as knowledge rather than shipped code: `weekend_x_hour_cos`
ranked 4th of 72 features, meaning the weekend crowd is differently *shaped*
across the day rather than simply larger; and `lag1d_samehour` ranked 3rd,
beating `lag1d_daymean` decisively, so what day-to-day persistence exists is
hour-specific rather than a day-level level shift.

`code/forecast_features.py` and `code/eval_forecast_features.py` are kept
unused, as the record of a closed question.

### 2026-09-23 — Year-over-year weekday charts, and why the paired-month version does not exist

Joel asked for paired-month weekday and weekend counts between 2025 and 2026.
That comparison cannot be built: **the two years share no month.** 2025 holds
Oct/Nov/Dec and 2026 holds Mar, May, Jul, Aug and Sep, so the set of months with
data on both sides is empty — the pipeline started in October 2025 and 2026 has
not reached October. Any 2025-vs-2026 difference in these counts is a season
difference wearing a year label.

What is comparable is the weekday shape *inside* each month, since that contrast
never crosses a month boundary. Subtracting each month's own mean and pooling all
eight months gives a clean result: **weekends run +8.10 surfers above their
month's average** (95% CI [5.37, 10.83], 40 weekend days against 81 weekday days,
hours 08–16 on quality-passed frames). It is not a conditions artifact — with
month fixed effects plus `surf_max_ft`, swell period, wind, rating, tide and
nearshore energy in an OLS, the weekend coefficient is **+8.91** (se 1.12), so
controlling for surf makes it slightly *stronger*, not weaker.

The structure is a step, not a curve. Mon–Fri are statistically
indistinguishable from one another (one-way ANOVA F = 0.32, **p = 0.87**), and
Saturday and Sunday are indistinguishable from each other (p = 0.67). Wednesday
looks like the quietest day on the chart at −4.3, but with 12 days behind it that
is noise.

This independently confirms the modeling choice already in place rather than
challenging it. The 2026-09-23 feature work found all seven one-hot day-of-week
columns scoring exactly 0.0 importance and concluded `is_weekend` carries the
entire weekday effect; the measurement above is why — there is nothing for the
one-hots to add, because no individual day separates from its own side of the
split. Restricting to hours 08–16 matters for the same reason the split does:
December's usable day is much shorter than July's, so unrestricted daily means
compare different frame mixes.

Charts: `analysis/weekday_weekend_patterns/plot_weekday_by_year.py` (panel A the
per-year view, labelled as confounded; panel B the month-centered view that is
the one to read) and `plot_year_coverage.py` (every day of both years on one
calendar axis, which is the picture of the empty overlap).

### 2026-09-25 — Empty daylight hours by season, and an inverted daily rhythm

Joel asked for the share of daylight hours that are empty per season, on the
grounds that a proportion removes day length from the comparison. It does, and
the seasonal gap survives it — but a raw proportion still hides one confound,
and removing that one turned up something larger.

Daylight is astral civil twilight at the corrected Pleasure Point coordinates,
the same first light / last light definition the clip pipeline uses: **11.60 h**
mean in Oct–Mar against **14.36 h** in Apr–Sep.

**Raw empty share** (quality-passed frames, count == 0): Oct–Mar **24.5%**
weekday / **23.3%** weekend, Apr–Sep **7.9%** / **10.4%**. Wilson 95% intervals
do not overlap between seasons.

The remaining confound is edge composition. A short day has proportionally more
first-light and last-light hours, and those are structurally the emptiest, so a
whole-window proportion still flatters summer. Restricting to the **middle 50%
of each day's light window** removes it entirely, and the gap widens rather than
closes: Oct–Mar **24.7%** weekday and **28.0%** weekend against Apr–Sep **9.9%**
and **8.7%** — **2.5× and 3.2×**. So day length is not what is driving this.

**The larger finding is that the daily rhythm inverts between seasons**, which
the position breakdown exposed and clock-hour rates confirmed (so it is not an
artefact of normalising by window position):

| clock hour | Oct–Mar empty | Apr–Sep empty |
|---|---|---|
| 07:00 | 44% | 1% |
| 09:00 | 46% | 4% |
| 12:00 | 14% | 11% |
| 16:00 | 6% | 15% |
| 19:00 | 0% (n=5) | 13% |

Winter surfing here is an afternoon activity and summer surfing is a morning
one. Supporting context, not a tested mechanism: the sea-breeze build is
stronger in summer (morning 2.3 → afternoon 6.6 mph, against 2.1 → 4.8 in
winter), and winter mornings are genuinely cold (56.1 °F at 06:00–10:00). The
wind half fits the earlier result that hour-of-lightest-wind is the strongest
predictor of the daily peak hour (r = +0.304). Neither is established here —
6.6 mph is not blown out, so wind alone is unlikely to carry it.

**Two caveats on reading any of this as seasonal.** The Oct–Mar bucket is not
homogeneous: October 15.6%, November 33.8%, December 38.9%, but March **2.9%**,
which behaves like summer. It is late autumn and early winter that are empty,
not a clean half-year. And Oct–Dec is entirely 2025 while Apr–Sep is entirely
2026, so season and year remain fully confounded until the October pairs land
(L10).

### 2026-09-25 — Morning temperature tracks the winter empty hours, but does not explain them

Following the inverted daily rhythm recorded above, Joel's next hypothesis was
that the empty winter mornings are driven by the before-work light window: the
fall-back hands back morning light, so mornings should get *easier*, while the
evening window closes. The light arithmetic is exactly right — hours of light
outside a 9–5, by month:

| month | before 09:00 | after 17:00 |
|---|---|---|
| 2025-10 | 2.10 h | 1.83 h |
| 2025-11 | **2.73 h** | **0.46 h** |
| 2025-12 | 2.41 h | 0.33 h |
| 2026-03 | 2.11 h | **2.67 h** |
| 2026-07 | 3.46 h | 3.90 h |

**But the crowd moves the other way.** November gains morning light and the
weekday before-09:00 crowd collapses from 5.5 to 1.3 surfers, empty hours 15% →
54%. The test that settles it is the weekend: if a 9–5 were the binding
constraint, weekend mornings should not care, and they collapse just as hard
(15.2 → 2.2, empty 0% → 54%). Nobody's work schedule changed on 2 November.

Where the workday *does* show is the opposite end. Weekend/weekday ratios by
slot: Oct–Mar 1.72× before 09:00, 1.72× during 09:00–17:00, but **1.21× after
17:00**; Apr–Sep 1.51×, 1.53×, and **1.02×**. Read within a day type, the
weekend crowd halves from midday into the evening (24.0 → 12.0) while the
weekday crowd barely moves (15.6 → 11.8). The after-work session is real here;
the before-work session is weak, or the before-09:00 ratio would also approach
parity.

**The temperature gradient (the reason for this entry).** Within Oct–Mar
mornings, colder is emptier and the gradient is monotonic:

| morning temp | n | mean count | empty |
|---|---|---|---|
| < 48 °F | 24 | 1.1 | 62.5% |
| 48–52 °F | 29 | 2.8 | 41.4% |
| 52–56 °F | 50 | 4.9 | 42.0% |
| 56–60 °F | 12 | 4.8 | 25.0% |
| 60+ °F | 8 | 5.2 | 12.5% |

r = **+0.232** (p = 0.010) against count and **−0.252** (p = 0.005) against
being empty, on observed Open-Meteo temperature.

**It is a contributor, not the mechanism.** October and November mornings sit
within half a degree of each other — **54.2 °F against 53.7 °F** — while
emptiness goes 11% → 54%. December reached 83% empty with **0% precipitation**,
and precipitation never exceeds 15% of morning hours in any month, so rain is
not available as the explanation either. Something separates October from
November at the same temperature, and at n = 18 for December and n = 10 for
March this history cannot say what. Left open deliberately pending more winters.

### 2026-09-30 — Three variability studies folded into one folder

`analysis/` had grown three separate investigations of the same question --
how much does a surfer count move, and over what interval -- each named after
the occasion that prompted it rather than the thing it measured. Someone asking
"how stable is an hourly count?" had to find all three and notice they were
related.

They are now one folder, with the leaves named by sampling density, which is
the actual difference between them:

| was | is | what it samples |
|---|---|---|
| `frame_timing_variability/` | `count_variability/seconds/` | 1 frame/sec across 14 sixty-second clips |
| `hourly_variability_8to9am/` | `count_variability/hour_dense/` | 1 frame/sec across a full hour (~3,600 frames) |
| `wave_set_variability/` | `count_variability/hour_sparse/` | 3 frames per clip, 15 clips 4 min apart |

Each study kept its own files rather than being flattened into one namespace:
the three have overlapping filenames and cross-references, and moving whole
directories with `git mv` preserves history where renaming nineteen files would
not. `wave_set_variability` was the worst of the three names -- it was named
after a hypothesis that the probe went on to disprove.

Self-referencing usage paths inside the seven scripts, the two `.gitignore`
rules and the `PROJECT_FILES.md` rows were updated. **The three older
references in this file were deliberately left pointing at the old paths**,
because they record what those folders were called on the day each entry was
written; this entry is the forwarding address.

### 2026-10-14 — The target noise floor was a definition artifact; two dense hours settle how it scales

`MODEL_CARD.md` published a **target noise floor of 0.68 surfers** and told the
reader to judge the headline forecast MAE against it. The figure is withdrawn.
It was defined as the spread between one extracted frame and the 3-frame mean
**of its own clip**, which has two defects that compound:

- The frame being scored sits *inside* the mean it is scored against. For three
  frames that deflates the result by exactly **3/2** — the closed form, and
  measured at 1.50 across all 1,903 clips carrying `frame_count_1/2/3` in
  `predictions.csv` (0.690 self-inclusive against 1.035 leave-one-out).
- The reference frames are **1.5 s away**, and counts decorrelate only over
  about **60 s** (r = 0.83 at 1 s lag, 0.58 at 10 s, 0.03 at 60 s). So the
  reference is nearly the same observation, not a stand-in for the clip's level.

It was also not a stable estimate of its own quantity: the same definition
returns **0.61, 1.00 and 0.69** on the three dense hours now available.

**Two new dense hours were collected to settle how the floor scales**, chosen by
shape rather than at random. The pivotal design choice: `2026-10-13 08:00-09:00`
is the **same clock hour on the same camera** as the existing `2026-08-28
08:00-09:00` study, so light and camera geometry are held constant while the mean
count halves.

| hour | frames | mean count | 1 frame vs clip truth | production target |
|---|---:|---:|---:|---:|
| 2026-10-12 09:00 | 3,636 | 5.36 | 1.15 | 1.00 |
| 2026-10-13 08:00 | 3,612 | 12.09 | 2.08 | 1.82 |
| 2026-08-28 08:00 | 3,614 | 24.65 | 2.07 | 1.96 |

**Target noise is close to additive, not proportional to crowd size.** The
matched pair is the evidence: the mean count fell from 24.65 to 12.09 and the
per-frame error did not move (2.07 against 2.08), where a proportional model
predicted about 1.0. Fitted across all 36 clips (clip means 1.1 to 30.1) on the
production target, `MAE = 0.0454 × mean_count + 0.954` (r = 0.643, p < 0.0001,
slope 95% CI 0.027–0.064). The intercept carries most of it; the coefficient of
variation falls monotonically with level (0.59, 0.28, 0.24, 0.11, 0.11) where a
proportional model requires it constant.

**The floor is measured on what the forecast actually trains on.** Reading the
docs during the write-up corrected the analysis mid-flight: the target is not one
frame but `round(frame_count_mean)`, the rounded mean of the three frames cut at
1.0/2.5/4.0 s (`build_training_features.py`'s `resolve_target_count()`). On that
estimator the floor is **1.59 pooled, about 1.5 at the project's typical mean
count of 13** — roughly 2.3× the withdrawn figure, so the model's headroom above
the floor is materially smaller than published.

**Multi-frame averaging buys 20%, not 42%.** One frame scores 2.00 against a
clip's true level and the rounded 3-frame mean scores 1.59 — a fifth, where three
independent samples would give 42%, because the three frames are 1.5 s apart and
nearly the same observation. Spreading them across the whole clip would cut
single-frame error from 2.07 to **1.17** on the 2026-08-28 hour. Cheap and real,
but it needs a re-extraction and re-detection pass over the archive to apply
retroactively, so it is logged in the ideas doc rather than adopted.

**The mean beats the median, and the gap widens as the frames get more
independent.** Checked because the median is the standard defence against
outliers. It loses at every configuration tested, on all 36 clips, against each
clip's own per-second level: 3 frames at production spacing **1.590 mean against
1.621 median**; 3 frames spread across the clip **0.876 against 1.067**; 5 frames
spread **0.636 against 0.830**. Paired p < 1e-6 in all three, and the median wins
in only 4, 3 and 1 of 36 clips respectively. The reason is that the
within-clip variation is not outlier-driven: pooled standardised residuals over
all 10,862 frames have **excess kurtosis +0.089** and skew −0.173, with 0.285% of
frames beyond |z| > 3 where normal tails predict 0.27%. With no heavy tail there
is nothing for the median to protect against, while the median of three discards
two thirds of the information (about 74% efficiency on symmetric data) — which is
the penalty that shows up. The |z| > 4 rate, 0.018% against 0.006% expected, says
a thin excess tail does exist; it is far too rare to pay for. Production keeps the
mean. The place to handle a genuinely ambiguous clip is the `frame_count_stdev`
disagreement signal, not a robust statistic that silently absorbs it.

**Not claimed:** that the forecast's level-proportional interval width is wrong in
shape. That band covers real day-to-day crowd variation as well as measurement
error, and the former may well scale with level. This result constrains the
measurement term only; `MODEL_CARD`'s defence of sd ≈ √μ is about the total.

**Two bugs found on the way in**, both from the 2026-09-30 folder reorganisation
and both latent until something tried to use the scripts:

- `analyze_hourly_variability_full.py` wrote to a fixed `hourly_variability_full.csv`
  with mode `"w"`. Running it for a second date would have **silently erased the
  2026-08-28 hour**, the only dense hour the project had and the basis of every
  number above. Outputs are now date-stamped and the existing file carries its
  date; `plot_hourly_full_strip.py` takes the date as an argument.
- Six scripts under `analysis/count_variability/` computed the project root as
  `parent.parent.parent`, correct one level shallower but resolving to
  `<repo>/analysis` after the move. All six were broken — the clip download died
  on `ModuleNotFoundError: No module named 'get_clips'` and left twelve empty
  directories behind. Now `parents[3]`.

The 36 source clips (2.5 GB) were deleted after extraction, with the 10,862
per-second frames and the three CSVs verified first. Note that
`data/not_needed_in_repo/hourly_variability/` was never watched by
`manage_clips.py --check`, which only monitors `surf_clips` against
`CLIPS_DIR_LIMIT_GB`, so nothing would have warned about it.

Analysis: `analysis/count_variability/noise_floor/derive_noise_floor.py`, which
globs every dense-hour CSV so new hours need no edit, and reports noise against
crowd level because a floor has to say at what level it applies.

### 2026-10-15 — The rounded target is fine; the Poisson loss is the thing that matters

Joel asked whether the forecast should train on the **unrounded** 3-frame mean.
The question follows directly from the noise-floor work: the target is
`round(frame_count_mean)`, and the rounding was never a measured choice — it is
there because `detect_surfers.py` publishes an integer and the features table
copied it (`build_training_features.py`'s `resolve_target_count()`).

Rounding does destroy real information. A 3-frame mean of integers lands on a
third, so it moves **57.0% of rows** by 0.33, with a mean displacement of
**0.188 surfers**.

**It does not help.** 1,917 rows / 144 days, 16 rolling origins:

| arm | MAE | vs base | p | better |
|---|---:|---:|---:|---:|
| `round_poisson` (production) | 6.927 | — | — | — |
| `exact_poisson` | 6.992 | +0.066 | 0.253 | 7/16 |
| `round_squared` | 7.355 | +0.428 | 0.046 | 3/16 |
| `exact_squared` | 7.379 | +0.453 | 0.032 | 5/16 |

The placebo settles it, and this is the first result where the procedure adopted
the day before did its job before anything was reported. Permuting the same
rounding deltas among the training rows — same marginal perturbation, wrong
rows — gives a null of **mean +0.078, sd 0.061**. The unrounded arm's +0.066
sits inside that distribution, with **3 of 8 random seeds doing as well or
better**. Whatever unrounding does to the fit cannot be distinguished from
perturbing the target by the same amount in the wrong places.

The magnitudes said so in advance: recovering a 0.19 detail of a quantity whose
own measurement noise is about 1.5 surfers is below the noise, and far below the
0.78-surfer refit noise. Production keeps `round()`.

**The design point worth keeping.** An arm trained on a different target cannot
be scored against its own target — "MAE against the unrounded mean" and "MAE
against the rounded count" are different quantities, and the smoother one is
mechanically easier to hit. Every arm is scored against the same held-out truth,
and both choices of truth are reported; they agree within 0.01, so nothing
hinges on which is primary.

**The control arms found the real result: squared error costs +0.43 MAE**
against Poisson (p < 0.05 on both truths, better on only 3 of 16 origins). That
is the only significant effect in the table and an order of magnitude above the
rounding question.

This is not a new discovery — `analysis/surf_count_model_selection/` already
measured it in September, Poisson 6.238 against squared_error 6.461 — but that
comparison ran on the random-hour split later found to leak, and it carried no
significance test. The gap is wider on a forward split (+0.43 against +0.22) and
now has one, which upgrades a ranking already known to survive the split fix
into a measured effect on the split the project actually reports.
`MODEL_CARD.md` says so. Gamma and Tweedie are untested:
`HistGradientBoostingRegressor`'s gamma loss needs a strictly positive target
and about 15% of hours are empty.

Analysis: `analysis/forecast_target_rounding/test_target_rounding.py`.

### 2026-10-15 — The tide feature is astronomy, so a Kelvin wave is invisible to it

Joel reported that a coastally trapped Kelvin wave is raising the local tide by
1 to 1.5 ft, expects a series of them this fall and winter, and asked whether it
is changing when people show up.

**The 1–1.5 ft is right.** Measured at NOAA station 9413450 (Monterey; Santa
Cruz's 9413745 has no MLLW datum and is not a full station), as observed water
level minus the harmonic prediction. Daily-mean residual rose from 0.51 ft in
late September to **1.33 ft on 2026-10-10**, peak hourly **1.83 ft**, relaxing to
0.79 ft by 10-15. Comparing like months to control for the seasonal cycle and
datum drift, **October 2026 averaged 0.995 ft against October 2025's 0.237 ft —
a 0.76 ft year-over-year rise.** Monterey is ~25 miles across the bay, which is
fine for a wave whose cross-shore scale is 12–20 miles and which propagates
~150 miles/day, and wrong for anything local and fast.

**The finding that matters: the signal cannot reach the model.** `tide_ft` comes
from Surfline's `tides` forecast endpoint, a harmonic prediction — astronomy, by
construction free of any non-tidal residual. So a +1 ft rise in actual water
level is absent from all 34 features.

It also corrupts three features already in use. The `good_tide_*` family
thresholds *predicted* tide at `GOOD_TIDE_MAX_FT`. Share of daylight hours
actually below it:

| | by predicted tide (the feature) | by observed level | overstated by |
|---|---:|---:|---:|
| Oct 2025 | 39.2% | 32.8% | 6.5 pp |
| Oct 2026 | 41.7% | **19.4%** | **22.2 pp** |

In the current event the feature claims more than twice the good-tide window
that exists.

**The arrival-timing question was NOT tested, deliberately.** Only 190 rows over
14 days sit in the elevated period, and the residual rises almost monotonically
across the whole record (0.24 → 0.99 ft), so it is near-collinear with time —
on top of season and year already being perfectly confounded here. An arm using
the raw residual would mostly learn "recent". Against a 0.78-surfer refit-noise
floor, a test today would produce a number that could not be defended. The
identification that will work is the residual's deviation from a trailing
30-day mean, which strips the trend: hourly sd 0.351 ft, 0.147 ft on daily
means. Real, small, and in need of months rather than weeks.

So the data collection was built now and the modelling deferred:
`code/backfill_tide_residual.py` writes hourly observed/predicted/residual plus
the trailing mean and detrended deviation to
`data/predictor_vars/tide_residual.csv`, 9,829 rows back to 2025-09-01,
incremental and idempotent. It is a predictor file and nothing else — no
features added, no thresholds changed, not in the nightly pipeline.

Two constraints recorded in the script because they are easy to get wrong later:
the trend column uses a **trailing** window, since a centred one needs future
observations and would leak into any backtest; and NOAA forecasts no non-tidal
residual at all, so serving this feature at a 1–7 day lead means persisting the
last observed value — defensible for a signal that varies over weeks, but an
assumption that has to be stated rather than buried.

Context: CPC's September discussion kept an El Niño Advisory with >90% odds of a
very strong event for winter 2026–27 and 75% on a historic one for Oct–Dec, with
downwelling events logged in Dec 2025, Jan, Mar and Jun 2026. More pulses are
the base case, which is what makes the collection worth starting now.

Noted in passing, not changed: `GOOD_TIDE_MAX_FT` is 3.5 in
`build_training_features.py` and 3.0 in `plot_daily_prediction.py`.

### 2026-10-15 — Correcting the tide to physical reality makes the forecast worse

Follow-up to the Kelvin-wave entry above. `tide_ft` is Surfline's harmonic
prediction and is currently about a foot below actual water level, and
permutation importance on a forward split ranks it **1 of 33 at 6.81**, against
0.92 for the next feature — so the model's most-relied-upon input is
systematically wrong about the physical quantity. (That figure is inflated:
tide correlates with hour and date, and permutation breaks those joint
structures. Read it as heavy reliance, not 6.8 surfers of causal signal.)

Joel predicted it would not matter, with a mechanism: surfers are not tracking
the Kelvin wave, they read the Surfline tide chart and paddle out when it says
the tide is low. If that is the whole story the harmonic value is the
**behaviourally** correct input and correcting it should make things worse.

He was right. 1,927 rows / 145 days, 16 rolling origins:

| arm | MAE | vs base | p | better |
|---|---:|---:|---:|---:|
| `base` | 6.753 | — | — | — |
| `corrected` (tide_ft + residual) | 7.033 | +0.280 | 0.102 | 5/16 |
| `both` (residual as its own column) | 6.786 | +0.033 | 0.507 | 7/16 |
| `dev_only` (detrended residual added) | 6.842 | +0.089 | 0.165 | 6/16 |

Nothing helps, nothing is significant, and `both` sits inside the
add-a-column placebo null (mean +0.017, sd 0.030) — this project's standard
result for a new feature.

**The controls are the methodological point, and they had to be built in two
stages.** The first control scrambled the residual and cost +0.631, making the
real correction look good by comparison — less than half as damaging. That
reading was wrong: a permuted residual is white noise hour to hour while the
real one is smooth and slowly varying, so the comparison partly measures
*smooth beats jagged* rather than *right beats wrong*. The second control fixes
it by rolling the residual forward by whole days, which preserves the
autocorrelation exactly and breaks only the alignment with the hours it belongs
to. Against that, `corrected` wins 7 of 8 seeds by about 1.3 sd, with one
shifted seed doing better.

So the residual does carry some information about these specific hours, weakly.
It is still not worth using: beating a *wrong* correction while remaining worse
than *no* correction means the signal is real but too small to pay for
disturbing the dominant feature.

**What this does not settle.** The behavioural explanation is consistent with
every number here, but so is the simpler one — that the physical effect exists
and sits below the ~1.5-surfer target noise floor. Both predict this exact
pattern and this test cannot separate them. What it does rule out is that
correcting `tide_ft` is free; it is a measurable loss.

Also corrected from the previous entry: the `good_tide_*` family was described
there as a defect worth fixing, because the Kelvin wave makes it overstate the
good-tide window by 22 percentage points. Permutation importance says those
three features are worthless — `good_tide_hours` −0.005, `good_tide_frac`
−0.023, `good_tide_hours_left` +0.085, two of them negative. Fixing a feature
that carries no weight buys nothing, so that recommendation is withdrawn.

Nothing was adopted. `data/predictor_vars/tide_residual.csv` keeps collecting,
because it is free and because these rows top out at +1.38 ft while the October
event alone reached 1.83 ft hourly — a 2 ft winter residual would give the
physical channel a materially stronger test than anything in this record.

Analysis: `analysis/forecast_tide_residual/test_tide_residual.py`.

### 2026-10-15 — Both masking candidates from the review notes turn out not to need a mask

Joel's confidence-band review notes repeatedly flagged two false-positive
sources for masking: "edge — tree bough; revisit tree bough masking" (14 boxes)
and "head of person on shore… we may need to mask out this area" (8 boxes).
`analysis/static_fp_zones/map_static_fp.py` tests a candidate zone against the
record rather than eyeballing one, using the signature that a fixed object
detects at the same pixel location across many distinct **days** while a surfer
detects once at high confidence. Sampling spans all hours, because an earlier
pass that took only the first frame of each day could not have seen an object
that is lit at midday and invisible at dawn.

**Tree boughs: already masked, no change.** Joel described the conifer as several
horizontal boughs at different heights, not connected vertically, the lower ones
reaching further into the frame — which is what rules out the obvious fix. Over
160 frames spanning 93 days, exactly one cluster has the static signature:
x 1276, y 68–80, at 11–18 distinct days each. That is inside the existing
`TREE_MASK (1268, 58, 1280, 87)`, and all 14 flagged boxes sit in it. The lower
boughs are plainly visible — one measured reaching to about x 1242 at y 114–128 —
but they do not fire, presumably because they are larger and sit against the dark
shoreline instead of being thin silhouettes against water. A rectangle spanning
y 58 to 158 would blanket the water between boughs, and that water is productive:
bins at y 76–92, x 1150–1200 carry real detections at confidence 0.69–0.77. One
watch item, `(1268, 128)` at 2 days and mean confidence 0.234, which clears the
0.195 production threshold and matches the lower bough.

**Shore heads: no mask possible, and this is the more interesting negative.**
Unlike the boughs, all 8 survive into production. But the day-count test returns
nothing — no bin reaches 5 days. The reason is that these are not a fixed
object. They are *people*, who stand in different places, so a fixed object's
signature cannot appear however long the sample. The unit has to be the band:

| region | bins | boxes | mean confidence |
|---|---:|---:|---:|
| y 164–180, the shore edge | 11 | 18 | 0.359 |
| y < 164, water at the same x | 9 | 10 | 0.741 |

That points at a confidence-conditional zone, which is the idiom `FLAG_MASK`
already uses. Against the reviewed boxes, a candidate `(500, 164, 625, 180)`
holds 7 not-surfers at confidence 0.108–0.181 **and one confirmed surfer at
(596, 175) at confidence 0.181** — the top of the false-positive range, so no
confidence cut separates them. That row is also the one Joel annotated "edge
truncated; could be on shore person's head" at `js_confidence` 0.6, his least
certain yes. Inspecting the strip settles it: x 480–650, y 150–180 is water, not
sand, with head-sized dark blobs in it — the inside where people genuinely stand
and sometimes surf.

So 7-for-1 looks like a good trade until the 1 turns out to sit in water at a
confidence the 7 reach, on a sample of 8 boxes. No mask. This becomes a known,
measured, accepted false-positive source rather than an open question, and gets
revisited when more reviewed rows land in the band.

**Also found, and more consequential than either:** `make_conf_band_review.py`
built its review set with `survive()`, which applies only `suppress_contained` —
production also runs `nms_across_tiles` and `filter_false_positive_zones`. So 22
of the 136 boxes reviewed so far cannot reach `predictions.csv` at all, and 20 of
those 22 are false positives. On the 114 boxes production would actually emit the
real rate is **56.1%** (js-weighted 54.2%) against 48.5% on the raw 136, so the
batch is healthier than the raw count suggests and still clears the 42% F1
break-even. The generator needs to use the production path. (Counts corrected
2026-10-17, when every row was re-run through the production path box for box;
the first pass reported 20 and 18.)

### 2026-10-17 — The bluff heads are clipped by the ROI, which is the thing to key on

Joel proposed a large bottom-centre zone with a raised confidence threshold for
the on-shore heads, plus a size condition: the people are on the cliff in the
foreground, so their head and shoulders should be much bigger than a surfer in
the water at the same image height. `analysis/shore_head_zone/` measures it.

The mechanism checks out and is sharper than a rectangle. The ROI is rows
420–600 of a 720-row frame; the bluff path — fence, bench, people watching —
sits at roughly y 590–660, *below* the crop. Only the top of a standing head
reaches the image, so **a bluff head's box is always clipped by the ROI's
bottom edge**. That is a tighter and cheaper test than "low in the frame".

All 142 labelled frames were run through the production pipeline and matched to
ground truth at IoU 0.5: 3,404 boxes, 3,125 true positives, 279 false
positives. Of the boxes clipped by the bottom edge, the 6 false positives sit
in x 405–656 and nothing else does; the 26 true positives span x 18–994.
Inside x 400–680, confidence nearly sorts them — FPs at 0.26/0.30/0.35/0.40/
0.49/0.55 against TPs from 0.53 up — so an in-zone threshold of 0.50 removes 5
of 6 FPs for **zero** lost surfers. Without the edge condition the same
threshold costs a surfer.

The size half is backwards. In the zone, FPs have median width 12.8 and true
positives 25.7: the false positives are the *smaller* boxes. We see a 10-pixel
slice of the top of a head, while a surfer at the same height is boxed with
their board. A size rule keyed on big boxes loses 7–10 surfers to remove 1–5
FPs. The confidence-band review appears to say the opposite (shore heads
12.4–19.3 wide, the one real surfer 10.7) because every box in it is between
0.10 and 0.195, where both classes give small partial boxes — width separates
only at confidences where the rule is not needed.

Not adopted. 300 random production frames put the firing rate at 0.08 boxes per
frame (23 of 300 frames, 0.57% of all detections) against a ~1.5-surfer noise
floor, and the whole case rests on six false positives with a 0.04 gap between
the highest FP and the lowest true positive. Two things would change it: a
targeted review of the 24 already-identified firing boxes, which would take the
evidence from 6 to 30; or lowering `CONF_THRESH`, which would admit the band
review's 8 shore heads (~0.07 per frame) and double what the zone has to catch.

### 2026-10-17 — Unreachable unreviewed rows pruned from the confidence-band set

Follow-on from the defect above. Every row of `conf_band_review.csv` was re-run
through the production path: 22 of the 136 reviewed rows and 10 of the 61
unreviewed ones can never reach `predictions.csv`. The 10 unreviewed rows were
removed, along with the 5 frames left with no boxes; every reviewed row was
kept, and `box` numbers were **not** renumbered, since they match the numerals
drawn on the images. `survive()` in `make_conf_band_review.py` now mirrors
`run_inference_with_boxes`, so a rerun will not reintroduce them. The set is
187 boxes over 113 frames, 51 still to fill.

### 2026-10-17 — A tide-filtered pair of count histograms

`plot_count_histograms.py --tide-max` restricts to hours below a given forecast
tide and writes the pair with a `_tide_lt<N>` suffix; 3.0 ft is checked in. The
filter is on `tide_ft`, Surfline's harmonic prediction, not the observed level
that runs about a foot higher this autumn under the Kelvin wave — the
prediction is what a surfer reads before deciding to go.

Below 3 ft it is a different distribution: 738 of 1,950 counted hours, mean
**23.1** against 14.7, median **22** against 11, and empty hours collapse from
**15.0% to 2.6%**. Dark, foggy and night-sensor-noise frames were already out
of both versions — they fail the quality gate before detection runs and carry
no count at all.

### 2026-10-17 — The 24 bluff-head firings rendered for review; per-hour box plots

`code/make_bluff_head_review.py` renders every production detection the
candidate bluff-head rule would drop — 24 boxes over 24 images, drawn from the
300-frame random sample of the production record rather than the labelled pool,
so the verdicts answer the question the labelled pool cannot. Each image gets
two views: the full 1280-wide crop at 2x for comparison against the surfers on
the same frame, and ROI rows 100–180 at 8x, because these boxes are 10–15px
wide at the very bottom edge and neither view alone is legible. Verdicts will
take the evidence from 6 false positives to 30.

`analysis/count_distribution/plot_count_boxplots.py` adds per-hour box plots
under the same tide filter, with the individual hours drawn over the boxes. A
box plot is wrong on the full record — 15% of counts are exactly zero and the
summary would hide the spike — but below 3 ft the spike collapses to 2.6% and
the quartiles become accurate. Medians run 8 at 06:00, 25–31 from 08:00 to
12:00, a dip to 19 at 13:00, 24–28 through the afternoon, and 12 by 19:00.

### 2026-10-17 — Weekend splits the hourly box plot; no weekday differs from another

`plot_count_boxplots.py --split weekend` draws weekday against weekend hour by
hour, both under the tide-below-3-ft filter. The weekend sits above the weekday
at every hour from 07:00 to 18:00 — +15 at 08:00 and 10:00, +20 at 15:00, +16
at 17:00 — and by nothing at 06:00 (8 vs 8) or 19:00 (12 vs 12.5). The weekend
effect is a midday and afternoon phenomenon, not a shift of the whole day.

`test_day_of_week.py` asks whether anything survives beyond that split, and
nothing does. The unit of analysis is the **day**, not the hour: hours inside
one day share a tide, a swell and a sky, so testing at the hour level would
manufacture significance. Counts are adjusted for their hour's median and then
for their calendar month's, since the month mix differs by weekday. Over 127
days:

| test | p |
|---|---:|
| weekend vs weekday | **0.00003** (rank-biserial +0.46, +6.2 surfers) |
| Mon–Fri alone | 0.64 (20,000 label shuffles: 0.65) |
| Sat vs Sun | 0.70 |
| all ten weekday pairs | Holm p = 1.000 |

The Wednesday dip `plot_count_by_weekday.py` warns about measures −3.1 adjusted
and does not survive correction, so that warning is now a measurement. Day-of-
week one-hots were already on the MODEL_CARD's rejected list from rolling-origin
tests; this says why — the signal is absent in the counts, so the rejection was
not a power problem in the backtest.

Stated limit: at 15–20 days per weekday the smallest detectable difference is
about 8.4 surfers, larger than the weekend effect itself. Large day-to-day
differences are ruled out; small ones are not. Worth revisiting after another
winter, when ~30 days per weekday brings that to about 6.

### 2026-10-17 — The weekend×hour interaction buys nothing, and 16 origins cannot resolve 0.1 MAE

The per-hour weekend box plot showed the weekend gap is confined to 08:00–17:00
— dawn patrol and the last session are identical seven days a week, and 18:00
and 19:00 actually run *quieter* at the weekend (18 vs 16, 11 vs 7). The live
model carries a plain binary `is_weekend` beside `hour_sin`/`hour_cos`, which
cannot express that shape as a linear term, so
`analysis/forecast_weekend_hour/` tested handing the interaction over
explicitly: `wx_trig` (the unused pair in `build_dow_features`), `wx_raw`,
`wx_work` (`is_weekend × 1[08:00–17:00]`, the window fixed a priori), and
`dow_onehot` for comparison.

**The verdict is NO, and the run order is the finding.**

| | 16 origins | 30 origins | 101 origins |
|---|---:|---:|---:|
| `wx_work` | −0.084 | +0.101 | +0.029 |
| placebo seeds as good | 0/8 | 12/12 | 6/6 |

At 16 origins every arm improved and cleared both controls outright, including
a fake-weekend control that permutes the label across dates. At 30 — the same
cut list, more of it — every arm was worse. At all 101 they land on nothing and
no arm beats the add-a-column null.

The per-origin delta has sd 0.27–0.36, so the standard error of the mean is
±0.09 at 16 origins, ±0.065 at 30 and ±0.030 at 101. Both the −0.084 and the
+0.101 sit inside one standard error of zero. **Sixteen rolling origins
resolves about 0.25 MAE, not 0.1; resolving 0.1 takes roughly 80.**

This project has used 16 origins as its default — the tide-residual and
target-rounding tests were both decided there. No published conclusion changes,
since those concluded NO and noise cannot manufacture a null. The magnitudes
carry about ±0.09, and 16 origins should not be used again for a claim under
about 0.25 MAE. The full cut list is free: the 101-origin run took about
fifteen minutes. The script now prints the per-origin sd and standard error on
every arm so the resolution limit is visible in the output.

The interaction itself is not in doubt in the counts. The tree ensemble simply
already has it — trees represent interactions by splitting on one feature
inside a branch of another, so the product column was a hint the learner did
not need.

### 2026-10-17 — Confidence-band review completed and scored: the floor is 0.15, not 0.10

Joel finished all 187 rows of `conf_band_review.csv` and revised some early
answers on a second pass. Scored in `analysis/conf_band_decision/`.

**The scoring rule Joel applied is stricter than the one the guide asked for, and
it changes the verdict.** He marked `is_surfer = n` whenever the surfer under the
coral box already had a grey (accepted) box — so `n` means "admitting this box
adds a count that should not be added", whether the box is on open water or is a
second box on a surfer already counted. Under the guide's looser question ("is a
surfer under this box") the band is 114/187 = 61.0% real. Under the rule applied
it is **92/187 = 49.2%**. The 22-box gap is real surfers, already counted.
Production at 0.195 runs 91.8% precision on the 142 COCO-labelled frames, so
every box a lower threshold admits is about twice as likely to be wrong as what
is already in.

**`boxes_missed` is not a review answer, and reading it as one briefly produced
a wrong floor.** The generator copied the column in as `missed - merged` from
`review_all.csv` (named `nobox_misses_this_frame` until it was shortened on
2026-10-15). The first cut of the scoring script treated it as ambiguous and
carried two readings, one of which put the 92 recovered surfers *outside* it and
pointed at a floor of 0.10. Joel pointed out he had never filled that column in.
Its provenance settles it: that earlier review was scored against `boxes_drawn`,
the boxes production emits at 0.195, and the band boxes were never drawn in it —
so a surfer whose only box is a band box counted there as having no box at all,
and **the 92 are inside `boxes_missed`**. Current undercount 2.14/frame, 242
uncounted surfers over the 113 frames, 92 of them (38%) already proposed below
threshold.

| T | admits | recovered | spurious | precision | Δ\|err\| | 95% CI | p | better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.180 | 34 | 19 | 15 | 0.559 | −0.071 | −0.186 to +0.044 | 0.202 | 17/13 |
| 0.170 | 44 | 25 | 19 | 0.568 | −0.124 | −0.248 to +0.000 | 0.056 | 25/14 |
| 0.160 | 62 | 36 | 26 | 0.581 | −0.159 | −0.310 to −0.018 | 0.042 | 33/20 |
| **0.150** | **82** | **45** | **37** | **0.549** | **−0.212** | **−0.389 to −0.035** | **0.023** | **39/27** |
| 0.140 | 108 | 59 | 49 | 0.546 | −0.212 | −0.434 to +0.009 | 0.087 | 43/35 |
| 0.120 | 145 | 74 | 71 | 0.510 | −0.204 | −0.469 to +0.062 | 0.159 | 50/48 |
| 0.100 | 187 | 92 | 95 | 0.492 | −0.204 | −0.522 to +0.097 | 0.233 | 53/56 |

Paired bootstrap CI and Wilcoxon over the 113 frames. **0.150 is the floor** —
the largest improvement in the sweep, the only one clearing p < 0.05 with room,
and inside the 0.15–0.18 range where admitted-box precision peaks at 0.55–0.58.
Everything below it buys nothing measurable: the extra 105 boxes from 0.15 to
0.10 are 47 recovered against 58 spurious, the improvement does not move, its CI
widens through zero, and precision decays to 0.49. At 0.10 the tally is 53 frames
better against 56 worse. And even at its best this is **−0.212 against a 2.14
undercount** — about a tenth of the counting error. 197 of the 242 missing
surfers are still missing at 0.15, most of them never proposed at any
confidence.

**Not adopted.** All 113 frames carry band boxes and came from days chosen
because they had misses, so the set is biased toward undercounting; on frames
that already overcount, 49%-precision boxes can only hurt. The clear-day
overcount re-check and Joel's explicit go-ahead both still stand between this and
a `CONF_THRESH` change.

**The cheaper move is unblocked.** 28 of the 95 spurious boxes sit in static
locations already known about — 18 tree bough on the right edge, 9 shore head at
the bottom centre, 1 wind sock. `TREE_MASK = (1268, 58, 1280, 87)` is too small
to catch the 18, and `FLAG_MASK` does not reach the wind sock's top. Masking them
lifts the band to 57.9% precision and removes the same false positives at the
current threshold or any lower one, at no cost in recall.

**The pose question is answered, and the guide's hypothesis was wrong.** Of the 92
recovered surfers, 64 are prone — but **side-on prone (34) outnumbers end-on (16)
by more than two to one**. The guide supposed end-on would dominate because it is
the smallest silhouette. The surfers the detector nearly misses are mostly lying
flat and broadside. Reviewer confidence was filled on 42 of the 92, median 0.80,
at or below 0.70 on only 15, so the recovered set does not rest on uncertain
calls.

Three things in the notes were logged but not acted on: lens flare called out as
a repeatable same-place artifact (plus 4 more midday left-side glare boxes), 5
band boxes in frames Joel flagged as too foggy to judge that nevertheless passed
`QUALITY_LAPVAR_THRESH = 12.7` (they belong with the 23 frames already in the
fog-gate review), and three separate notes proposing box size relative to other
boxes at the same y as a discriminator — which `analysis/shore_head_zone/` found
carries the opposite sign inside the bluff zone (false positives median width
12.8 against 25.7 for true positives), so any size rule has to be per-region.

### 2026-10-17 — Bluff-head review completed: the zone rule is a 5:1 trade, and untunable

Joel judged all 24 boxes the shore-head zone rule fires on. Scored by
`analysis/shore_head_zone/score_bluff_review.py`.

**19 shore heads** (17 "head on shore", 1 "head and arms", 1 cowboy hat),
**1 box on a surfer who already had a better box**, and **4 boxes that are the
only box on a real surfer**. Deleting a duplicate changes no count, so it scores
with the suppressions: **20 of 24 correct, 5:1**. That takes the evidence base
from the 6 false positives the rule was originally fitted on to 30 judged boxes,
which is what `measure_shore_zone.py` said would settle it.

**The 0.04 boundary gap was the wrong thing to have been worried about.** Nothing
separates the 4 real surfers from the 19 shore heads — confidence 0.24–0.46
against 0.20–0.49, width 12.3–20.1 against 9.2–27.3, height 10.4–16.9 against
7.9–16.3, y1 162.7–169.6 against 163.2–171.8, centre x 534.7–662.6 against
537.9–672.3. Every range overlaps. Tighter variants score better (`x<=620` 8.5:1,
`conf<0.40` 12:1) but each is fitted to which of **four** boxes it happens to
exclude. The rule is a flat trade: take it as specified or not at all.

**Worth 0.080 boxes/frame — 0.063 false counts removed against 0.013 real
surfers lost, net −0.05/frame.** That net runs the wrong way for the count,
since the detector already undercounts by 2.14 surfers/frame. The case for
adopting it anyway is that shore heads are a *systematic* bias rather than noise:
they recur at the same bluff positions day after day and concentrate on clear
bright days, so they do not average out across hours the way a random false
positive does. Precision improves and the count cost is a fortieth of the
undercount it adds to.

**It should go in before any `CONF_THRESH` change.** The band review holds 9
rejected shore heads over 113 frames, all currently excluded by the threshold
alone; a 0.15 floor admits 3 of them (0.027/frame, a third of what the zone
catches) and a 0.10 floor admits all 9, doubling it. (The earlier estimate of 8
was made at 136 of 187 rows filled.)

Two items raised and not acted on. One of the 4 real surfers is noted "surfer
standing on beach w/ board in-hand" — whether a person on the beach holding a
board is a count is a definition this series has never written down, and it
changes the rule's ratio to 6.7:1 if the answer is no. And the first reviewed
frame is noted "blurry w/ condensation over 80% and should be gated out of
detection" despite passing the quality gate; it belongs with the 23 frames in
the fog-gate review. The x-range watch item stands: two of the four real surfers
sit in the right third of the 400–680 zone, as does the rightmost shore head.

### 2026-10-17 — Bluff-head zone adopted into production detection

Joel's go-ahead on the 5:1 evidence above. `code/detect_surfers.py` gains a
third static false-positive zone beside `TREE_MASK` and `FLAG_MASK`:

```python
BLUFF_MASK = (400, 164, 680, 180)
CONF_THRESH_BLUFF_MASK = 0.5
BLUFF_EDGE_Y = 179.0                  # box bottom must reach the ROI edge
```

All three conditions are required together. The edge clip is what carries the
rule: the ROI is rows 420–600 of the 720-row camera frame and the bluff path
runs at y 590–660, so a person up there enters the image only as the top of a
head and the box is always cut off by the ROI's bottom edge. A surfer in the
water at the same image position sits clear of it.

Verified against the evidence it was adopted on: the filter drops all 24
reviewed boxes and exactly those 24 across the 300-frame sample. Two tests
added to `tests/test_detection_geometry.py` — one checking that zone, edge and
confidence are each necessary, one asserting the filter still drops the whole
reviewed set so the rule cannot drift away from its evidence. 17 pass.

**The definition question is settled.** The box noted "surfer standing on beach
w/ board in-hand" is a real count — Joel: he is standing in knee-deep water
wading out to surf, and a surfer on the beach is a surfer. The ratio stays 5:1.
The series counts people who are there to surf, not only people already in the
lineup.

**Not done, and it needs a decision:** `predictions.csv` holds 2,184 historical
rows counted without this zone, and the nightly run now applies it. That is a
step change of about −0.08 counts/frame (0.5% of a 14.7 mean) partway through a
series the forecast trains on. Re-detecting the 6,543 archived crops would make
the series consistent; leaving it means a small discontinuity dated 2026-10-17.

---

## 2026-10-18 — The bluff zone applied to history, scoped to one model era

Joel chose to re-detect only the rows the current weights already counted. Done:
**27 of 382 rows changed, every one of them downward, net −28 surfers
(−0.073/frame)**, fog-era mean count 12.123 → 12.050. Rows before 2026-09-21 are
untouched, `human_count` is preserved, and the discontinuity now sits on the
2026-09-21 model boundary instead of creating a second one.

Two things had to be got right first, and neither was obvious.

**`predictions.csv` spans two model eras.** Of the 1,963 countable rows, 1,581
were counted with the October 2025 weights and only 382 with `20260921_fog`,
adopted 2026-09-21. A full re-detect was described — and approved — as applying
the new zone to history. It would in fact have re-counted a year of history with
weights it was never counted with, moving rows in both directions and
invalidating every measurement calibrated on the old counts, including the hand
reviews and the forecast's training series. The zone change was the stated
reason; re-counting the archive under new weights was the actual effect. Scope
is now `--since 2026-09-21`.

**A production count is a three-frame mean, not a frame count.** The first
attempt at the re-detect recounted through `run_inference()` on the primary crop
alone. Production uses `run_inference_multi()`: `surfer_count` is
`round(mean(...))` over the primary crop and the two side frames either side of
it, and that mean carries a per-frame stdev averaging 0.69. All 382 fog-era rows
satisfy `surfer_count == round(frame_count_mean)`. Recounting one frame
therefore moved 174 of 382 rows, **71 of them upward**, for a change that can
only ever subtract — pure frame-sampling noise presented as a zone effect. The
tell was the direction: a mask cannot add a surfer. `predictions.csv` was
restored from its backup and the script rewritten to recount through
`run_inference_multi`, writing `frame_count_1..3`, `frame_count_mean` and
`frame_count_stdev` along with the count. The corrected pass moves only
downward.

The lesson generalises past this change: `frame_count_*` are derived columns, not
hand-entered ones, and any tool that rewrites `surfer_count` without rewriting
them leaves the file internally inconsistent.

---

## 2026-10-18 — Crowd-dependent threshold and crowd-aware suppression: built, measured, off

Two requests: build the crowd-dependent threshold the `CONF_THRESH` re-check
pointed at, and fix the overlapping boxes on clustered surfers. Both are built,
tested and **inert by default**. Full numbers in
`analysis/crowd_threshold/results.md`.

**The overlapping-box problem runs the other way.** On the 61 held-out labelled
frames production keeps 1,394 boxes, 183 of them false positives — and only
**10 of those 183 are a second box on an already-counted surfer**. 173 are
isolated, and the false-positive rate is flat against local density (0.129 at
zero neighbours, 0.158 at five or more). The boxes piling onto clusters are
mostly real adjacent surfers, and `CONTAINMENT_THRESH = 0.7` is deleting them:
scored against box-level truth, suppression is monotone the wrong way on both
train and held-out frames, with "off" giving the best recall and count error.
This is the Adaptive NMS result (Liu et al., CVPR 2019) — in a crowd, heavy
overlap is evidence of two people rather than one found twice. Suppressing
harder, the instinctive fix, makes every set worse.

**A crowd-dependent threshold removes the objection that sank the flat cut.**
The flat 0.150 was rejected partly because it cost +0.056 mean error on the
emptiest quartile. A count-indexed ramp costs nothing there — below a count of 10
it *is* 0.195 — while still taking 0.33 off the busiest quartile. The labelled
set cannot test this (its emptiest quartile averages 8.3 surfers), so it was
measured on the 263 hand-counted frames by replay.

**The blocker is the truth data, not the instrument.** Three rule families have
now been measured — flat threshold, count-indexed threshold, density-adaptive
containment — and all three split identically: `reviewdays` and box-level truth
gain, `spotcheck` loses. Together the two rules move box-level |error| 2.31 → 1.85
(p=0.002) and `reviewdays` 1.50 → 1.30 (p=0.010), against `spotcheck` 1.23 → 1.58
(p=0.030).

**Two corrections to the re-check that preceded this.** First, it treated
`spotcheck` as the set a change must clear because it was the only set
independent of the band review. There is a third protocol: box-level CVAT
annotation, independent of both, which at matched crowd levels agrees with
`reviewdays` band for band (0.924 against 0.926 overall) while `spotcheck` sits
at 1.021. Second, it explained the disagreement as a difference in crowd mix.
That is wrong — the mixes are nearly identical and `reviewdays` is the emptier
set. What remains is the protocol confound: the 2 frames that appear in both
count sets have the box-by-box truth reading +2 and +1 above the direct count,
mean +1.5 against a set-level gap of 1.65.

**The decisive next step is a review task.** Hand-count ~30 frames with one
protocol, including frames already in `reviewdays`, and the gap becomes a number
instead of a two-frame hint.

Also in this change: `detect_surfers.py` now has a single detection path.
`run_inference()` wraps `run_inference_with_boxes()` rather than duplicating its
body — the duplication was live, and a tool written against the wrong copy is
what produced the phantom upward count changes recorded above. Verified
behaviour-identical: recounting 20 already-recounted rows changes nothing.

---

## 2026-10-18 — The protocol gap is measured: the direct count reads 11% low

The disagreement that blocked three rule families turned out to be answerable
from data already on disk, with no review at all. 15 labelled frames are also in
`spotcheck` and 11 in `reviewdays`, so each count protocol can be compared
against CVAT box truth on the same frames.

| | mean gap vs CVAT | n | below / above | sign p |
|---|---:|---:|---|---:|
| `reviewdays` (box-by-box) | +0.27 | 11 | 5 / 5 | 1.00 |
| `spotcheck` (direct count) | **−3.27** | 15 | **14 / 0** | **0.0001** |

The direct `my_count` protocol reads **−14.4% relative**, flat across crowd
levels (r = −0.08, p = 0.77). Correcting `spotcheck` for that single bias
reverses its verdict on every rule measured this week: the combined
crowd-dependent threshold and adaptive containment go from +0.349 (p = 0.029,
against) to **−0.502 (p = 0.000, for)**, and its production ratio moves from
1.021 to 0.907 — landing with CVAT's 0.924 and `reviewdays`' 0.926.

**All three protocols agree once the measured bias is removed.** The direction is
the opposite of the hypothesis the two-frame overlap suggested: it is not that
the box-by-box review reads high, it is that a direct count of a crowded scene
reads low, which is the known behaviour of direct enumeration.

This also retires the reasoning in `analysis/conf_thresh_recheck/` that
`spotcheck` is "the set a change must clear." It was the only set independent of
the band review, but it is also the only one carrying a measured bias.

**What is still open** is narrower: which protocol is right. CVAT annotation and
`reviewdays` share a mode of looking — slow, magnified, box-assisted — so the 11%
is either real surfers a glance misses or marginal blobs close looking
manufactures. No existing frame separates those, because every frame with a
careful count was counted carefully.

`data/reviews/protocol_review/` settles it: 30 fresh frames counted twice by the
same reviewer, direct count first and unprimed, box-by-box second on a different
shuffle, drawn from the current model era across five crowd strata and excluding
every frame already in `reviewdays`, `spotcheck` or the CVAT splits. Pass B is
not generated until pass A is returned — if both sheets exist at once the second
anchors on the first and the paired difference collapses. Built by
`code/make_protocol_review.py`; protocol in that folder's
`counting-protocol-review.md`. Paired, n = 30 detects 0.53 × SD ≈ 1.32 surfers
against an effect of about 3.3.

### 2026-10-20 — the forecast's lower band edge moved q0.10 → q0.15

Every band printed since the 2026-10-12 refit had `lower_q10 = 0` on every
hour. Not the lead-time widening added in October — that factor is 1.023 at
lead 1, which cannot move a 23.8-surfer prediction to zero. The cached q0.10
model had collapsed to a constant:

```
data/model_cache/chart_models.joblib   fitted_at 2026-10-12T20:31:39
  q0.1: ConstantQuantileModel   degenerate=True   value=0.0
```

This is the collapse `fit_quantile_model_robust` is built to detect, and
`plot_daily_prediction` opts into it deliberately with `allow_degenerate=True`.
It was not a mis-fit. The empirical 10th percentile of `surfer_count` is now
exactly 0.00, so a flat zero is the correct answer at that level:

| q | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 |
|---|---:|---:|---:|---:|---:|
| value | 0.0 | **0.0** | 1.0 | 1.0 | 2.0 |

The share of empty hours is seasonal and climbing into winter — 8.0% in
2026-07, 7.6% in 2026-08, 13.0% in 2026-09, **19.5% in 2026-10**, against
33.8% and 38.9% recorded in 2025-11 and 2025-12. That explains the earlier
four-day episode (forecasts made 09-30 to 10-03) which recovered on its own on
10-04: it was marginal then. It is not marginal now. Refitting on today's 1,984
rows collapses at **every** `min_samples_leaf` candidate from 20 to 200, with a
training std of 0.0000, so the condition would not have self-healed.

**Why it mattered more than the chart.** A floor at zero cannot be missed from
below, because counts are never negative, so it hands the coverage metric free
credit — the trap `fit_quantile_intervals`' own docstring warns about. Across
the 2,347 scored hours then in `forecast_log.csv`:

| | n | coverage | miss low | miss high |
|---|---:|---:|---:|---:|
| lower edge pinned at 0 | 1,024 (44%) | 96.6% | **0.0%** | 3.4% |
| lower edge above 0 | 1,323 | 69.3% | 22.3% | 8.4% |

The headline coverage was a blend of a real 69% and a structurally free 97%.
`calibrate_lead_bands.py` fits its widening factors off `lower_q10` in that
log, so its `raw_required_k` of 1.0 at lead 1 is partly this artifact rather
than a calibrated band — the lead-band question wants re-running once a season
of two-sided bands exists.

**The change.** `FAN_LEVELS` lower edge 0.10 → 0.15 — the first level that
still learns anything (fits at `min_samples_leaf` 20, training std 5.36). The
interval is now 75% central, and `BAND_LABEL` is derived from `FAN_LEVELS`
rather than typed, so the chart legend, the side table and the email cannot
drift from the levels actually fitted. A forced refit produced lower edges of
0.70 to 13.62 across the day instead of thirteen zeros.

Three things worth recording about the edges of this change:

- `reconstruct_forecast` in `email_daily_report.py` indexed `q[0.10]` as a
  literal and would have raised `KeyError` on the first day with no recorded
  forecast. Now reads `pdp.FAN_LEVELS[0]`.
- The CSV column names stay `lower_q10` / `upper_q90`: five readers address
  them by name and `forecast_log.csv` holds 2,347 scored rows under them.
  The levels are recorded beside them in new `band_lower_q` / `band_upper_q`
  columns, so the seam is visible and a coverage number can be scoped to one
  era instead of silently pooling two nominal bands. `build_forecast_log.py`
  fills pre-2026-10-20 rows with 0.10/0.90, which is what they were.
- The email label is read off the forecast FILE, not off today's constant, so
  re-scoring an August day still calls its band 80%. Verified on 2026-10-19,
  which still reports "14 of 14 hours inside the 80% range" with every lower
  edge at 0 — the old behaviour, preserved, and a fair illustration of why it
  needed changing.

**Not adopted: the hurdle model** (option 2, `code/eval_hurdle_model.py`,
already measured 2026-09-22 — better pinball on 5 of 5 seeds but 80% coverage
moves the wrong way on 3 of 5). Still Joel's call; q0.15 is the smaller change
and does not alter the model family or require re-exporting the public release.

### 2026-10-20 — the band condition now checks itself in the nightly email

The q0.10 collapse above went unnoticed for eight days. Nothing raised: the
only trace was a `NOTE:` line in the chart step's output, and the printed band
looked like a band. The condition is now checked every night in step 10 and
reported in the email, with no change to what runs when things are fine.

`band_health_note()` in `code/email_daily_report.py` reads two signals:

1. **The newest forecast's lower edges.** The symptom itself rather than a
   proxy — an edge at zero cannot be missed from below, so it inflates
   coverage instead of describing uncertainty. Fires on a partial pin as well
   as a total one, because the 09-30 episode was partial.
2. **The share of empty hours**, cumulative and over the trailing 30 days,
   against `EMPTY_SHARE_TRIGGER = 0.30`. The leading indicator: it is what
   drags the low quantiles onto the floor, and it moves seasonally, so it
   gives warning before a band actually collapses. 0.30 is the point at which
   the hurdle model in `code/eval_hurdle_model.py` is worth the model-family
   swap, so the message names it and the measurement behind it.

**Cost is why it is these two signals and not a refit.** Measured at **11 ms**
— one 1,984-row CSV read and one 13-row read, no model fitting. Re-running the
hurdle comparison would fit nine quantile models twice over several seeds,
which is far too heavy nightly and is not needed to know whether to look. The
email stays silent when both signals are clear, so the note means something
when it appears.

`tests/test_forecast_band_health.py` covers it: fires on a full and a partial
pin, quiet on a two-sided band, reads the newest forecast rather than the
oldest, does not mistake `forecast_log.csv` for a forecast (it shares the
directory and the columns), inclusive at the trigger boundary, and reports
rather than raises on a missing or unreadable file. Also asserts
`BAND_LABEL` still matches `FAN_LEVELS`, since a typed label is what let the
displayed band drift from the fitted levels in the first place. 34 tests pass.

### 2026-10-20 — the band change documented, and the three places it had broken

Writing the band change up for the README surfaced that it had broken two
command-line scripts, which is what repeating a constant in four files buys.

- **`code/predict_surf_count.py` raised outright.** It fitted a literal q0.10
  with `allow_degenerate=False` on all 1,984 rows, which is exactly the case
  that now collapses at every `min_samples_leaf` candidate. The script is in the
  README's "Run It Yourself", so it was broken for any reader following it.
- **`code/demo_predictions.py` silently printed a floor of zero** — `[0, 42]`,
  `[0, 24]` — because it fitted its own literal q0.10 on a split where the
  collapse survives at leaf 200.
- **`code/export_model_release.py` is one candidate from the same failure.** Its
  q0.10 fit on the release split survives only at `min_samples_leaf` 200, the
  last value tried, so a future re-export may raise. Left at 0.10 deliberately:
  it ships the pair every interval figure in `MODEL_CARD.md` was measured on,
  and changing the released bundle's band is a separate decision from changing
  the chart's. Recorded in the model card and in `PROJECT_FILES.md` instead.

`fit_surfer_count_model.BAND_LOWER_Q` / `BAND_UPPER_Q` / `BAND_LABEL` are now
the single source of truth. `plot_daily_prediction.FAN_LEVELS` builds its
display triple from the pair, and both command-line scripts read it, so the
label cannot drift from the levels fitted. After the fix the ranges are
informative where they should be and still zero where they should be: `[16, 42]`
on a busy hour, `[0, 2]` on a genuinely empty one, and `predict_surf_count.py`
prints "75% range" without the string appearing in it.

Docs brought in line with the 75% band and with what now watches it:

- **README** — three new subsections before "What these numbers do not cover":
  why the range is 75% (with the seasonal empty-hour table, the empirical
  quantiles, and the coverage split that shows 44% of scored hours were free
  credit), what the two automatic checks are, and what the hurdle model is if
  the 30% threshold is crossed this winter. The headline coverage row is now
  labelled as the pre-2026-10-20 figure rather than silently restated.
- **`docs/HOW_IT_WORKS.md`** — a zero-inflation section carrying the same
  tables, the two checks, and the hurdle-model composition, plus a note in
  "Known limitations" that coverage figures measured before 2026-10-20 describe
  the older band and that `band_lower_q` separates the two eras.
- **`MODEL_CARD.md`** — the architecture section now states that the bundle
  ships q0.10/q0.90 while production draws q0.15/q0.90, that the card's interval
  figures therefore describe a band production no longer draws, and that the
  bundle's own q0.10 fit is marginal. A known-limitation bullet covers the
  zero-inflation and the measured-but-unadopted hurdle model.
- **Mentions of the nightly email removed from the README**, including the
  `SMTP_*` / `EMAIL_TO` variable list entry; `.env.example` remains the full
  reference for configuration.

`tests/test_forecast_band_health.py` gained a test that the band pair is read
rather than repeated — asserting `FAN_LEVELS` derives from it, the two labels
agree, both command-line scripts import it, and `export_model_release.py`
deliberately does not. 35 tests pass.

### 2026-10-20 — the public release re-exported onto q0.15/q0.90

The released bundle still shipped q0.10/q0.90 after the chart moved to
q0.15/q0.90, so every interval figure in `MODEL_CARD.md` described a band
nobody could see. Re-exported, and the card re-measured from the new bundle.
`code/export_model_release.py` now reads `BAND_LOWER_Q`/`BAND_UPPER_Q` like
everything else, and its coverage metric key and note are derived from the pair
rather than naming a frozen "80pct".

| | old bundle (2026-09-23) | new bundle (2026-10-20) |
|---|---:|---:|
| band | q0.10/q0.90 (80%) | **q0.15/q0.90 (75%)** |
| held-out rows | 352 | **417** |
| held-out window | 2026-08-29 → 09-21 | **2026-09-20 → 10-19** |
| train rows | 1,242 | 1,567 |
| MAE | 7.60 | **6.30** |
| RMSE | 10.43 | **8.91** |
| mean bias | −1.84 | **+1.02** |
| interval coverage | 71.6% of 80% | **60.4% of 75%** |

**None of those pairs are comparable**, and the card now says so: the band
changed, the window moved forward a month, the record grew by 390 rows, and mean
actual count fell from 15.9 to 12.08. The MAE improvement is mostly the easier
window.

**The re-export turned up a complication that cuts against the band change.**
On the forward train split the old q0.10 edge had *not* collapsed. It still
fitted — at `min_samples_leaf` 200, the last candidate — and it was a varying
model rather than a floor, with 18.2% of actuals falling below it. Measured on
the same 417 rows the old 80% band covers 74.8% against its target while the new
75% band covers 59.5% against its. So:

- The collapse is real where the chart fits, on all 1,984 rows, where every
  candidate from 20 to 200 returns a training standard deviation of 0.0000. The
  chart had no alternative.
- But **the band is not better calibrated for having moved** — it is more
  accurately labelled and worse covered. Raising the lower edge pushed it
  further above a large mass of near-zero actuals.

The cause is now visible in the error-by-count breakdown, which the card gained:

| bucket | n | MAE | bias |
|---|---:|---:|---:|
| 0–5 | 149 | 4.18 | **+4.01** |
| 5–15 | 132 | 5.77 | +3.73 |
| 15–30 | 93 | 6.38 | −0.32 |
| 30+ | 43 | **15.05** | **−14.74** |

The model invents about four surfers on near-empty hours and loses fifteen on
the busiest; the headline +1.02 is those cancelling. The production band now
misses **33.6% low against a 15% target** and 7.0% high against 10% — a
reversal of the 2026-09-23 reading (9.4% low, 18.8% high, high edge losing).
That is the quiet-hour over-prediction, not the edge level, so the fix is the
hurdle model or recalibration rather than another edge.

**Third data point for the bias-instability claim.** The backtest bias has now
been −1.84 and +1.02 on the same model family and the same split scheme, with
the live record at +1.87 in between. The card's "it is lagging the level, not
biased in a fixed direction" argument predicted this and now has a sign flip in
the backtest itself to stand on.

`analysis/surf_count_model_calibration/plot_calibration.py` gained level 0.15
and the (0.15, 0.90) interval, so the ladder covers the band production draws
and can be compared like for like with the bundle: 59.5% there against the
bundle's 60.4%, the usual row-or-two difference from enforcing monotonicity
across ten levels instead of two. Full ladder on the current record: 16.8 /
32.4 / 49.2 / 59.5 / 74.8% against nominal 20 / 40 / 60 / 75 / 80%.

Two tests added: the band pair is read rather than repeated in all three
fitting scripts (no `0.10, 0.90` literal left in any of them), and the shipped
`release_metadata.json` quantiles match `BAND_LOWER_Q`/`BAND_UPPER_Q`, so the
bundle and the chart cannot drift apart again. 36 tests pass.

### 2026-10-20 — the counting-protocol review: the 11% does not reproduce

Both passes of the paired review came back (30 frames, direct count then
box-by-box, generated 2026-10-18 and 2026-10-19). The review was built to
settle whether the direct count (`spotcheck`) reads about 11% low against
box-assisted counting (`reviewdays`, CVAT), because that single bias was enough
to flip `spotcheck` from rejecting the crowd-dependent detection rules to
endorsing them.

**It does not reproduce.** On the same frames counted both ways, the direct
count did not read low. The `spotcheck` −3.27 was a property of that sitting or
of its frames, not a protocol bias in the direction assumed, so the argument
that was going to unblock `CROWD_THRESH_SCHEDULE` and
`CONTAINMENT_DENSITY_SLOPE` is gone. **Both rules stay off.** This is the
outcome the review doc listed as "the two agree — the rules stay off until there
is a better reason."

**What the review does not settle is the size or direction of any residual
gap, and the numbers should not be quoted as if it did.** The paired difference
ran the other way (box-by-box slightly *below* the direct count), but it is
inside the noise:

- 15 of 30 frames tied exactly, and seven frames carry the whole result.
- All of the signal sits in the crowded strata (A≥20: Wilcoxon p=0.007; A<20:
  p=0.26), where the reviewer's own stated ± averages 2.00 against a mean
  absolute difference of 1.93 — the gap is the size of the declared
  uncertainty.
- 22 of 30 frames agree within that stated ±; 26 of 30 once the correction
  below is applied, which takes the sign test to p=0.065.
- Settling a 0.5-count gap at 80% power would need about 111 frames plus a
  retest arm, for a quantity now bounded well below the 3.5-count swing that
  made it matter.

**Two flaws in the review design, both mine.** First, the sheet had no column
for a box covering more than one surfer, so the reviewer recorded those in prose
and — correctly, since there was nowhere to put them — left them out of the
missed-surfer count. Fifteen boxes carry such a note: ten flat "2 surfers", two
hedged, two speculative, and one "several". One box runs the other way
(`B24`/27, the same surfer as box 25, both marked `y`). So the box-by-box total
undercounts by at least 12 of 650, and restoring it is what moves the sign test
to p=0.065. **`reviewdays` has the same hole** — its truth is `TP + missed`,
with no slot for two surfers under one box — which biases the historical
`reviewdays` +0.27 low by roughly the same mechanism, and `reviewdays` is the
protocol that endorsed the rules.

Second, nothing was counted twice in the same mode, so there is no intra-rater
noise floor and the observed SD of 1.88 mixes protocol effect with the
reviewer's own stochasticity. The blind-adjudication design called for 10%
repeats for exactly this; passes A and B have none.

**The detector numbers from pass B stand on their own**, since they do not
depend on the A-vs-B comparison: box precision 97.9% (603 of 616 judged boxes),
recall 92.6% against surfers with no box at all, 90.9% once in-box extras count
as misses. The detector runs −1.13 per frame against box truth and −2.17
against the direct count, bracketing the ~7.7% undercount already on record.
A confidence sweep over the reviewer's verdicts puts the current
`CONF_THRESH = 0.195` at the best F1 (0.952); 0.35 would trade 3 false
positives for 33 extra misses.

**Where the rules get judged instead.** `eval_detector.py` already scores
count-level accuracy on whole frames through the production inference path
against the held-out CVAT split (128 tiles / 612 boxes, with 176 / 1,131 on
val). That is a careful, independent, already-annotated reference, so the two
detection rules can be decided there without resolving which hand-count
protocol is right and without more hand counting.

**Items the review turned up for other threads**: two standing surfers flagged
for the posture list (`B05`/22, `B22`/2); the lens flare in its usual spot twice
(`B09`/1, `B17`/1), where `B17`'s only box *is* the flare, making that frame a
pure false positive and strengthening the logged lens-flare item; and `B28`,
11 missed surfers under high glare on small waves, the worst frame in the set.
Before any future review: add a `surfers_in_box` integer column, include ~10%
repeat frames, and make the drawn boxes more transparent with the clean crop
alongside for comparison (all three requested from the review itself).

### 2026-10-20 — the band's edges adopt a hurdle fit; the median does not

The lower edge moved q0.10 → q0.15 earlier today, and the re-export showed that
had bought a more accurate label and worse coverage: 33.6% of hours missed below
a band whose lower edge is nominally the 15th percentile. The cause was visible
in the error-by-count table — +4.01 bias on hours with 0–5 actual surfers
against −14.74 on hours with 30 or more — so the edge level was never the lever.

**The evaluation that existed could not answer this, for three reasons.**
`eval_hurdle_model.py` had been written in September and split rows at random
(`train_test_split`, `random_state=42`). That is the leak B21 documents: at
about 13 rows per day a random 20% split puts hours from the same day on both
sides, so both the baseline and the hurdle were told the test day's own crowd
level. It also hardcoded q0.10/q0.90, so after the edge moved it was scoring a
band nobody draws. And its conditional-quantile composition took the nearest
grid level at or above the target rather than interpolating — despite a comment
saying otherwise — biasing every row's lower edge high by up to a 0.05 step.

Rebuilt onto a forward whole-day split, with 0.15 and the production pair read
from `fit_surfer_count_model`, linear interpolation between bracketing grid
levels, the conditional stack forced monotone before composition, and a
rolling-origin mode over four successive ~15-day windows — because one forward
split is one month of weather and the verdict turns on coverage, which is
noisier than a mean.

| on 417 held-out hours | one per level | hurdle |
|---|---:|---:|
| mean pinball loss | 2.2616 | 2.2512 (CI [−0.050, +0.030]) |
| 75% band coverage | 59.0% | **70.5%** |
| missed below (target 15%) | 33.3% | **22.5%** |
| 80% band coverage | 72.4% | **82.3%** |
| median bias, 0–5 actual | +4.67 | +4.49 |

Smaller below-band miss rate in **4 of 4** rolling windows (mean 28.5% → 22.2%),
lower pinball in **1 of 4** (2.4802 vs 2.4829).

**So the earlier verdict inverts.** The September reading — better pinball on 5
of 5, worse coverage on 3 of 5, therefore "a sharper model rather than a
strictly better one" — was an artifact of the leak. On a split that matches how
the model is used, pinball is a tie and coverage is a clear gain.

**Adopted for the two band edges, not for the median.** This is the part worth
stating plainly: the hurdle was proposed, including by me earlier today, as the
fix for the quiet-hour over-prediction, and **it is not**. The median's bias on
hours with 0–5 actual surfers goes +4.67 → +4.49, which is nothing. What the
hurdle fixes is the lower tail. The near-empty bias is a point-prediction
problem and belongs to the post-hoc affine recalibration already measured and
unadopted (−0.276 MAE, p < 0.001), which is now the next thing in this thread.

`fit_hurdle_band` returns one `HurdleQuantileModel` per level over a shared
`_HurdleCore` holding the classifier and the 19 conditional fits. The sharing is
not cosmetic: each edge otherwise re-ran the classifier and all 19 conditional
models, 0.11 s a call, which across ~104 forecast hours is most of a minute of
duplicate work. A one-entry memo on the core, excluded from the pickle via
`__getstate__`, is exactly sized for the chart's access pattern — both edges
called back to back on the same single-row frame — and took 100 hours × 2 edges
from 22 s to 0.11 s.

`MODEL_CACHE_VERSION` was added alongside, because the existing cached fit was
not merely old but the wrong model: without a version key the chart would have
kept drawing one-per-level bands for up to `REFIT_AFTER_DAYS` with nothing to
show for it.

**The nightly band check had to be inverted too, and this is the subtle part.**
It fired on any lower edge at or below zero, which was right when a zero could
only mean a collapsed constant. A hurdle returns zero exactly when P(no surfers)
exceeds the band's lower quantile — a correct, informative answer about a dawn
hour in late October, and on the 2026-10-21 outlook that is 35 of 90 hours. Left
alone the check would have false-alarmed every night from tomorrow. It now fires
when the lower edge does not **vary** across the day (tolerance 0.01, and a
single-hour file is never called constant), or sits at zero on 80% or more of
its hours. The flat test deliberately does not look at the value, because
`fit_quantile_model_robust` reports whatever constant a collapse settles on and
the conditional q0.05 on the positives collapses to ~1.00, not 0.

Verified end-to-end rather than by unit test alone: a full `--no-cache` chart run
reproduced `fit_hurdle_band`'s held-out numbers exactly (70.5% / 22.5% / 7.0%),
and tonight's real artifacts were backed up and restored afterwards, since the
run rewrites the week record and the charts. On the 90-hour week outlook the
effect is a narrower, differently shaped band: mean width 18.99 → 17.39, lower
edge mean 6.03 → 6.69 but zero on 35 hours against 23, upper edge mean
25.03 → 24.08, the median unmoved (max change 0.36), and `crowd_level` different
on 9 of 90 hours, since the rating interpolates between q0.50 and q0.90 and the
upper edge moved.

**What is left.** The remaining distance from 22.5% to the 15% target is mostly
the empty-hour classifier: AUC 0.826, but it under-predicts emptiness at 11.7%
against an actual 16.5%, and in nearly every probability bin. Isotonic
calibration lifts AUC to 0.856 and Brier to 0.1133 → 0.1042 while moving that
mean only to 12.5%, and the week-by-week shortfall tracks the rising autumn
empty share — forward distribution shift, not a calibration-method choice.

The released bundle was **not** re-exported: it still fits one quantile model per
level, so every figure in `MODEL_CARD.md` still describes the model it ships.
The card now says so explicitly rather than leaving the two to be conflated.

Also confirmed tonight, closing the item left open this morning: with the q0.15
edge in place the band check reads quiet against the real
`forecast_2026-10-21.csv`, whose lower edges run 0.45, 1.34 and up rather than
the flat zeros of 10-13 through 10-19.

42 tests pass. Six uses of "honest"/"honestly" removed from four files and this
one's own earlier prose while passing through.

### 2026-10-21 — the published median is recalibrated nightly

The hurdle fixed the band's lower tail yesterday but, as recorded there, did not
touch the median's over-forecast on quiet hours. The tool for that had been
measured on 2026-10-03 and left unadopted: a post-hoc affine map fitted on the
scored record (`analysis/forecast_recalibration/test_recalibration.py`), then
−0.276 MAE on 625 rows over 10 target dates.

**Re-measured before adopting, because two and a half weeks had passed.** The
case had grown, not shrunk: on 2,410 rows over 26 target dates, each corrected
only from dates scored before it, the global affine takes MAE 5.976 → 5.390
(−0.586) and bias +1.84 → +0.34. Per-lead affine (−0.557) and every EWMA offset
(−0.36 to −0.41) also help, and again the simplest helps most. Checked at the
units that carry real independence rather than rows: better on 23 of 26 target
dates (sign test p = 0.0001) and in 4 of 5 target weeks. The exception is the
first partial week, when the fit had the least history. At lead 1, the horizon
the evening email scores, MAE goes 5.438 → 5.022.

By actual count it is a trade, not a fix: 0–5 bias +4.54 → +2.98, 5–15 +5.33 →
+3.77, 15–30 +0.30 → −1.14, 30+ −13.27 → −14.54. One line cannot correct both
ends, because packed hours are mostly forecast mid-range. By predicted count —
what a reader of the chart sees — the 0–5 and 15–30 buckets go to essentially
zero bias (+1.26 → −0.07, +1.39 → −0.02).

**Wired in as `fit_point_recalibration` / `apply_point_recalibration`** in
`plot_daily_prediction.py`: fitted once per run on every scored row, applied to
each hour's median, clamped into the hour's band and at zero. The corrected
value becomes `quantiles[0.50]`, so the chart line, the side table, the crowd
level and both CSVs all read the same number. With the guard thresholds in
place (400 rows, 7 dates) and clamping, the forward test reads lead-1 MAE
5.695 → 5.142 and all-lead 6.193 → 5.510, bias +1.93 → +0.15. Clamping costs
0.008 MAE at lead 1 and binds on 5.8% of rows.

**The design point that matters most is the feedback loop.** From tonight on,
`predicted` is the corrected median. Had the nightly fit read that column, it
would be fitting a correction to its own previous output. That would drift
toward the identity whatever the model's actual error was, and the correction
would quietly switch itself off. So each forecast row now also records
`predicted_raw`, along with the `recal_a`/`recal_b` that were applied. The fit
reads `predicted_raw`, and `build_forecast_log.py` fills it from `predicted` for
every earlier row, where the two were the same thing. The analysis script was
switched to `predicted_raw` for the same reason, so it keeps measuring the model
rather than the corrected output. A test builds a log in which the published
column is already perfectly calibrated and the raw one is off by a known map,
and asserts the fit recovers the map.

Guards, all falling back to the identity rather than raising, because a thin or
missing log must not stop the chart: fewer than 400 scored rows or 7 target
dates, a constant prediction column, or a fitted slope outside 0.5–1.5. The run
prints which case applied, and the footer states the map in use.

**One thing checked rather than assumed.** The map sends raw medians below about
3.4 to zero: 28 of 89 hours on the 2026-10-21 week outlook. A least-squares
line is not a median, so a zero median could have been an artifact of fitting
a mean. It is not: in the record, hours with raw forecast 0–2 were 68.8% empty,
with median actual 0.00, and forward in time the hours the map sent to 0 were
71.3% empty, with MAE 0.89 → 0.39. The model's low end was simply too high.

Verified end-to-end twice with `--no-cache` chart runs: first fit a = −3.86,
b = 1.147 on 2,451 rows over 28 dates; lower ≤ median ≤ upper on every hour of
both files; footer rendered and checked by eye. Both runs' artifacts were
removed or restored afterwards. `forecast_2026-10-22.csv` is write-once, and
tonight's real run has to be the one that writes it.

Not in the released bundle, and `MODEL_CARD.md` now says so: the correction
needs the scored record, which a bundle reproducible from the public splits
does not have. The `reconstruct_forecast` fallback in `email_daily_report.py`,
used only when no recorded forecast exists, still refits the plain model
without the hurdle or this correction. It is labelled a reconstruction and is
left as it was.

15 tests added (`tests/test_point_recalibration.py`); 57 pass.

---

## 2026-10-22 — README overhaul drafted, and six walk-through figures

The README had grown by accretion: accuracy sections written as changes landed,
the forecast's October model work explained in full on the front page, and no
order a newcomer could follow. Joel marked up an outline (why → today's
forecast → how it works → findings → accuracy → limits → next → try it) and the
new page is drafted as `README_draft.md`. It is not swapped in yet: the nightly
job stages and pushes `README.md`, so a draft edited in place would have been
published that night.

Technical material moved rather than cut. `HOW_IT_WORKS.md` gained "Against a
human count" (the hand-review table, why it differs from validation precision
and recall, the breakdown of misses) and "The live record" (scored forecast
error and coverage by lead); setup, environment variables, data locations and
the schedule moved to the new `docs/SETUP.md`.

**Stale claims found on the way, all fixed or rewritten from fresh runs.**
- The forecast caption said the forecast "runs about one surfer low". The log
  says the opposite: actual − predicted averages −1.16 over 367 day-ahead hours,
  so it runs about 1.2 *high*.
- The accuracy section said the range "stops holding by seven" days, catching
  63%. True in September; on the record through 2026-10-21 the 80% band caught
  80–85% at every lead. `forecast_accuracy.png`'s title said the same thing in
  a hardcoded string. It now follows the data, and the coverage panel scores
  only 10th–90th band rows rather than pooling them with the 15th–90th rows
  made since 2026-10-20.
- `HOW_IT_WORKS.md` still described the band check as firing on any zero edge,
  the rule replaced on 2026-10-20.
- The README called no published work or website a surfer-crowd forecaster.
  The academic half holds; the website half does not. crowdfactor (open source,
  Venice Breakwater) counts and predicts much as this project does, and SurfMap
  lists typical hourly crowds. Both are now in `works_cited.md`, and the
  README claims a published, scored record rather than novelty of the idea.

**Figures** (`analysis/readme_figures/make_readme_figures.py`): a pipeline
diagram following one real hour (2026-10-17 11:14, 19 surfers, chosen because
that day's forecast error was close to typical); a standing / sitting / lying
comparison from hand labels; a when-to-go heatmap of median count by hour and
weekday (1,930 hours, 150 days); a seasons chart of monthly median count and
empty share with unrecorded months shaded; the share of forecast hours within
N surfers (59% within 5 the night before); and count by Surfline rating at
0–3 ft tide (medians 18 / 23 / 26 for poor / poor-to-fair / fair; fair-to-good
left out at 3 hours on 2 days). The seasons chart carries its own caveat:
counts before 2026-09-21 come from the October 2025 detector, which missed more
surfers in fog, so the winter-2025 empty share may run high.

### Review round one (same day)

Joel's first read of the draft brought a second pass:

- **The daily forecast chart's layout.** An empty hour's weather marker sits on
  zero, and with the axis floor at exactly zero its bottom half was clipped
  away, so the morning markers were only partly visible. The floor now sits
  just below zero. The legend moved below the plot after the tide line kept
  running into it. The footer is cut to two left-justified lines (fit date,
  rows, date span and top predictors; the crowd-level key), still computed on
  every run; the recalibration terms and the detector's validation scores
  left it for HOW_IT_WORKS. The table lost its point-count column (the line
  already carries the median) and is now hour, range and level. `wind_dir_sin`
  had been printing raw among the top predictors and now reads "Wind
  direction". Checked with a test render whose every write was stubbed out,
  so no forecast file, README or published chart was touched.
- **Step 1 of the walk-through was wrong about the crop.** It showed the
  stored strip and called it "the whole strip the project counts", which
  implied a centre crop. The crop keeps the camera's full 1280 px width and
  cuts rows 420 to 600 of 720, removing the sky above and the near water
  below. Step 1 now shows the full frame from the saved clip with that band
  outlined.
- **One hour, five images.** The single pipeline diagram is split into one
  image per step so each step's sentence sits directly above its picture.
  The followed hour moved from 2026-10-17 11:14 to 2026-09-25 16:20: a
  high-contrast frame with three riders up, plus sitting and lying-down
  surfers, on a day whose forecast range sits off zero (10-13 to 10-20 had the
  lower edge pinned at zero all day, which the hurdle band since fixed). That
  hour was forecast at 26 (12 to 37) and counted at 36; the day's average
  miss was 3.9. Step 4's conditions got small drawn icons.
- **The poses figure's "standing" example was a paddleboarder** (largest
  standing box in the old frame, paddle in hand). It now uses a rider on a
  wave from 2025-10-15 11:50, picked by its box rather than by size.
- **Tide shown as bars.** Median count per one-foot tide bin replaces the
  scatter, whose hour-to-hour spread buried the relationship: 22, 25 and 23
  surfers in the 0-1, 1-2 and 2-3 ft bins, 3 at 4-5 ft, 0 above 5.
- **When-is-it-busy restricted to tide below 3 ft**, so a low-tide weekday
  doesn't read as a weekday pattern. At low tide between 8am and 5pm the
  typical weekend hour had 34 surfers against 22 on a weekday.
- **The weekend chart was stale.** It stopped at 10-08 and its title still
  said "n=91 days, Oct 2025 - Aug 2026". Redrawn on the full record, October
  2026 is 1.2x weekend over weekday, not the 0.81x the README quoted; the
  range across months is 1.1x (March, May 2026) to 2.4x (November 2025). The
  old analysis script's title is now computed from its data.
- **Seasons** shows month labels under both panels; **the detector chart**
  has more room between title and subtitle and says "object detector".

### Week chart: a purple outline for low tide plus decent surf (2026-10-23)

A week-chart cell already outlined in green (more than half the hour under
3 ft of tide) now gets a thin purple line just inside the green when Surfline
also rates that hour fair or better (rating 3+ of 1 Poor .. 4 Fair to good).
It is inset rather than a replacement so the tide reading is never lost. The
raw rating is now carried on each hour's forecast record; the copy the model
sees is standardized and can't be compared to a rating. In the first preview
(Oct 24 to 30), 10 of the 31 green hours also got the purple line. The
week chart's footer notes moved to one per line, left-justified, after the
new note pushed the single "|"-joined line off both edges. Step 1 of the
README walk-through now dims the area outside the counted band to 65%
brightness instead of 35%.

## 2026-10-24 — Label coverage, where the forecast misses, and sampling twice an hour

**The hand-boxed set against the live camera** (`analysis/label_coverage/`).
The six raw CVAT exports hold 172 frames and 3,426 boxes, matching `splits_v2`.
30 frames are empty; the rest have a median of 21 surfers and a maximum of 57.
As a share of frames the labeled set tracks the 2,047 quality-ok live frames
(2025-10-11 to 2026-10-23) except at 1–5 surfers: 19% of live frames, 6% of
labeled ones (10 frames). Above 30 surfers the labeled set has about twice its
live share. Both charts carry a footer with the date made and both date ranges.

**Where the forecast misses** (`analysis/forecast_miss_patterns/`), on the
2,763 scored hours from 2026-09-23 to 2026-10-23 (31 days, 8 weekend days),
scoring the model's own output (`predicted_raw`):

- Overall it runs **high**, not low: +2.3 surfers. Cut by the actual count it is
  +4 to +6 for every bin up to 20 surfers, −2.2 at 21–30, −10.8 (−29%) at
  31–40 and −20.0 (−42%) at 41+.
- Cut by the actual count, that shape is guaranteed for any forecast that is
  less than perfect (regression to the mean), so it does not by itself show a
  fault. Cut by the forecast, the bias is +1.5 to +4.6 from 1 to 20 surfers
  (what the nightly affine correction now removes), +1.0 at 21–30, and
  **−8.6 (−21%) when it forecasts 31–40** (74 hours). That top bin is the real
  under-forecast. The model never forecast above 36.5 against actual counts up
  to 64; the forecasts' standard deviation is 9.3 against 12.9 for the actual
  counts.
- By hour (lead 1): too high from 6am to noon on weekdays and weekends alike
  (+2 to +5), and too low on weekend afternoons, 2pm to 5pm (−3 to −5). Misses
  of 14+ surfers are 0–5% of hours before 11am and 9–19% from 1pm on, where the
  crowds are. Weekend points rest on about 16 hours each, so they are noisy.
- This agrees with the 2026-09-11 model-family comparison, where every
  algorithm and loss under-forecast 30+ hours by 10–13 surfers: the limit is the
  predictors, not the model family.

**Sampling twice an hour** (`analysis/count_variability/sampling_schedule/`).
Replaying schedules on the three dense hours against each hour's full mean:
one clip with three frames (production) misses by **2.89** surfers on average,
three frames spread across one clip by 2.43, two clips 30 minutes apart by
**1.54**, the same with frames spread by 1.39, and four clips 15 minutes apart
by 1.09. Same ordering on each of the three hours. The 1.5-surfer floor from
2026-10-14 measured a frame against its own clip; against the hour, the
clip-to-clip drift (5-minute clip means have a standard deviation of about
2.8 within an hour) is the larger part. Two clips an hour would cut the
measurement part of the forecast's scored error, but that noise is symmetric:
it cannot cause the under-forecast at the top. A rough variance split puts
lead-1 RMSE at 7.47 → about 6.95 from the cleaner target alone, most of it in
how the forecast is scored rather than in what it predicts.

### The forecast record is committed nightly (2026-10-24)

The nightly job had only ever run `git add README.md`, so the forecast record
never reached git on its own: `forecast_log.csv` was last committed on
2026-10-20 by hand, and every `forecast_<date>.csv` / `week_<date>.csv` from
Oct 1-2 on was untracked. Committed in one catch-up commit, and
`daily_chart.sh` now also runs `git add -- data/forecasts`. A directory
pathspec rather than a glob, so a night with nothing new can't fail the add.

One file in the catch-up changed rather than appeared: `week_2026-09-30.csv`.
The committed copy was a 14:08 run; the nightly 20:41 run replaced it that
evening, before the write-once guard existed. The nightly version is the one
that was published and is kept.

The same morning CI was fixed: it had failed on every push since 2026-10-20,
because the two forecast test files import the modelling stack and the
workflow installed only the detection packages.

## 2026-10-24 — The packed hours, local calendars, and a top-end correction

**Packed hours** (`analysis/packed_hours/`). Week-grouped out-of-fold
hindcasts for all 1,956 daylight hours (2025-10-11 to 2026-10-23) put the 317
hours with 30+ surfers at 27.3 against 39.5 actual. The missed ones are half
weekend and mostly August to October, but on the recorded conditions they look
like the well-forecast packed hours; no input separates them. Most of the
shortfall is within the day: 31% of residual variance is whole-day level, and
3.6 of the 12.2-surfer shortfall on packed hours is the day running high. The
rest is peak hours rising above the day's shape. The two worst days on record
are holidays, 2026-07-03 (Independence Day observed) and Labor Day 2026-09-07.

**Local calendar and inland heat, tested and not adopted.** Official school
calendars for Live Oak SD and Santa Cruz City Schools (2025-26 and 2026-27,
via the County Office of Education), California days off from `holidays`, and
San Jose's daily maximum from Open-Meteo. Holidays and long weekends move MAE
6.330 → 6.278 and long-weekend MAE 10.46 → 10.00, better in 17 of 29 weeks
(p = 0.18), on only 7 long-weekend days. School-out days and inland heat make
it slightly worse. None moves the packed-hour shortfall (−12.2 throughout).
School breaks outside summer are nearly absent from the record (27 weekdays),
and summer is already carried by month.

**Top-end correction** (`analysis/forecast_recalibration/test_top_end_correction.py`),
forward in time under production's guards, 2,293 rows over 23 target dates.
Against the production affine (MAE 5.605, −4.35 when it forecasts 25+): a
hinge with a second slope above 20 surfers reaches MAE 5.359 and is within
one surfer of unbiased in every forecast bin; quantile mapping reaches 5.332
and cuts the packed-hour shortfall from −15.2 to −8.8, but over-forecasts by
3.7 whenever it says 25+. Neither is significant yet (15/23 dates, p = 0.27;
13/23, p = 0.75). Isotonic and hour-of-day offsets add nothing over the hinge.
Not adopted.

**High-school dismissal and Cabrillo, tested the same day and not adopted.**
The closest high school is Cypress (1.5 km), which ends classes at 1:25 pm
(1:10 Wednesday); Harbor and Soquel (about 4 km) let out at 3:35 pm (2:10 pm
Wednesday), and Delta, on the Cabrillo campus, releases its morning group at
12:10 pm. Santa Cruz City Schools
started 2026-08-06 and Cabrillo 2026-08-24. On weekdays, excluding holidays,
the school-day crowd builds through the afternoon while summer weekdays peak
mid-morning, but month and hour already carry that, and flags for
high-school day, after-dismissal at each school and Cabrillo class day all
leave MAE slightly worse (6.330 → 6.37-6.41). Two hints worth rechecking as the record
grows: across the 2026-08-06 school start, weekday midday crowds fell (15.4 →
9.9) and 4-6pm rose (13.0 → 16.3), and in school weeks the Wednesday 3pm hour
runs 3.3 above other weekdays (p = 0.15, 14 Wednesdays), consistent with the
early release. Details in `analysis/packed_hours/packed_hours_notes.md`.

**Local events and Columbus Day, the same day.** The local papers (Lookout,
Good Times, the Sentinel) publish event listings as articles, but Visit Santa
Cruz County's site has a public events API with listings back to July 2025.
Pulled into `visit_sc_events.csv` (3,616 events), a count of one-off
festivals, special and sporting events near the coast does not track the
misses (weekend days with an event +1.5, without +2.2; p = 0.59). Contest days
at Pleasure Point itself need a County Parks permit (at most two a month), a
calendar that would have to be requested. Columbus Day (Mon 2026-10-12) does
not explain the big Saturday 2026-10-10: it is federal only, schools were in
session, and the weekend's residuals (+2.8, +1.3, +1.0) match an ordinary
weekend. That Saturday was a tide day: zero surfers through a 5.5 ft midday
high, then 38-64 on the afternoon low, which the hindcast shaped right but
sized about 12 short.

## 2026-10-25 — The model is not held back; the shape of the tide helps

The forecast swings less than the crowd (hindcast sd 9.7 against 12.8; a day's
hindcast spans 25 surfers where the counts span 35), so low-tide peaks come in
short. Two causes were tested on week-grouped folds against the production
model (MAE 6.343 on 1,982 daylight hours).

**Capacity is not the problem.** More trees (600: 6.485, p = 0.005; 1000:
6.559, p = 0.002) and a faster learning rate (6.466, p = 0.005) are
significantly worse, and deeper trees, no L2 and smaller leaves are no better.
None widens the swing (sd ratio 0.78-0.82 throughout). Weighting the busy hours
twice or switching to a squared-error loss trims the 30+ shortfall by about
one surfer (−12.0 to −11.1/−11.5) at a cost in overall MAE. The flatness is
day-to-day variation the inputs do not carry, not over-regularization.

**The tide's shape is the first feature since August to beat its placebo.**
Production gives the model `tide_ft` (Surfline's predicted height at the hour)
and three counts of daylight hours under 3.5 ft. Adding five shape columns,
all computed from the day's own tide values and so known in advance: the
slope (rising or falling), height above the day's daylight low, signed hours
from that low, how low the low gets, and the day's range. Together they
reach 6.242 (−0.10, better in 20 of 29 weeks, p = 0.15); dropping the
`good_tide_*` columns as well gives 6.233. Against eight placebos that give
each date another date's tide shape, the real columns beat all eight, by
2.8 sd. Singly each column is worth almost nothing (−0.01 to −0.03), so the
gain comes from the combination. It sharpens the low-tide hours (bias −1.4 to
−1.0) but does not widen the overall swing. An earlier test
(2026-09-23) rejected `hours_from_day_low` as part of a bundle dominated by
lunar terms; tested on its own family here, the tide shape holds up.

Not adopted yet. Analysis: `analysis/forecast_amplitude/`.

**Low tide left ahead, the same day.** Joel's idea: an hour with half an hour
of low tide left and the tide rising fast should draw fewer surfers than one
with a long, slowly dropping low still to come. `low_left` is the time from
the frame until the tide (interpolated to the minute from the day's hourly
values) next rises above a threshold or last light comes. At 3.5 ft it gives
6.224 (−0.12, 18 of 29 weeks, p = 0.12) and beats all eight date-shuffled
placebos by 4.3 sd; at 3.0 ft it is weaker (6.317, or 6.288 with the wait
until the next low added). On weekends, frames below 3 ft with 1-3.4 hours
of low tide left average 32-34 surfers against 27 with under 0.7 h left;
weekdays are flat (19-23). One column does what the five tide-shape columns
did, slightly better, and still leaves the packed hours about 12 short. Not
adopted. `analysis/forecast_amplitude/test_low_tide_window.py`.

**What explains the packed-hour gap: three candidates, the same day.** Binned by
the hindcast rather than by the outcome, the model is calibrated at the top
(says 30-40, gets 32.3; says 40+, gets 42.3), so the 12-surfer shortfall on
packed hours is mostly the model not knowing *which* hours will pack; about
1.7 of it is single-frame noise favoured by selecting on the outcome.
Conditions improving since yesterday is not a cause (rating change −0.06 MAE,
beats 6 of 8 placebos). Nearby breaks: Surfline's hourly ratings for Steamer
Lane, Pleasure Point, The Hook, Capitola and Manresa (380 days each, pulled
with the premium token at the backfill's pacing) show the reverse of
convergence: Jack's runs busier than expected when Steamer Lane is good,
which reads as a second measure of the swell. Steamer Lane's rating as an
input gives −0.12 MAE (beats all 8 placebos, −4.6 sd), and all four nearby
columns are better in 21 of 29 weeks (p = 0.035), but the packed shortfall
stays at about −12. Not adopted. Details in
`analysis/packed_hours/packed_hours_notes.md`.

**Max of three frames, and the first fair day (2026-10-26).** The three frames
per hour are 1.5 s apart in one clip, so averaging them counts a surfer hidden
by a wave in one frame as a fraction. Against 218 hand-counted frames the max
is the closest of primary, mean and max at every crowd size above 5 (−0.98
against −2.76 for the mean at 31+). Trained on the max, the forecast is a
scaled copy (correlation 0.993), closer to hand counts (MAE 6.43 against 6.69),
but the packed shortfall is −11.5 against −12.0. Separately, first fair days
after poorer days run about 1 surfer further above the forecast than a second
fair day in a row (p = 0.4-0.6, only 2 on weekends), and a flag for them adds
nothing. Neither adopted. Details in `analysis/packed_hours/packed_hours_notes.md`.

**Linear models revisited, and a GBT + Poisson GLM blend (2026-10-26).** The
September comparison gave Ridge and a Poisson GLM only the raw features. With
a tide spline and one-hot hour, hour × weekend, month and rating, the Poisson
GLM reaches 6.54 against the GBT's 6.40 on week-held-out folds, with the
smallest packed-hour shortfall of any single model (−9.6). Averaging it with
the GBT gives 6.18-6.20, better in 20-23 of 29 weeks (p = 0.012 at half and
half, p < 0.001 at 0.7 GBT). Lasso, ElasticNet and log-count regressions do
not help. Not adopted; a forward-in-time check comes first. Details in
`analysis/surf_count_model_selection/results.md`.
Forward in time, refitting weekly on earlier dates only, the blend's gain
mostly disappears: 6.87 against 6.97 at 0.7/0.3 (15/24 weeks, p = 0.19). With
60+ days of history (from 2026-07-16) it is 6.79 against 6.94, 11 of 15
weeks, p = 0.095. Not adopted.

**Swell period and the swell mix (2026-10-26).** Period is already an input,
and crowds rise with it (12 surfers at 9 s or under, 20 above 15 s); the
model takes most of that. The other swell trains, fetched for 382 days, add
little: crossing swells and short-period share do not track the misses, and
only the top train's share of the power helps (6.322 against 6.401, beats all
8 placebos, p = 0.18 by week). Packed-hour shortfall unchanged. Not adopted.
Details in `analysis/packed_hours/packed_hours_notes.md`.

## 2026-10-26 — The hour's count becomes median/max over five frames

Five frames one second apart (0.5-4.5 s) were counted for the 2,054 hours
whose clips were on disk. Against 215 hand-counted frames, the mean of three
undercounts in proportion to the crowd (−2.8 at 31+), the max of five fixes
that but over-counts near-empty water (+0.8), and the median of five below 6
with the max from 6 up is within 0.3 in every band (MAE 1.32 against 1.54).
Joel chose the hybrid. `get_cropped_frame.py` now cuts the four extra frames,
`detect_surfers.py` writes `frame_count_t05..t45` and `frame_count_hybrid` and
uses the hybrid as `surfer_count`, `build_training_features.py` prefers it as
the target, and `migrate_hybrid_counts.py` moved history onto the same scale.
The forecast trained on it reads about 6% higher; the packed-hour shortfall
moves only from −11.5 to −11.0, so this is a measurement fix, not the answer to
that gap. The cut at 6 was chosen on the frames it was scored on and should be
rechecked as hand counts come in.

## 2026-10-26 — Collecting sub-hourly frame sets

Joel asked for two more frame sets per hour, to test later whether they
improve the hourly estimate. `code/get_subhourly_frames.py` (pipeline step 2b,
after crop extraction) takes a one-minute clip 18 and 36 minutes after each
main clip, crops ten frames one every 6 s (3-57 s) into
`data/j_shore_cam/subhourly_crops/`, and deletes the clip; the uncropped frame
is never written. A minute rather than ten seconds because counts only
decorrelate over about a minute. Offsets from the main clip rather than fixed
clock minutes, because the main clips drift through the hour on a 54-minute
chain and a fixed :19 or :47 would sometimes land on top of one. Surfline
serves clips from any start time. Tested on 2026-10-25: 26 sets, 260 crops,
38 MB kept, every clip deleted, 4 min 43 s of downloading. The hourly count,
training table and forecast are unchanged.

## 2026-10-27 — What the biggest crowded-hour misses share

Joel asked for any commonalities among the worst under-forecasts on crowded
days. Week-held-out hindcasts were refreshed on the median/max counts, and the
quarter of 30+ hours with the biggest shortfall (94 hours on 44 days) was
compared with the other crowded hours on 34 traits, tested by day. No trait
survives a multiple-comparison correction. The leads are long weekends, misses
that run over consecutive days, Fridays and Mondays, the day's peak hour and
late morning. The misses do not differ in rating, swell, wind, temperature,
nearby spots' ratings, events or frame spread. The logged forecasts point the
same way: their worst misses fall on the Indigenous Peoples' Day weekend and
the two Santa Cruz City Schools non-student days in October. Details are in
`analysis/packed_hours/packed_hours_notes.md`. Nothing in production changed.

Joel then asked to test the three leads. Day of week and local no-school
days add nothing. A wider holiday list, adding Indigenous Peoples' Day, is
the only one to reach p < 0.05 (MAE 6.737 to 6.662, 19 of 30 weeks better,
p = 0.026). That rests on two counted Mondays, and the day was picked after
seeing the misses, so it stays a lead; production is unchanged.

## 2026-10-27 — The crowd arrives a little later when the water runs high

Joel saw the crowd ramping up after the tide drops below 3 ft later than
forecast this fall, and asked whether the Kelvin wave is behind it and whether
the peak is higher. Across 72 days on which the tide table falls below 3 ft
with at least 4 h of daylight left, the crowd's count-weighted centre comes
about 19 min later per foot of water above the table (p = 0.006, controlling
for the time of day, weekend and the length of the low tide). That is about a
third of the delay in the real water itself, so people land between the tide
table and the actual water. The logged forecasts show it too: the actual
centre is 14 min after the forecast's (p = 0.0002). A higher peak is not shown
(p = 0.15), and a shorter real low-tide window does not raise it. Details:
`analysis/tide_ramp/tide_ramp_notes.md`. Production is unchanged.

## 2026-10-27 — Sub-hourly counts in the evening email

Joel asked for the evening forecast-vs-actual email to include the new
sub-hourly sets. A new step 4b, `code/detect_subhourly.py`, runs the
production detector over each set's ten crops and writes
`data/predictions/subhourly_counts.csv`. The set's count is the median of its
ten frames. On the first five days (2026-10-22 to 10-26, 124 sets) that sat
1.5% below the hourly counts on either side (interpolated, 15+ surfers), while
the max of the ten ran 8% high, so the hourly count's median/max rule was not
reused. The email chart shows the sets as small hollow points between the
hourly counts, and its table gains a "Between hours" column. The accuracy
headline, the forecast and its training still use only the hourly counts.
Counting adds about 35 s a night (130 sets took 2 min 50 s).

## 2026-10-28 — Between-hours sets counted with the hourly rule

Joel switched the between-hours set count from the median of its ten frames
to the hourly count's rule: the median below 6, the max from 6 up. His reading
from the cam: on a good day (fair, 2+ ft) surfers who catch a set wave ride
out of frame to the bottom left, behind the cliff, and most return 1–7 minutes
later, while wider waves hide others still in frame. So a count taken while a
set is breaking runs low, and the max over the clip is closer to the lineup.
`code/detect_subhourly.py` now writes `set_count` with
`detect_surfers.hybrid_count`, and the 179 rows already in
`subhourly_counts.csv` were recomputed from their frame counts (78 changed;
backup kept as `subhourly_counts.csv.bak-2026-10-28`). On 10/28 the change
added 1.5–4 surfers to sets of 6+, for example 40 → 43 at 4:20 pm and 55 → 59
at 5:14 pm.

The email chart now draws the between-hours sets as filled diamonds and runs
the actual line through every point in time order, hourly and between-hours
alike. The trade-off stands: a max over ten frames runs higher than a max over
five (8% above the interpolated hourly counts on the first five days), and
neither is checked against hand counts. The forecast, its training and the
accuracy numbers still use only the hourly counts.


## 2026-10-30 — The tide residual, retested two weeks later: still left out

Joel asked whether to put the non-tidal residual into the model anyway, since
the Kelvin wave looks to matter more as the fall goes on. The 2026-10-15 test
(`analysis/forecast_tide_residual/test_tide_residual.py`) was rerun after
refreshing `tide_residual.csv`: 2,117 rows / 159 days (was 1,927 / 145),
16 rolling origins, residual mean +0.499 ft, range −0.49 to +1.42.

| arm | MAE | vs base | p | better | placebo seeds as good or better |
|---|---:|---:|---:|---:|---:|
| `base` | 7.032 | — | — | — | — |
| `corrected` (tide_ft + residual) | 7.224 | +0.192 | 0.325 | 5/16 | — |
| `both` (residual as its own column) | 7.133 | +0.101 | 0.322 | 6/16 | 8/8 |
| `dev_only` (detrended residual added) | 7.050 | +0.018 | 0.726 | 6/16 | 2/8 |

Shuffled-residual placebo: mean +0.031, sd 0.029.

The extra two weeks moved the raw column the wrong way: `both` went from
+0.033 to +0.101, now worse than every one of the eight placebo columns.
A likely reading is that a raw residual acts as a "this autumn" marker. It
ran about 1 ft in October 2026 against 0.24 ft in October 2025, and the
model has month (`month_sin`/`month_cos`) but no year term. The detrended
form strips that trend and costs about nothing, but it gains nothing either.
`corrected` still beats both of its controls (scrambled 0/8, date-shifted
1/8 seeds as good), so the residual carries a little real signal about these
hours, but not enough to pay for itself.

Nothing adopted. If the residual goes in later, `residual_dev_ft` is the form
that does no harm, and serving it needs a nightly fetch plus the last observed
value carried forward, since NOAA publishes no residual forecast.

## 2026-10-30 — A year term changes nothing yet, because month already is one

Joel asked whether year could be a predictor. Tested on the same 16 rolling
origins (2,117 rows / 159 days: 45 in 2025, 114 in 2026), with eight random
day-level 0/1 columns as the placebo.

| arm | MAE | vs base | p | better |
|---|---:|---:|---:|---:|
| `base` | 7.032 | — | — | — |
| `year` (2025/2026) | 7.030 | −0.002 | 0.333 | 1/16 |
| `trend` (days since first row) | 7.080 | +0.048 | 0.776 | 7/16 |

Placebo: mean +0.043, sd 0.028. The trend sits inside it.

The year result is not a small effect but no effect: in 15 of 16 windows the
forecasts with and without `year` are identical to three decimals, because the
trees never split on it. 2025 is only Oct–Dec and 2026 only Mar–Oct, so until
October 2026 arrived, year was a function of month and added nothing. The one
window that changed (test block from 10-16) is the first where October exists
in both years; there it moved predictions by up to 5.3 surfers and the mean by
−0.07.

So year only starts to carry information now, and its first real use is
forecasting Nov–Dec 2026, where every same-month training row is from 2025.
That is the case to watch: a year split can either correct last year's level
or wall off the only Nov–Dec rows. It cannot be scored until Nov–Dec 2026 data
exists. Nothing adopted; rerun `analysis/forecast_year_term/test_year_term.py`
(local) once there are a few weeks of November.

## 2026-10-30 — The detrended tide residual goes into the forecast

Joel decided to add the tide residual despite the backtest, to see how it
behaves through the fall and winter Kelvin-wave pulses, with a recheck in a
couple of months against the numbers below.

**The form that can be served.** The earlier arms used each hour's own
residual, which the nightly forecast cannot know: NOAA publishes no residual
forecast. The added feature is `tide_resid_dev_prior_ft`, the mean detrended
residual (`residual_dev_ft`, residual minus its trailing 30-day mean) over the
latest observed day before the day being forecast, needing 12+ hours of data.
The evening run therefore gives tomorrow today's mean and carries it forward
to days 2–7, and training uses the same rule (`prior_dev_mean` in
`code/backfill_tide_residual.py`).

**Baseline for the recheck** (2,117 rows / 159 days, 16 rolling origins,
5-day test blocks, `analysis/forecast_tide_residual/test_tide_residual.py`):

| arm | MAE | vs base | p | better | placebo seeds as good or better |
|---|---:|---:|---:|---:|---:|
| `base` | 7.032 | — | — | — | — |
| `dev_prior` (added) | 7.220 | +0.188 | 0.517 | 9/16 | 8/8 |
| `dev_only` (same hour, not servable) | 7.050 | +0.018 | 0.726 | 6/16 | 2/8 |
| `both` (raw residual column) | 7.133 | +0.101 | 0.322 | 6/16 | 8/8 |
| `corrected` (tide_ft + residual) | 7.224 | +0.192 | 0.325 | 5/16 | — |

Placebo (shuffled residual column, 8 seeds): mean +0.031, sd 0.029.

**The loss is one window** (`analysis/forecast_tide_residual/residual_windows.py`).
In 2026-10-09 to 10-13, the peak of the October pulse, the feature ran 0.44–0.59
ft, at or past the highest value in training (0.49 ft). The residual model
roughly halved that window's afternoon forecasts (mean 8.2 against 14.6 without
it, actual 17.5), lifting its MAE from 6.50 to 10.80 (+4.30). On 10-10 at
4:38 pm it predicted 16.8 for an actual 65. Leaving that window out, the
other 15 average −0.086 (better in 9 of 15). So the feature mildly helps in
ordinary weeks and failed badly the first time a pulse went beyond what it had
seen; the trees learned "high residual means quiet" from a handful of earlier
days. Watch the next strong pulse for the same pattern.

Wired in: a nightly fetch step (6b) in `local_pipeline.sh` before the training
table is rebuilt; `build_training_features.py` writes the column;
`fit_surfer_count_model.load_and_prepare` adds it to the numeric features;
`predict_surf_count.add_tide_residual_feature` serves it for every forecast
hour, used by `plot_daily_prediction.py`.

## 2026-10-30 — A forecast with its conditions missing is now held back

The 2026-10-30 evening run hit two failures at once. The Surfline access token
had expired (401 on every clip request, so no clips for the day), and
Cloudflare's bot check returned 403 on 6 of the 8 forecast endpoints through
all their retries. The forecast step still ran, and it recorded and published
tomorrow's forecast with tide, rating, surf, swell and wind all blank (13
missing predictors per hour). Because forecast records are never overwritten,
that bad record would also have blocked the corrected one. After a new token
and a rerun (the block had lifted), the bad record was moved aside by hand and
the forecast remade.

Two changes so it cannot recur:

- `plot_daily_prediction.check_forecast_sources` exits with code 4 before
  anything is saved or published when `tides` is missing or more than 2 of the
  8 endpoints are. One or two non-tide gaps are allowed with a warning.
  `daily_chart.sh` treats exit 4 like a network failure and retries at 5, 15
  and 30 minutes. If every attempt fails, the step fails and the failure email
  goes out, and no record is written, so a rerun can still produce one.
- The forecast response cache is written and reused only when all 8 endpoints
  returned data. It used to be kept if any one did, so the run's later calls
  reused the 6-of-8-empty responses instead of asking again.

## 2026-10-31 — Three-look hour count: 37% higher, not yet testable as a target

Joel proposed a new hour count: reduce each count set (the hourly clip and the
two between-hours sets at +18 and +36 min) by the hourly rule (median below 6,
max from 6), then take the max of the three. Sub-hourly sets exist only from
2026-10-22, so 108 hours over 9 days have all three
(`analysis/hour_max_view/test_three_look_target.py`, local).

| current count | hours | current mean | three-look mean | raised | uplift |
|---|---:|---:|---:|---:|---:|
| 0 | 44 | 0.00 | 0.43 | 25% | +0.43 |
| 1–5 | 19 | 2.11 | 5.89 | 53% | +3.79 |
| 6–14 | 10 | 8.60 | 15.10 | 80% | +6.50 |
| 15–29 | 16 | 21.12 | 29.62 | 69% | +8.50 |
| 30+ | 19 | 40.74 | 49.42 | 68% | +8.68 |

Overall 11.46 → 15.69 (×1.37), raised in 49% of hours.

Leave-one-day-out over the 9 days, scored against the three-look count: the
current model 7.18 MAE, the current model times a fitted ratio 6.47, a model
trained on the three-look target 6.46 (better on 6 of 9 days). The retrained
model is no better than a flat scale factor, so on this data the change is a
level shift, not new shape. This test also cannot say which count is closer
to the real number of surfers, because each arm is scored against the count it
was built toward. A max of three noisy looks runs high even when the crowd is
steady, and a quarter of empty hours gain a surfer, so part of the uplift is
noise or false positives. Settling it needs hand counts over whole hours, and
more than 9 days of between-hours sets for a forecast test.

## 2026-11-01 — The evening email shows one three-look count per hour

Following the 2026-10-31 measurement, Joel switched the forecast-vs-actual
email to one point per hour. Each of the hour's three looks (the hourly clip
and the between-hours sets at +18 and +36 min) is already reduced by the
hourly rule; the hour is then their max when most looks are 6 or more.
Otherwise it is the median of every frame count in the three clips, 27 for a
full hour (the hourly clip's 7 frames from 0.5 to 4.5 s plus 10 + 10), which
Joel preferred to a median of three medians (`email_daily_report.hour_counts`).
An hour with only two looks takes the max only if both are 6+. Over 2026-10-22
to 10-31 the pooled median changed 3 of 69 quiet hours by one surfer against
the median of the looks. The chart draws
one point per hour at the hourly clip's time (the between-hours diamonds are
gone), the table's "Counted" column holds the combined count with the three
looks listed beside it, and the email's average miss, bias and in-range count
use it. On 2026-10-31 it changed 7:56 am from 15 to 26 and 5:50 pm from 11 to
14, and the day scored 5.2 average miss, bias −4.2, 10 of 12 in range.

Unchanged: the forecast's training target, `forecast_log.csv` and the README's
accuracy numbers, which all still score the hourly clip alone.

## 2026-11-01 — Correcting the tide only during the Kelvin wave: slightly better, too few windows to tell

Joel asked whether correcting `tide_ft` with the residual only in October,
rather than everywhere, would help. `analysis/forecast_tide_residual/test_october_tide.py`,
same 16 rolling origins; the base now includes `tide_resid_dev_prior_ft`.

| arm | rows changed | MAE | vs base | p | Oct-2026 windows (4) |
|---|---:|---:|---:|---:|---|
| `base` | — | 7.215 | — | — | 6.489 |
| Oct 2026, hourly residual (not servable) | 403 | 7.149 | −0.066 | 0.66 | −0.265, better 2/4 |
| Oct 2026, prior-day mean (servable) | 403 | 7.177 | −0.038 | 0.80 | −0.152, better 2/4 |
| Oct 2025 + 2026, prior-day mean | 614 | 7.114 | −0.101 | 0.55 | −0.471, better 2/4 |
| prior-day mean residual > 0.75 ft | 403 (30 days) | 7.177 | −0.038 | 0.80 | −0.152, better 2/4 |

The 0.75 ft gate picked exactly the October 2026 days, so it matches the
servable October arm. The 12 windows before October are untouched by
construction, so all the signal sits in 4 windows, 2 better and 2 worse.
Every arm leans the right way, unlike the whole-record correction (+0.19),
but nothing here separates from noise. Not adopted; the gated rule is the
version to retest once a second pulse is in the record.

## 2026-11-01 — Kelvin-wave tide correction adopted behind a 0.75 ft gate

Joel adopted the gated correction from the test above, for a recheck at the
start of December. When the previous observed day's mean raw residual at
Monterey exceeds 0.75 ft (`backfill_tide_residual.TIDE_CORRECTION_GATE_FT`),
the model's `tide_ft` input is the harmonic tide plus that mean; otherwise it
is unchanged. The value is a training-table column, `tide_correction_ft`
(`tide_correction`, same prior-day rule as the residual feature), added to
`tide_ft` in `fit_surfer_count_model.load_and_prepare` and in
`predict_surf_count.build_feature_row`. It changed 415 training rows on 31
days, 2026-10-01 to 10-31, by +1.06 ft on average. Charts, forecast records
and the `good_tide_*` features keep the harmonic tide.

Backtest baseline for the recheck (from the entry above): −0.038 MAE overall
(p 0.80), −0.152 on the four October 2026 windows (better 2 of 4).

The effect while it is on is large. For 2026-11-02, with +1.44 ft added, the
mean-model forecast from 7 am to 6 pm was 0.3, 0.6, 2.1, 11.8, 16.4, 8.4, 1.9,
1.0, 0.4, 0.3, 0.3, 0.6 against 1.4, 4.0, 9.9, 18.6, 24.9, 13.5, 10.3, 5.3,
3.7, 2.0, 2.1, 1.8 without it. If the behavioural explanation from 2026-10-15
holds (surfers follow the Surfline tide chart), these days will under-forecast,
and the December check should compare the gated days against the forecast
without the correction.

## 2026-11-02 — Week chart marks Kelvin-wave low tide in yellow; model cache now checks its data

**Yellow outline.** On the week chart, an hour that stays under 3 ft for most
of the hour even with the running Kelvin-wave pulse added (Surfline tide plus
`tide_correction_ft`) is outlined in yellow instead of green. Green keeps its
meaning, Surfline's tide mostly under 3 ft, so while a pulse is on green now
means "low on the chart, but the real water is higher". A cell carries one
outline, never both. The pulse term is the model's own gated correction, so
yellow appears only while the 0.75 ft gate is on; with no pulse the chart is
as before. The purple inner outline still marks any outlined hour that
Surfline rates fair or better. The legend gained a yellow entry and moved to
two rows. In the first preview (Tue 3 to Mon 9 Nov, +1.44 ft carried forward),
26 of 42 outlined hours were yellow.

**Cache defect.** The forecast's model cache was reused while the row count and
feature columns were unchanged. The tide correction rewrote October's `tide_ft`
without changing either, so the 2026-11-01 evening run served models fitted
before the correction while adding +1.44 ft to the forecast rows: the
forecast for 2026-11-02 mixed an uncorrected fit with corrected inputs. The
cache now stores a hash of the training rows it was fitted on
(`training_fingerprint`) and refits when they change. Treat the 11-02 forecast
as unrepresentative of the correction in the December check.

## 2026-11-02 — The 11-02 forecast redone without the cache defect

At Joel's request the day-ahead forecast for 2026-11-02 was remade as of the
evening of 11-01 and replaced `data/forecasts/forecast_2026-11-02.csv`; its
`forecast_made_at` (2026-11-02T08:55) records when the redo ran. Nothing from
11-02 went in. The training table was unchanged since 20:58 on 11-01 (2,130
usable rows), the model was the corrected-data fit, and the inputs were the
predictor values recorded in last night's `week_2026-11-01.csv` with the
standardization undone, the harmonic tide as recorded, and last night's
+1.381 ft correction (the residual has since been revised to +1.444 ft and
was not used). Wind and swell direction were not recorded, so they came from
the morning's Surfline fetch, the one input newer than the original.

The midday hours came back several surfers higher: 9 am 0.7 → 7.2, 10 am
2.4 → 9.1, 12 pm 4.7 → 9.8, 1 pm 1.8 → 7.4; early morning and afternoon stay
at 0. The original is not kept in the repo; `week_2026-11-01.csv` still holds
the week chart's version of 11-02 as published. Joel judged the redo fit for
the December tide-correction review.

## 2026-11-02 — Forecast records now save every raw input

Rebuilding the 11-02 forecast showed the records were incomplete: the week
record kept only the 21 numeric model inputs, standardized (`pred_*`), and the
day record none. Wind and swell direction, which the model takes as sin/cos
pairs, the raw Surfline weather condition and the tide correction were never
written. Both records (`forecast_<date>.csv` and `week_<date>.csv`) now carry
a `raw_<name>` column for every input the hour was built from, unscaled and
as received, so a forecast can be rebuilt exactly.

## 2026-11-02 — The Kelvin-wave tide correction moves to shadow after its first day

The 2026-11-02 forecast (the redone one) badly under-forecast a fair, 3–5 ft
morning: 26–35 surfers from 9:35 to 12:17 against forecasts of 7–10. Rerun
on the same inputs and training rows through 11-01, with and without the
0.75 ft tide correction:

| | average miss | bias |
|---|---:|---:|
| with the correction (published) | 11.5 | −11.5 |
| without | 5.9 | −2.1 |

Surfline's chart had the morning low under 3 ft; the correction added
+1.38 ft, so the model saw 4.1–4.6 ft and called a high-tide day. The crowd
followed the chart, as the 2026-10-15 test suggested. Joel chose shadow mode:
`load_and_prepare` and `build_feature_row` apply the correction only when
asked (`tide_correction=True`), the published forecast uses the harmonic tide,
and while the gate is on each run fits a median on the corrected matrix and
records it as `shadow_tide_corr_predicted` / `_raw` (with `tide_correction_ft`)
in both forecast records, for the December review. Tests: the parity test runs
both ways; the record tests cover the shadow columns.

**Joel's read of the day, from watching the video.** It broke even above
Surfline's 3 ft tide, which he puts down to bigger surf and energy than the
week before, and the weekend was low energy at high tide, so people likely
held out for a better day. The numbers agree on the first part: nearshore
energy 639 kJ against 117–281 the previous seven days, offshore 2,273 against
414–806, swell period 17.3 s (the week's longest) and surf to 4.2 ft against
2–3. That size is rare in the training record: nearshore energy at or above
639 kJ on 3 days (1% of rows) and surf of 4.2 ft or more on 2. On the weekend,
Saturday's lowest daylight tide was 3.4 ft and peaks were 29 and 20, low for a
weekend. Both ideas are logged for testing: a good-tide threshold that rises
with swell energy, and a "pent-up demand" feature for days after a run of poor
sessions.

Also found: 2026-11-01's predictor rows have tide and surf blank (another
partial Cloudflare block), so that day drops out of training until backfilled.

**11-02 forecast record redone again, uncorrected (Joel, same evening).** The
record behind the evening email was the first redo, which still carried the
correction. It was remade as of the evening of 11-01, published without the
correction: training rows limited to the 2,130 the 11-01 run had (dates
through 10-30), inputs unscaled from `week_2026-11-01.csv` with that run's
(corrected) scaling, wind and swell direction from the 11-02 Surfline rows,
and the corrected median in the shadow columns. Day score against the
three-look counts: average miss 6.7, bias −5.4, 7 of 12 hours in range (the
first redo, corrected, scored about 11). Its `forecast_made_at` is
2026-11-02T22:38, after the day, so `forecast_log.csv` gives it lead 0; leave
it out of lead-time analyses.

While doing it, the shadow median turned out to be clamped into the published
(uncorrected) band by the point recalibration, which pulled corrected zeros up
to the band's lower edge (2–5 pm on 11-02) and would have flattered the
correction in December. The shadow is now recalibrated without the band
clamp, only kept at 0 or above; `tests/test_forecast_records.py` guards it.

**11-03 forecast record redone uncorrected; 11-01 predictors backfilled.** The
11-03 record from the 11-02 evening run carried the correction; it was remade
before the day from the same training table (unchanged since the run) and the
raw inputs recorded in `week_2026-11-02.csv` (the first run to save them), with
the corrected median in the shadow columns. Published midday forecasts rose
by 2–9 surfers. `week_2026-11-02.csv` and the published charts keep the run's
original version. 2026-11-01's predictor rows, blank for tide and surf after a
partial Cloudflare block, were backfilled with `backfill_historical_predictors.py
--refetch-incomplete` (13 rows replaced), so the day rejoins training on the
next run.

## 2026-11-02 — Every Surfline request is logged, to trace the Cloudflare blocks

Cloudflare refusals ("403 (bot check)") per night, from the pipeline logs:
one or two a month through October (11 on 2026-09-26), then 29 on 10-30, 40 on
10-31 and 19 on 11-01, and none on 11-02. The heavy nights came right after
the between-hours clips (2026-10-26) added about 26 clip downloads a night, and
overlapped the expired-token night (10-30), but the logs only ever recorded
failures, so neither could be confirmed. Joel asked to hear about every block
and to find and remove the trigger.

`code/surfline_request_log.py` now writes one row per Surfline request to
`data/logs/surfline_requests.csv` (gitignored): time, script, kind (forecast,
clip_json, clip_mp4, forecast_historical), endpoint (host and path only; the
clip API's query carries the token and is never written), status,
Cloudflare's `cf-mitigated` and `cf-ray` headers, elapsed time and retry
number. It is called from `get_surf_predictors.fetch` (forecasts and
first/last light), `get_clips.download_clip` (both clip steps) and
`backfill_historical_predictors.py`. Logging failures are swallowed. The
evening email adds a red note when the night's log has any 403s, with counts by
kind and script and the time span. Tests: `tests/test_surfline_request_log.py`
(the token never reaches the log, header capture, the email note).

Next block: line it up against the request sequence that night, by step and
rate, before changing anything.

## 2026-11-03 — Tide at the clip's minute is worse; the crowd lags the tide by about half an hour

Every row takes Surfline's tide for the start of the clip's hour (a 7:56
clip gets 7:00's tide). Tested whether the tide at the clip's actual minute
does better (`analysis/forecast_tide_minute/test_tide_minute.py`, local):
Surfline's hourly value shifted by how much NOAA's harmonic curve (Monterey,
cubic spline, read 6 minutes later for Santa Cruz) moves between the start of
the hour and the target time. 2,142 rows / 161 days, 16 rolling origins;
clips sit a median 29 minutes past the hour, and the shift to the clip minute
averages 0.27 ft (95th percentile 0.81, max 1.56).

| tide taken at | MAE | vs base | p | better |
|---|---:|---:|---:|---:|
| start of the hour (production) | 6.924 | — | — | — |
| 30 min before the clip | 6.828 | −0.096 | 0.28 | 11/16 |
| the clip's minute | 7.054 | +0.130 | 0.29 | 4/16 |
| clip minute in training, start of hour in the forecast | 6.967 | +0.043 | 0.64 | 8/16 |
| nearest hour | 7.308 | +0.384 | 0.038 | 3/16 |
| 60 min before | 7.353 | +0.429 | 0.005 | 3/16 |
| 90 min before | 7.985 | +1.061 | <0.001 | 0/16 |

Placebo (the clip-minute shifts on the wrong rows): mean +0.625, sd 0.121.

Later readings do worse and the best fit is about 30 minutes before the clip,
so the count tracks the tide with a lag of roughly half an hour: the crowd at
a clip is made of people who chose to paddle out earlier. With clips a median
29 minutes past the hour, "30 minutes before" lands near the start of the
hour, which is what production already uses, and is also exactly what the
on-the-hour forecast serves. The 30-minute arm's −0.096 is not significant.
Nothing changed; the item is off the December list.

## 2026-11-03 — A rainy morning passes the gate; sectioned blur shows it, the absolute threshold does not

Rain on the lens blurred the cam from about 8:30 am. Seven clips between 8:23
and 10:29 were downloaded to a scratch folder (not the pipeline's, so the
night's schedule was untouched) and run through the gate: six passed, and the
one failure, 9:08, was for darkness (brightness 70.1 under heavy overcast, the
B04 pattern), not blur. Blur scores fell from about 400 at 8:23 to about 95 by
10:00, still about seven times the 12.7 fog threshold: rain leaves wave lips
and drop outlines where fog removes detail everywhere.

Joel asked for the blur test on equal sections. On 4 and 8 sections, no
section fails the absolute threshold either (lowest 19). Against the same
section of clear 2026-11-02 frames, the rain is clear: from 9:26 on, 6 to 8
of 8 sections fall below 25% of clear-day sharpness. It misses the local
damage at 8:50 (a raindrop and glare) and 9:08, and flags 8:23's far right,
where the clear-day reference was full of sun glint, so the reference depends
on the day. Logged as a candidate rain check, not adopted.

The day's hourly frames from 8:30 to 10:45 are held out of training until
Joel reviews them (`excluded_frames.csv`, reason `rain_pending_review`),
under both possible clip schedules for the day (8:41/9:35/10:29 or
8:50/9:44/10:38, depending on the first-light time Surfline returns). The
exclusion keeps them out of `training_features.csv` only; the night's chart,
email and forecast log still show their counts.

**Hold-outs withdrawn; the email lists gate rejections instead (same day).**
Joel preferred fixing the gate to excluding frames in advance, so the six
`rain_pending_review` rows were removed, and asked for the evening email to
name every frame the gate rejected, with the reason, so he can find them for
review. `email_daily_report.rejected_frames` lists the day's hourly frames
with `quality_ok` false (file under `data/j_shore_cam/surf_crops/`) and any
rejected between-hours set (its middle frame, `sub<date>_<HH-MM>_f05.jpg`, the
one the gate judges), in both the text and HTML parts. Test in
`tests/test_count_rules.py`. Gate work for rain is under way in
`analysis/rain_gate/`.

## 2026-11-03 — Toward a rain gate: what separates rain from fog, and a labelled review set

Exploration in `analysis/rain_gate/` (local), on all 2,402 hourly frames with
8 sections each (sharpness, and motion between the 1.5 s side frames):

- **Sections against a clear day** depend on the day: surf size and glint move
  sharpness more than rain does. Against an all-days reference the 11-03 rain
  frames barely stand out (0–3 of 8 sections under 25%); against the big-surf
  11-02 they looked bad.
- **Motion** (adherent drops suppress temporal change, You et al. 2013/2016)
  barely moved: rain streaks and moving drops add motion of their own.
- **Fixed edges** (the fence post and the bottom-right bushes, the only edges
  that are strong in most clear frames; the "expected edges" idea of
  US10388008) do work as a lens-clarity check: 96–100% of fog-rejected frames
  score under 0.3 of the hour's clear median, and three of the six rainy frames
  Joel would reject (8:50, 10:02, 10:29) score under 0.35. But they also flag
  countable fog, which the 2026-09-21 fog detector exists to keep, and the post
  is not where the mask expects in 2025 and March 2026 frames (framing changed),
  so it reads as blurred there.

No single measure separates rain damage from countable fog; the difference is
spatial (fog fades the frame evenly and with distance, rain leaves local blobs,
smears and glare). Next: Joel labels a 60-frame review set
(`data/reviews/rain_gate_review/rain_gate_review.csv`: y usable, n reject,
p partial; 25 rain-coded, 12 fog, 12 clean, 4 glare, 7 from the 11-03 morning,
shuffled, groups kept apart in `analysis/rain_gate/review_key.csv`), with the
11-03 pipeline frames added once the night's run cuts them, and a rule is
fitted on the labels before anything changes in the gate.

## 2026-11-03 — How Surfline ranks swells, and why the swell details do not help the forecast

**Surfline's "primary" swell is ranked by impact.** Joel noticed Thursday's
(11-05) secondary swell in the app was bigger than the primary. Against a
fresh pull of the swells endpoint, the app's 3-hour table ranks by `impact`
(how much of a train reaches the spot): at 6 am a 2.8 ft 13 s SSW (impact
0.462) over a 6.9 ft 12 s WNW (0.383), at 9 am the 6.3 ft WNW (0.284) over a
2.0 ft SSW (0.272). Height and power both put WNW first at 6 am, so neither is
the rule. Production's `primary_swell()` ranks by power, and agrees with the
top-by-impact train in 66% of training rows; near-ties flip the primary
between very different trains (a 0.012 impact gap swaps 6.3 ft and 2 ft).

**11-02 vs 11-03.** Joel saw 11-02 look better and bigger than 11-03, which
Surfline forecast bigger (4–6 ft vs 3–4). The swell trains show why: 11-02's
WNW ran at 19–20 s and its SSW at 16–17 s, with 2–6 mph wind and its wind
waves from 306° (impact 0.07); 11-03 had 15–16 s swells, 9–12 mph wind and a
3 ft 4 s wind swell from 206°, in Jack's window (impact 0.15–0.19). Surf guides
put Pleasure Point's best swell at S-SSW groundswell with NW-NNW offshore wind
(surf-forecast.com, surfnerd.com).

**Test.** Every train for the record was backfilled
(`analysis/swell_trains/backfill_swell_trains.py`, 56 requests, all 200, into
`data/predictor_vars/swell_trains.csv`, gitignored), and
`analysis/swell_trains/test_swell_features.py` (local) added the top two trains
by impact (height, period, direction, impact), an impact-weighted period and
short-period chop (trains of 8 s or less):

| arm | MAE | vs base | p | better |
|---|---:|---:|---:|---:|
| base | 6.924 | — | — | — |
| add all | 7.065 | +0.141 | 0.131 | 6/16 |
| swap for primary swell | 7.048 | +0.124 | 0.343 | 8/16 |
| weighted period only | 7.014 | +0.090 | 0.150 | 7/16 |
| chop only | 6.930 | +0.006 | 0.935 | 10/16 |

Shuffled-block placebo: mean +0.005, sd 0.045, so the real features do worse
than random columns. The model already has Surfline's own summaries (surf
height, rating, nearshore energy), which fold in impact, period and wind, and
the details mostly duplicate them at 161 days. Consistent with the tide
result: crowds follow what the app shows, not the physics underneath. Nothing
adopted; retest once a winter of big WNW swells is in the record.

## 2026-11-04 — Why the 11-03 forecast missed a stormy day, and why constraints cannot fix it

The 11-03 forecast (the uncorrected redo) ran +10.4 per hour over the
three-look counts: 0–5 surfers from 9:44 on against 16–22 forecast. The
evening-before inputs said FAIR all day, 4–5 ft, 2–7 mph wind until 1 pm, with
showers; the day turned POOR_TO_FAIR by 9:44 and POOR by 12:26, with 9–17 mph
wind, rain and a 4 s local wind swell on top of a mixed SSW/WNW swell.

**The model ignores the conditions.** Refitted on rows through 11-02, its 1 pm
median was 22.9 for POOR or FAIR_TO_GOOD, 3 or 20 mph wind, clear or rain, and
3.9 with the tide at 4.5 ft instead of 2.2; rerunning the day on the
conditions that happened left every hour within about 1 surfer. The training
record has 45 POOR hours, 15 rain hours and no hour at 15 mph wind or more;
strong mixed swell with wind of 9 mph or more occurs on 2 days (10-20 and
11-03), and POOR with surf of 4 ft or more only on 11-03.

**Monotonic constraints** (`analysis/forecast_conditions/test_monotonic.py`,
local; rating up, wind speed, gust and rain down) changed nothing: 16 origins
+0.018 MAE (p 0.74), rating only +0.000, wind and rain only +0.023, and 11-03
still about +11 per hour in every arm. A constraint only stops a wrong
direction; it cannot create an effect the data barely shows.

**The live record does not support a general bad-conditions cut.** Scored
day-ahead hours, 8 am–4 pm, actual over forecast: all 0.95 (365 hours / 41
days), POOR 0.75 (12 / 3), wind ≥ 10 mph 1.07 (28 / 11, windy hours are often
good afternoons), rain 0.35 (7 / 3), and POOR-or-rain-or-wind before 11-03
1.15 (30 / 12, under-forecast). Only rain shows a clear effect, on too few
hours to fit. 11-03's empty lineup looks like the combination. Nothing
changed; a rain correction goes on the December list for when winter adds
rain hours.

## 2026-11-08 — Email chart: the tide line spans the forecast hours

Joel noticed the email chart's tide line stopped short of the forecast on
both ends. It was drawn from the training table, which only has counted hours
(7 am to 4 pm), while the forecast runs first light to last light (6 am to
5 pm). `email_daily_report.tide_by_hour` now reads the hourly Surfline tide
from the day's forecast record, falling back to the training table when there
is none; both hold the same harmonic tide. Test in `tests/test_count_rules.py`.
He also asked why 11-07 and 11-08 looked the same: the emails reported
different days, but both were weekend days with a high morning and low
afternoon tide about 50 minutes apart, forecast near 0 until 11 am and about
35 after, counted 45–63 in the afternoon; the shared under-forecast at the top
is the known top-end shortfall (December pre-set look).

## 2026-11-09 — `data/cvat_out_coco/` becomes `data/cvat/`, with one naming scheme

Joel asked for a shorter folder name (COCO 1.0 is now the only format, so it
need not be in the name) and consistent names inside it:
`<topic>_<NN>_<ai|hu>_<boxed|labeled|both>`, where `ai` is detector
pre-labels and `hu` is human work, and `boxed` / `labeled` / `both` say
whether boxes, poses or both were done. Images staged for upload are
`<topic>_<NN>_images`. A zip and a folder holding the same thing share a name.
The folder was moved with `git mv` (the tracked `splits/` and `splits_tiled/`
keep their history). Entries above this one use the old names.

| old | new |
|---|---|
| `posture_57/`, `posture_export_57_coco.zip` | `original_00_hu_both/`, `.zip` |
| `reimport_existing_57/`, `.zip` | `original_00_hu_boxed/`, `.zip` (no poses) |
| `batch01_73/`, `labeling_batch_01_coco.zip` | `general_01_hu_both/`, `.zip` |
| `labeling_batch_01/`, `_images.zip` | `general_01_images/`, `.zip` |
| `winter_7/`, `winter_batch_annot_w_posture.zip` | `winter_02_hu_both/`, `.zip` |
| `labeling_batch_02_winter/`, `_images.zip` | `winter_02_images/`, `.zip` |
| `glare_12/` | `glare_03_hu_both/` (prefixes stripped; what training uses) |
| `glare_batch_annot_w_post.zip` | `glare_03_hu_both_raw.zip` (the raw export, 12 images / 66 boxes vs the folder's 11 / 30) |
| `glare_more_5/`, `more-glare-annot-w-poses.zip` | `glare_03b_hu_both/`, `.zip` |
| `labeling_batch_03_glare/`, `_images.zip` | `glare_03_images/`, `.zip` |
| `fog_19/`, `fog-annot-w-poses.zip` | `fog_04_hu_both/`, `.zip` |
| `labeling_batch_04_fog/`, `_images.zip` | `fog_04_images/`, `.zip` |
| `labeling_batch_0{5..8}_standing/`, `_prelabels.zip` | `standing_0{5..8}_ai_boxed/`, `.zip` |
| `labeling_batch_0{5..8}_standing_images.zip` | `standing_0{5..8}_images.zip` |
| `labeling_batch_6_standing_man_corr/` | `standing_06_hu_both/` |
| `standing_batch_7_posed.zip` | `standing_07_hu_both.zip` (62 images, 1,323 boxes, 114 standing, `Birds` label) |
| `empty_frame_review/`, `glare_review/` | moved to `data/reviews/` |

Unchanged: the `splits*` folders (built from batches, `splits/` public) and
`data/cvat_out_yolo_rebuilt*` (Joel: leave as is). Code, analysis scripts,
the notebook, tests and the current docs were updated; every script's
default input path was checked to exist, and the split builder loads the same
172-image pool. `.gitignore` replaced its per-item rules with `data/cvat/*`
plus exceptions for the two tracked splits, so new batches are covered by
name. `make_standing_batch.py` now takes `<topic>_<NN>` and writes
`<topic>_<NN>_ai_boxed/`, `_ai_boxed.zip` and `_images.zip`.

Noticed and left for a decision: the images zips duplicate their folders
(identical for batches 1, 2, 4, 7 and 8), except glare 03, whose zip holds 3
images the folder lacks.

## 2026-11-09 — UCSC and Cabrillo calendars in one file; the peak follows the tide, capped by last light

`data/predictor_vars/academic_calendar.csv` holds 52 date ranges (school,
kind, start, end, note, source): UCSC quarters, finals, holidays and the
breaks between quarters for 2025-26 and 2026-27, from the UCSC Registrar's
calendar pages (fall 2026 instruction 09-24 to 12-04, finals 12-07 to 12-11),
plus Cabrillo's semesters and days off as collected in
`analysis/packed_hours/test_school_hours.py`. Not yet a feature.

Joel saw the peak settle around 4 pm after the switch to standard time. Daily
peaks from 10-25 to 11-09 follow the low tide within about an hour; with lows
near last light in late October (5-6 pm, last light about 6:40) the peak came
1-2 hours before the low, and with lows at 2-4 pm and last light at 5:31 it sat
on the low. The forecast's peak ran an hour early on 11-07 and 11-08.
"Daylight remaining" is on the December list (item 3e).

Batch 07 (Joel's posed export, `standing_07_hu_both.zip`) checked: images and
sizes match, no degenerate boxes, 114 standing over 16 clips. Four frames
without a standing rider were dropped at his request (one, 16-37 t17, had all
29 boxes still `unknown`): 58 images, 1,240 boxes; the original is kept as
`standing_07_hu_both.before_drop.zip`.

## 2026-11-13 — Email frames now follow the table's hour counts

Joel saw the 11-11 email table put the day's top count at 3 pm (82) but the
"busiest hour" and "biggest forecast miss" frames at 4:02 pm (68). The frame
picker had never moved to the three-look counts of 2026-11-01: it ranked hours
by the hourly clip alone (3:08 pm clip 48, 4:02 pm clip 68), while the table's
3 pm hour took the max of its looks, 82, from the 3:44 between-hours set.
`email_daily_report.hour_frames` now gives each hour the table's count and the
frame it came from: when an hour took the max of its looks and that max is a
between-hours set's, the set's most crowded frame; otherwise the hourly
clip's primary crop (median hours keep their clip). The caption names the
set and its hour. Re-rendered 11-11: busiest and biggest miss are the 3 pm
hour, shown at 3:44 with 82 boxes, forecast 26.8, under by 55.2. Logged as
F51; two tests.

**Why the three looks differ so much on busy hours (same day).** Joel
suggested the pumping swell hid more surfers between waves, widening the
spread. Over 99 busy hours (any look 15+) on 20 days since 10-22, the spread
of the three looks ((max − min) / max, median 0.37; 11-11 0.41) is unrelated
to nearshore energy (rank correlation −0.07, p 0.50), surf height (−0.06),
period (+0.12, p 0.24) or consistency (−0.05). What does stand out is
direction: the looks rise through the hour in 35% of busy hours and fall in
17%, against about 17% each by chance, so the crowd is often still building
within the hour (11-11: 23 → 41 → 48 at 2 pm, 48 → 57 → 82 at 3 pm, then
68 → 64 → 58 at 4 pm toward last light). The max-of-looks count therefore
leans to the end of a building hour; worth remembering if it is ever compared
with hand counts taken at the hourly clip.

## 2026-11-13 — A three-look forecast target on 11-12: an empty, windy day

Joel asked what a forecast trained on the three-look hour count (the
2026-11-01 rule) would have said for 11-12. Retrained on rows through 11-11
from the inputs saved with the 11-12 record, median only, no recalibration:
hourly-clip target 8.0 MAE (bias +7.8) against the three-look counts; mixed
(three-look from 10-22, 263 hours on 21 days, mean 15.7 vs 12.2 on the clip)
8.9 (+8.7); three-look only 9.0 (+8.6), with a sharper 4 pm peak (31). The
published, recalibrated forecast scored 6.8. The day was empty: 0–1 surfers
all day, POOR with 14–17 mph wind every afternoon hour, frames clear and
checked by eye, so it cannot judge the target; it does repeat 11-03's lesson
that the model ignores bad conditions. Strong wind added to the December
stormy-day item (3d).

## 2026-11-13 — Training on the three-look scale: no gain over mapping the forecast

Joel proposed training on the three-look hour count where it exists (from
10-22) and the hourly clip before (mixed). The alternative was mapping the
clip history onto the three-look scale. `analysis/hour_max_view/test_three_look_calibrated.py`
(local) fitted an isotonic map from clip count to three-look count on 269
overlap hours from 22 days (clip 5 → 9.1, 10 → 15.0, 20 → 30.9, 40 → 51.1,
60 → 61.0; map error 3.25 against 3.86 for a flat ×1.289) and scored three
arms on 16 origins against the three-look count where it exists and the mapped
clip count elsewhere:

| arm | MAE | vs base | p | better |
|---|---:|---:|---:|---:|
| current model, predictions mapped (base) | 7.716 | — | — | — |
| mixed target | 8.429 | +0.713 | 0.094 | 7/16 |
| history mapped, then trained | 7.871 | +0.155 | 0.335 | 5/16 |

On the 3 origins with 20+ real three-look test hours, against real three-look
counts only: 7.52 / 7.74 / 7.42. Mixed is worst, as expected from the scale
jump at 10-22; retraining on mapped history gains nothing over mapping the
current forecast afterwards. Joel's longer plan stands (train on three-look
counts once there is about a year of them). The map is fitted on detector
counts only; which count is closer to the true crowd still needs hand counts.

## 2026-11-13 — `watch_live.py` ready for a dense all-day trial

Joel asked whether the free live stream could give a look every 2 minutes all
day. `watch_live.py` already records a few seconds of the public HLS stream
(no account), cuts frames the pipeline's way and counts them. Added
`--primary-only`: keep and count only the 2.5 s frame (the side frames are
1.5 s either side and near-identical), so a 2-minute run stores about 30
full-quality frames an hour, 17-20 GB a year, against about 55 GB with all
three. The stream lookup (`services.surfline.com`) and each ffmpeg recording
are now logged in `data/logs/surfline_requests.csv` (kinds `live_reports`,
`live_hls`). Checked with one live grab (after dark, correctly gated as too
dark; one frame saved; both requests logged) and on the 11-11 3:08 pm clip fed
in place of the stream (48 counted from one frame). Test in
`tests/test_watch_live.py`. Joel will pick the trial day; it only collects
while the Mac is awake and the process runs.

Also recorded: the kept hourly clips run from 2025-10-11 to now, 177 days
(Oct 2025 18, Nov 20, Dec 7, Mar 2026 5, May 5, Jul 20, Aug 29, Sep 30,
Oct 31, Nov 12), mostly 6.2 s long, already recounted at five frames on
2026-10-26.

## 2026-11-14 — NWS warnings recorded and flagged; band check stops crying wolf

Joel got the forecast band warning on 11-13's forecast and asked whether
official "stay out of the water" calls could predict empty days.

**Band check (F52).** The lower-edge test counted every hour, so a correctly
quiet forecast (11-13: VERY_POOR, 15–23 mph wind, rain, midday tide 4.2–4.8 ft,
forecast 0 on 10 of 12 hours) tripped "pinned at zero". It now looks only at
hours forecast at 5+ surfers. The same email's other note stands: empty hours
passed 30% of the last 30 days (31%), the October-agreed point to revisit the
hurdle model for the median.

**NWS alerts.** The Iowa Environmental Mesonet archive gives 104 alerts for
Jack's point since 2025-09 (zone CAZ529). On counted daylight hours: Beach
Hazards Statement 422 hours on 46 days, mean count 18.2 against 15.0 otherwise,
forecast on target (1.01); Coastal Flood Advisory 370 hours, 11.8 vs 17.0,
forecast 1.06 (tide covers it); High Surf, Wind and Flood warnings none at all
(they fell in uncounted months or at night). So the strong warnings cannot be
tested yet. `code/fetch_nws_alerts.py` (pipeline step 6c) now records alerts
nightly for CAZ529 and the marine zone PZZ535 from the public NWS API, with the
archive backfilled; `flag_text()` drives a banner on the forecast chart, a
starred day plus note on the week chart, and a line in the email when a High
Surf, Wind, Flood, Gale or Storm warning covers the day. The first live case,
a High Surf Warning from 11-13 6 pm to 11-15 4 am, is on 11-14's chart. Tests
in `tests/test_nws_alerts.py`; 120 pass. Testing a warning flag as a model
input joins the December stormy-day item.

## 2026-11-14 — The empty-hour alarm retired; an Open-Meteo outage gets a fallback

**Empty hours.** The evening email warned that empty hours had passed 30% of
the last 30 days (31%), "the agreed point to take up the hurdle model". That
trigger dates from September; the hurdle has drawn the band's edges since
2026-10-20, and the nightly recalibration (10-21) handles the median's
quiet-hour bias. On the last 30 days of scored day-ahead hours (343, 30%
empty) the band sat on target, 15% of hours below (target 15%) and 9% above
(target 10%); empty hours carried 12% of the total absolute error, with a mean
forecast of 2.2 on them. Last winter's empty share reached 34% (Nov) and 39%
(Dec), so the trigger would have fired nightly until spring. It is replaced
with a coverage alarm: over the last 30 days, more than 20% of hours below the
band or more than 15% above (at least 100 scored hours). Tests rewritten; the
shared test fixture no longer reads the real forecast log.

**Open-Meteo (F53).** Joel asked why 11-15's forecast listed 4 missing
predictors: the Open-Meteo forecast server timed out on the 11-12, 11-13 and
11-14 runs (the archive server, used by step 6, answered in under a second;
the forecast server failed over IPv4 and IPv6 at 60 s that evening and came
back later). The fetch now retries twice with a 30 s timeout and saves every
successful forecast; on failure it uses the newest saved one if under 5 days
old. The saved copy was seeded from the raw Open-Meteo inputs in
`week_2026-11-11.csv`.

## 2026-11-16 — Batch 8 as truth: the detector misses about 15% on busy frames; tracking recovers most of it

Joel exported batch 8 (`data/cvat/standing_08_hu_both.zip`): 24 frames from
10-12 s riding clips on the 11-05 and 11-06 afternoons, every surfer boxed
including those he found only by scrubbing nearby frames (marked occluded,
33), poses on standing (61) and SUP (5) only, 12 birds. Against his 880 surfer
boxes the production detector's pre-labels found 84% (735), 85% of those not
marked occluded and 11 of 33 occluded, at 97-98% precision (6 of 17 extra
boxes sat on his birds); per frame it counted 0.85 of the truth and was under
on 22 of 24 frames. As Joel noted, most misses are visible surfers in foam or
partly behind a wave, not fully hidden ones.

`analysis/occlusion_tracking/` (local): `track_union.py` follows detections
across frames (Hungarian matching on box centres, a faster allowance for tall
boxes, broken tracks re-linked) and `eval_batch08.py` counts a surfer as
present at the frame's time t if its track, over frames every 0.5 s within
±2 s, has a detection at t or detections both before and after:

| per frame, vs Joel's boxes | count / truth | recall | precision | mean miss | bias | within 2 |
|---|---:|---:|---:|---:|---:|---:|
| single frame | 0.86 | 84% | 97% | 5.4 | −5.2 | 5 / 24 |
| tracker, present at t | 0.98 | 89% | 91% | 3.2 | −0.8 | 15 / 24 |

The tracker's 75 unmatched boxes are mostly real surfers drawn at a
neighbouring frame's position (riders move far in 2 s), plus some duplicates
and whitewater, so its box precision understates it; on counts it removes
most of the undercount. The October hand counts' proportional undercount
(about 13% at busy hours) fits this. Hourly clips already hold 7 frames over
0.5-4.5 s around the 2.5 s frame, the window tested here. Next: run it on all
kept hourly clips, score against the 215 hand counts (also of the 2.5 s
frame), and test Joel's question of whether the gap grows with wave height.

## 2026-11-16 — Tracked counts on every kept hourly clip: a little better than the hybrid; the wave effect is real but small

`analysis/occlusion_tracking/track_all_hourly.py` (local) ran the detector on
all 7 crops of 2,314 kept hourly clips (177 days) and tracked across them;
`analyse_tracked.py` scored the result.

**Against the 215 hand counts** (Joel's counts of the single 2.5 s frame):

| count | MAE | bias | 0–5 | 6–15 | 16–30 | 31+ |
|---|---:|---:|---:|---:|---:|---:|
| single 2.5 s frame | 1.49 | −1.30 | +0.02 | −0.84 | −1.97 | −2.78 |
| hybrid (production) | 1.33 | −0.10 | +0.06 | −0.07 | −0.12 | −0.33 |
| tracker, present at 2.5 s | 1.18 | −0.11 | +0.18 | −0.29 | −0.29 | −0.11 |
| tracker, seen 2+ | 1.48 | +0.73 | +0.32 | +0.09 | +0.88 | +1.74 |

Tracker minus hybrid MAE −0.149, day-clustered 95% CI [−0.326, +0.065] over
16 days (better on 56 frames, worse on 42, tied 117): leaning better, not
settled. On the 11 batch 8 frames with ±2 s of clip, against Joel's scrubbed
boxes: single frame 0.88 of truth (bias −4.4), hybrid 0.95 (−1.7), tracker
1.02 (+0.9), mean miss 4.9 / 4.3 / 3.6.

**Joel's wave-height question.** On 1,231 busy clips (hybrid 10+), what the
tracker adds over the single 2.5 s frame grows with surf: +6.8% at up to 2 ft
(841 clips), +8.9% at 3 ft (343), +11.1% at 4 ft (42), +12.0% at 5 ft+ (5);
rank correlation with surf height +0.11 and nearshore energy +0.13 (p < 0.001).
Over the hybrid it is −1.1%, +1.1%, +2.4%: the hybrid's max rule already
recovers much of it. Switching the record to the tracked count would change
1,063 of 2,314 hours, by +0.09 on average (+0.03 on busy hours), so the
forecast's level would not move.

Recommended to Joel: record the tracked count nightly beside the hybrid,
collect more scrubbed truth, and decide in December.

**Recorded nightly from 2026-11-16 (Joel).** `code/track_frames.py` holds the
tracker (copied from the analysis), and `detect_surfers.run_inference_multi`
now keeps each frame's boxes (it already ran the detector on all 7) and writes
`frame_count_tracked` beside `frame_count_hybrid`; `surfer_count` is
unchanged. `code/migrate_tracked_counts.py --apply` added the column to
predictions.csv, filled for 2,314 rows from the analysis run and blank for 270
without all 7 crops (backup `predictions.csv.bak-2026-11-16`); the detector's
new path reproduced the analysis values on spot-checked clips (11-06 16:02
hybrid 42 / tracked 45, 11-11 15:08 48 / 56). The backfilled values come from
the current detector, while some older rows' hybrids were counted with earlier
settings. Tests in `tests/test_track_frames.py`; 131 pass. The switch to the
tracked count is December item 3f.

## 2026-11-18 — Forecast rain, NWS alerts and Surfline's written forecast: collected; no gain yet

After the stormy, empty days 11-03, 11-12 and 11-13 were forecast busy, a
hypothetical test (`analysis/forecast_conditions/storm_learning_curve.py`,
local) added k synthetic storm days (POOR, 15–20 mph wind, rain, near-empty) to
training: 2–5 such days cut the forecast for the real ones from 8.4 to about
5 (actual 0.8), and more did not help, because the real days' inputs did not
look like storms (rating 0.4–1.5, wind 10 mph on two of them, rain in 12–33% of
hours). Only 66 counted hours on 13 days were rated POOR or VERY POOR (mean
9.0 and 0.0 surfers, against 14.3 for POOR_TO_FAIR and 16.0 for FAIR).

New collectors, both in the nightly run:
- `code/fetch_rain_forecast.py` (step 6d): hourly forecast rain amount and
  chance from Open-Meteo and the NWS gridpoint forecast (MTR/93,66; amount in
  6-hour blocks spread over the hours), every night's snapshot, plus Open-Meteo's
  historical-forecast archive back to 2025-10-01 for training.
- `code/fetch_surfline_discussion.py` (step 5b): Surfline's Santa Cruz forecast
  headline and discussion (regional `forecasts/conditions`, no token). `start=`
  is ignored, so there is no history; 11-18 read "Jumbled swell mix builds in.
  Strong onshore S wind to start…".

Backtest (`analysis/forecast_conditions/test_rain_nws.py`, 16 origins):

| arm | MAE | vs base | p |
|---|---:|---:|---:|
| base | 6.866 | | |
| + hour rain | 6.924 | +0.058 | 0.43 |
| + daylight rain | 6.841 | −0.025 | 0.66 |
| + both | 6.823 | −0.043 | 0.57 |
| + NWS warning flag | 6.887 | +0.021 | 0.38 |

Shuffled daylight-rain placebos ranged −0.090 to +0.105, so nothing beat
noise. Only 5 counted days had 1 mm+ of daylight rain forecast (mean 5.9
surfers vs 14.9) and 6 had a warning. The archive forecast no daylight rain for
11-03 or 11-12; 11-13 had 25.9 mm and a Flood Advisory and was already forecast
low. Neither goes into the model; December item 3d re-runs the test.

## 2026-11-18 — A swell "jumble index": Surfline's rating agrees with it, crowds don't

Joel asked what makes a swell mix "jumbled" (Surfline, 11-18: "Jumbled swell
mix builds in"). The literature points to trains that cross well off each
other's direction (the Bureau of Meteorology calls 45°+ a cross sea) with
short-period, disorganised windswell involved, which breaks up the peel
surfers need (Scarfe et al. 2009). `analysis/swell_trains/test_jumble_index.py`
(local) scores each hour from every Surfline swell train (`swell_trains.csv`,
extended to 11-19): the power share of trains arriving 30–60°+ off the most
powerful one, counted only when it or the main train is 10 s or less. 0 is one
clean swell; 11-18 scored 0.40 over daylight (0.49 at noon), with a 9 ft 7 s
S windswell about 95° off a 12 s WNW groundswell.

- **It measures what forecasters call bad.** Surfline's rating, adjusted for
  surf size and wind, falls as the index rises: rank correlation −0.21 by hour,
  −0.31 by day (178 days, p < 0.001); mean rating 2.60 below 0.1, 2.08 above 0.5.
- **Crowds don't follow it.** Mean counts by band 14.1 / 15.7 / 14.2 / 17.4
  (0–0.1 / 0.1–0.3 / 0.3–0.5 / 0.5+; 1,246 / 662 / 348 / 89 hours).
- **Backtest (16 origins):** base MAE 6.866; + hourly index 6.819 (p 0.45),
  + daylight mean 6.788 (p 0.24), + both 6.750 (−0.116, p 0.09, better on
  9/16). Shuffled-by-day placebos ranged −0.203 to +0.160, so the gain is
  within noise.
- **The storm misses were not jumbled:** 11-03 and 11-12 scored 0.00 and 11-13
  0.14. Adding the index moved their forecasts by under 1 surfer.

Not adopted. The discussions collected from 11-18 will show whether Surfline's
"jumbled" days line up with the index.

## 2026-11-19 — The forecast flags rare conditions

Joel asked why 11-18's band was so wide: forecast 4–7 from 9 to 11 am, upper
edge 19–28, actual 0–4. That morning had 21–28 mph wind gusting to 40 and a
VERY POOR rating; training has 8 hours with 20+ mph wind and 16 VERY POOR
hours, too few for the quantile models (min_samples_leaf 20) to learn from, so
the 90% model leaned on the building swell and falling tide. The upper edge
for hours with a 3–8 forecast is usually about 15 (90th percentile 23.9 over
115 logged hours). `in_training_range` checks only the hour of day, so nothing
was flagged.

`plot_daily_prediction.rare_inputs()` now lists inputs with fewer than
`RARE_MIN_HOURS` (20) training hours at least as extreme on their side of the
median (wind, gusts, rating, surf, swell, nearshore energy). Flagged hours are
hatched on the daily and week charts, labelled "rare conditions", summarised
in the footers, and written as `n_rare_inputs` / `rare_inputs` in the forecast
and week files. A scratch run for 11-19 flagged 11 am (wind 16 mph, 19 h;
gusts 25 mph, 19 h). Tests in `tests/test_rare_inputs.py`.

## 2026-11-21 — Legends at the bottom of all three charts

The rare-conditions note added a footer line on 11-19 that ran the week chart's
footer into its legend, which sat at a fixed margin. `plot_daily_prediction.
stack_legend_and_footer()` now measures the rendered footer and lays out the
bottom of each chart as plot and axis labels, legend, footer, with a fixed gap
between them, so a new footer line pushes the plot up instead of overlapping.
The daily forecast, the week chart and the email's forecast-vs-actual chart all
use it; the forecast-vs-actual legend moved from above the plot to below it,
as on the other two (Joel).

## 2026-11-23 — The band's lower edge is too high on busy hours; a record-based stretch fixes it

The email's band check fired on 11-21: over 30 days 20.5% of scored hours fell
below the band (target 15%, trigger 20%). Quiet hours (forecast under 5) were
at 11%; hours forecast 5+ at 31%, though on days without an NWS warning their
mean forecast matched the actual (20.1 vs 19.0). Warned days added 18 busy
hours forecast 12.6 that came in at 0.6.

`analysis/forecast_band/test_lower_edge_calibration.py` (local) stretches the
distance from the forecast down to the lower edge by k on busy hours, with k
the smallest value (at least 1) that leaves 15% of earlier busy hours below,
as `calibrate_lead_bands.py` does for lead time. Out of sample, each day
calibrated only on earlier days of the q0.15 era (21 test days, 117 busy
hours): below the band 30% -> 15%, above unchanged at 8%; k 1.45-1.80 (1.63 on
the whole era, 1.49 without the stormy days); the lower edge moves down by 4.8
surfers on average and the band widens from 24.1 to 28.9.

**Adopted the same day (Joel), for both edges.** `code/band_calibration.py`
runs inside the forecast step: on hours forecast 5+, each edge's distance from
the point is stretched by the smallest factor (at least 1, at most 3) that
leaves its target share outside over the last 30 scored days of the current
band (60 busy hours minimum). The forecast files now carry `lower_raw`,
`upper_raw`, `edge_k_lower` and `edge_k_upper`, and the fit reads the raw
edges, so it never fits on its own output. On 11-23: lower x1.57, upper x1.02
(155 busy hours, 30% below / 10% above the raw band). The crowd level is still
read off the raw quantiles, which its five bands were cut on.
`calibrate_lead_bands.py` was found to be stale (fitted once on 10-01 on the
old q0.10 band and, refitted now, it would have read week edges it had widened
itself); it now restricts to the current band, rebuilds the raw edges (undoing
`band_factor`), applies the edge calibration first and targets the band's own
75%. Refitted: factors 1.00 at 1–2 days out to 1.11 at 7 (were 1.02–1.21).
148 tests pass; known_bugs F54.

## 2026-11-24 — Email table: below / in / above range, and the tide

At Joel's request the evening email's hour-by-hour table now says where each
counted hour fell against its forecast band, "below range" (blue ▼), "in
range" (green ✓) or "above range" (orange ▲), instead of "in range" /
"outside", and has a Tide (ft) column: the hourly Surfline tide the forecast
used, at the start of the clip's hour. The plain-text version names the side
too. `email_daily_report.range_position()`, tests in `tests/test_count_rules.py`.

## 2026-11-24 — Three-look target and recent-weeks training: one good day, no backtest gain

Joel asked whether busy hours look under-forecast because the detector finds
more surfers now. It does not: the detector is unchanged since 2026-09-21 with
all history recounted, and every month back to 2025-10 is on the hourly
hybrid count. The email, though, has shown the three-look count since 11-01,
which on busy-forecast hours (10-28 to 11-23, 151 hours) averaged 21.3 against
16.8 for the single hourly clip the model is trained and scored on (forecast
18.0); 26% fell above the band on that scale against 14% on the hourly one.

Experiment (`analysis/hour_max_view/three_look_forecast_1123.py`, local):
trained on the three-look count of the 325 hours since 10-27, the model
forecast 11-23 with a mean miss of 3.6 against the three-look count (published
10.3; a mixed target over all history 7.6). But the same 27 days trained on the
ordinary hourly count also did well (2.6 against the hourly count; x1.24 gave
4.1 against three-look), so the gain came from training on recent weeks, not
the scale.

Rolling backtest of recency (`analysis/forecast_recency/test_recency.py`,
local; 24 origins, 14 in autumn): training on only the last 28 / 42 / 63
counted days, or weighting rows by age (half-life 14 / 30 / 60 / 120 days),
never beat all history with equal weights. MAE 6.641 for base; last-28 7.468
(p 0.04), last-42 6.881, last-63 6.892, half-life 14 7.302 (p 0.04), 30 7.008,
60 6.827, 120 6.751. On the autumn origins alone the best was half-life 60 at
−0.024 (p 0.89). 11-23 was a day where recent weeks happened to fit; not
adopted.

## 2026-11-28 — The nightly run waits for power and internet

Three of six nightly runs (11-23, 11-25, 11-26) woke with no internet, the
laptop packed away, and every online step failed, so no forecasts exist for
11-26 or 11-27. 11-25 itself has no counts at all: Surfline answers "Recording
not found" for every clip that day. The pipeline now starts only on mains power
with the network up (off power the laptop is most likely packed away), waiting
until late evening and then skipping quietly, and each online step waits a few
minutes for the network. Counts for a skipped day are backfilled by the next
run, since clips stay available for several days.
A skipped night leaves a marker that the next evening email reports in one
line ("The Wed Nov 25 run was skipped (on battery, network down at the
deadline)…"). The email's two band-check warnings were also cut to one short
sentence each (Joel: too long).

## 2026-11-30 — December checks run on data through 11-30

Every item in `docs/december_2026_checks.md`, rerun with November in (16
rolling origins, 5-day blocks, Poisson GBT unless noted; base MAE 6.578).

- **1. Kelvin correction (shadow).** Gate on for all 26 scored days from 11-02
  (prior-day residual 0.95–1.61 ft). Live, the shadow forecast beat the
  published one: MAE 3.88 vs 5.06 over 275 hours (bias −0.23 vs +1.79), better
  on 19 of 26 days, Wilcoxon p 0.002; 7.54 vs 9.70 on hours forecast 5+.
  Backtest (`test_october_tide.py`): gated −0.318 (p 0.057). 11-02, which put it
  in shadow, remains its worst day (9.0 vs 3.6).
- **2. `tide_resid_dev_prior_ft`.** Per-window delta +0.058, better in 12 of 16;
  the 10-06 to 10-10 window (+1.79) is still the whole cost. November windows
  were all better (−0.18, −0.11, −0.27); the 10-09 pattern did not repeat.
- **3. Three-look count.** 411 hours, 38 days: 1.36x the hourly count (+7.7 at
  30+). Leave-one-day-out against the three-look count: trained on it 4.70,
  current model x ratio 4.93, current 5.16; better on 25 of 38 days. No longer
  only a level shift; whole-hour hand counts still do not exist.
- **3c.** Tide against an energy-dependent line (pre-registered: +0.5 ft per
  doubling of nearshore energy) −0.016 (p 0.89); pent-up demand (days since a
  good session, previous two days' best rating) +0.115 (p 0.19). Day-shuffled
  placebo −0.098 to +0.137: neither beats noise.
- **3d.** Rain and NWS rerun: 8 rainy counted days (mean 4.5 vs 14.6 dry), 9
  warned days; no arm moved (rain both −0.014, NWS +0.034). POOR with 14+ mph
  wind: 28 training hours (mean 0.8); as a feature the trees never used it.
  Live, 15 such hours on 3 days were forecast 3.7 and came in at 0.8.
- **3e.** Daylight left and low-tide-to-last-light: MAE −0.003 (p 0.96); peak
  hour within 1 h on 67% of test days against 62%.
- **4. Top-end hinge (interim, 60 dates).** Hinge at 20 beats the affine on 40
  of 60 dates, Wilcoxon p 0.015 (lead 1: 36/58, p 0.025). The interim needed
  p < 0.01, so the main look at 90 dates (~12-29) stands. These dates still
  span the 10-26 count change.
- **5. Year.** +0.033 (better 1/16), inside the placebo range. Inert.
- **6. Lead coverage.** Week forecasts of the current band: 75–80% at every
  lead (target 75%); `calibrate_lead_bands.py` now asks for no widening
  (factors 1.00–1.005). Split: 91–96% when the lower edge is 0, 50–56% when it
  is above 0, the busy-hour shortfall the 11-23 edge calibration targets
  (lower x1.71 tonight).
- **7. Holidays, on fresh days only** (Veterans Day, Thanksgiving to Sunday):
  with the holiday and long-weekend features the forecast was worse (MAE 6.11
  vs 5.03, better on 1 of 5 days). Thanksgiving's Surfline conditions, lost
  when that night's run was offline, were backfilled with the token first.
- **Operations.** Token expired 11-30 (predicted 11-29) and was replaced the
  same night; no Cloudflare blocks on any nightly run in November (the only
  two 403s came from a manual run on 11-21, retried fine).
- **Waiting on labels:** hand counts (220 frames, 16 days; nine review days
  unscored), standing set (209 standing boxes from 36 clips on 7 days in
  batches 06–08; batches 05 and 09 unlabelled), tracked count (needs scrubbed
  truth), and `build_stratified_splits.py` still refuses the `Birds` label.

Scripts: `analysis/december_checks/test_new_features.py` and
`test_new_holidays.py` (local), plus the existing tests named in the checklist.

## 2026-12-01 — Kelvin correction published; POOR + strong wind scaled down; year dropped

Joel's decisions on the December checks:
- **Kelvin-wave tide correction published.** `PUBLISH_TIDE_CORRECTION` in
  `fit_surfer_count_model.py`: the forecast now trains and predicts on the
  corrected tide whenever the 0.75 ft gate is on, and the uncorrected median is
  saved as the shadow (`shadow_uncorrected_predicted`); the corrected columns
  now equal `predicted`. The email's reconstruction path uses the same tide. A
  test forecast for 12-02 (correction 1.35 ft): afternoon peak 17.7 published
  against 23.3 uncorrected.
- **POOR + 14 mph wind.** `code/condition_corrections.py` scales the median and
  both band edges by actual/forecast for such hours in the last 120 scored days
  (0.21 from 15 hours on 3 days), only ever down, only with 10 hours on 3 days,
  fitted on `predicted_before_condition`. The crowd level is read after the
  scale-down.
- **Year** stays out of the model.
- **To check at the end of December:** whether the residual feature
  `tide_resid_dev_prior_ft` still earns its place now that the correction it
  shares data with is published.

Tests: `tests/test_condition_corrections.py` and both modes of the shadow
columns in `tests/test_forecast_records.py`; 163 pass.

## 2026-12-01 — Between-hours looks: dense frames, a tracked count, and a month of whole clips

So the frame tracker can follow surfers in the between-hours looks as it does
in the hourly clip (their ten frames are 6 s apart, too far to follow anyone),
`get_subhourly_frames.py` now also cuts seven crops at 0.5-4.5 s from each
between-hours clip, and `detect_subhourly.py` writes `tracked_count` (surfers
present at 2.5 s) to `subhourly_counts.csv`, recorded only; the file's older
975 rows have it blank (backup `.bak-2026-12-01`). For December 2026 only, the
whole one-minute clips are kept as a reference set for testing denser frame
choices (about 14 MB each, ~10 GB for the month, skipped below 15 GB free); the
first 8 sets on 12-01 worked end to end. In January: test on them, then decide
whether to keep them on the backup drive. Tests in `tests/test_subhourly_dense.py`.

## 2026-12-05 — An expired token now fails loudly

On 11-30 the Surfline token expired and step 1 still reported success, so the
failure email named only step 2b. `get_clips.py` now stops at the first 401
and exits 3, and the pipeline's failure email says the token expired, to
replace `SURFLINE_ACCESS_TOKEN` and rerun within the camera's five days
(known_bugs F58).

## 2026-12-07 — A plug-in reminder when the nightly run is stuck on battery

On 12-07 the run waited from 20:30 to 22:34 on battery, with the network up,
and said nothing until the laptop was plugged in. If it is still waiting after
30 minutes and the network is up, it now emails one reminder to plug in,
saying that at 23:30 the night is skipped and tomorrow's forecast is not made.
Tests in `tests/test_pipeline_gate.py`.

## 2026-12-13/14 — Cloudflare block after a catch-up night; forecasts redone

12-12 was skipped (on battery at 23:30, after the 21:00 plug-in reminder). On
12-13 the run started at 22:24 when the laptop was plugged in and caught up two
days of clips: 177 Surfline requests against about 93 on a normal night. From
22:30 every Surfline forecast endpoint answered 403 (Cloudflare), so the run
was stopped by hand at step 5 (counts for both days were in). A one-off script
probed once at 00:35, found the block lifted, and reran steps 5-10. It finished
after midnight, so its forecast was dated 12-15, not 12-14; that early 12-15
forecast was removed so the 12-14 evening run makes a normal one, and the 12-14
forecast was made at 08:19 on 12-14 and kept in the accuracy record (Joel: a
morning forecast has little advantage over the night before). To look at:
spreading a catch-up night's downloads out, since the doubled burst is the
likely trigger.

## 2026-12-14 — Surfline refusals handled by reason; the forecast date pinned to the run

The 12-13 block was not caused by the catch-up burst: the night's very first
forecast request was refused, before any clip, while the camera endpoint
answered all 48 clip requests; the catch-up night ran at the normal pace (peak
29 requests a minute against 28) for twice as long. So instead of spreading
downloads out, refusals are now handled by their cause. `surfline_access.py`
classifies each response (token, Cloudflare challenge or block, an unmarked
403, an API refusal, rate limit, missing, server, network) into the request
log's new `reason` column, and a new step 5a probes one forecast endpoint
before steps 5, 5b and 9: a bot check, rate limit or server trouble is waited
out with a probe every 30 minutes for up to 4 hours (as the hand rescue did at
00:35); a refusal waiting cannot fix skips those steps at once and says why in
the failure email. `get_surf_predictors` stops backing off on an API (JSON)
403. `local_pipeline.sh` exports `PIPELINE_RUN_DATE`, and the forecast and
week records take their date from it, so a run that crosses midnight still
forecasts the next day of the evening it started. Known bugs F59.

**Clips and conditions handled apart (same day, Joel).** On 12-13 the
conditions endpoints were blocked while the camera endpoint answered every
clip, so the two are now waited for separately. A clip request refused by a
bot check, rate limit, server trouble or no network raises
`get_clips.ClipBlocked`; step 1 retries that clip every 30 minutes for up to
60 minutes and then stops with exit 4, which the failure email names as a clip
block (tomorrow's run backfills, since clips stay five days). The conditions
are waited for longer (4 hours) because they are forward-only. The evening
email's block line now splits refusals into conditions and clips, each with
its reasons.

## 2026-12-26 — Missed nights' forecasts taken from the last week outlook

The laptop was put away from 12-23 (on battery, skipped 12-23 and 12-24 after
the plug-in reminders; asleep on 12-25), and the scheduler caught up at 13:12
on 12-26 when it woke on power. Counts for 12-23 to 12-26 are recoverable
within Surfline's five days. The forecasts for 12-24, 12-25 and 12-26 were
never made, but the 12-22 evening run's week outlook had forecast them 2, 3
and 4 days ahead with the inputs known then (Joel: older inputs can only be
worse, not better). Those rows are now the days' records
(`forecast_2026-12-2{4,5,6}.csv`, columns `lead_days` and
`promoted_from = week_2026-12-22.csv`), so the evening email and the scored
record use them, and the record can still tell them from night-before ones.
A reconstruction from Surfline's history was not used: those values sit close
to what happened on the day, which would flatter the forecast.

The catch-up itself finished at 13:24 with two failures, both from the new
refusal handling being too strict (known_bugs F60): one ReadTimeout stopped the
between-hours step, so the sets for 12-23 and 12-24 wait for the next run, and
one Cloudflare challenge failed the discussion fetch. Step 2b now skips a
single network error and stops only after three in a row or on a bot check;
step 5b retries a refusal after one and three minutes. Hourly counts for 12-23
to 12-26 (morning) are in, and the 12-27 forecast was made at 13:24.

**Made the standard (same day, Joel).** `code/fill_missing_forecasts.py` runs
as step 9b: any of the last 7 days without a forecast gets the newest week
outlook made before it, marked with `lead_days` and `promoted_from`, and the
evening email says "N days ahead (from that night's week outlook)". It never
overwrites a forecast. Accuracy by lead from the scored week outlooks (current
75% band, 56-59 days each):

| days ahead | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean miss | 4.83 | 4.73 | 4.69 | 4.91 | 5.10 | 5.55 | 5.20 |
| inside the band | 76% | 80% | 80% | 77% | 75% | 73% | 76% |

So a forecast filled from 2 to 4 days ahead scores about as well as a
night-before one; from 5 days on the miss grows by about half a surfer. Tests
in `tests/test_fill_missing_forecasts.py`.

## 2026-12-30 — Token renewed; catch-up; storm frames for the rain gate; report and chart tweaks

The token expired on 12-30 (a month after 11-30, as expected) and was replaced;
step 1 stopped at the first 401 as designed. The catch-up counted 12-27 to 12-29
and the morning of 12-30, filled the 12-28 to 12-30 forecasts from the 12-26 week
outlook (2-4 days ahead), and the missing Surfline conditions for 12-27 to 12-29
were backfilled with the token. The quality gate passed every daytime frame on
12-28 (94.7 mm of rain forecast in daylight) and 12-29, with blur scores of
23-530 against a cutoff near 13; Joel sees driving rain and lens blur in many,
so the 26 passed frames from 12-28 to 12-30 were added to the rain-gate review
set as R71-R96 for his labels. A daytime catch-up now emails the previous day,
not a half day (known_bugs F61), and the forecast-vs-actual chart's count axis
never tops out below 10 (a 0-2 surfer day had been stretched to fill it).

## 2026-12-31 — Cloudflare on 12-30 waited out; the discussion fetch tries longer

On 12-30 the conditions endpoints were challenged from 20:38; step 5a waited
60 minutes and found them open at 21:38, step 5 finished through intermittent
challenges, and the 12-31 forecast and the email went out. Only step 5b (the
Surfline discussion) failed: its three tries within four minutes were all
challenged, so that night's snapshot is lost (Surfline keeps no history).
Refusals by day: 11-21 2, 12-03 1, 12-13 39, 12-14 1, 12-26 3, 12-30 43. Step 5b
now retries after 1, 3, 8 and 18 minutes (about 30 in all).
Step 5 now shares one wait across its eight endpoints: a challenge on any of
them moves a single ladder (20 s, 1, 2.5, 5 and 10 min) up a step, never back
down within the run, and once it is used up every remaining endpoint gives up
at once. On a flickering night like 12-30 that caps the refused requests at
the ladder's five steps plus at most one per endpoint, instead of 29.

## 2027-01-01 — End-of-December checks

Run on data through 12-31 (12-31's Surfline conditions backfilled with the
token after the night's 3.6-hour Cloudflare block; 1-01's forecast filled from
the 12-30 week outlook).

- **Live record, December.** Night-before MAE 3.44 (298 h, 30 days) against
  5.04 in November. On the 21 gated days the published (Kelvin-corrected)
  forecast beat the uncorrected shadow 3.25 vs 3.56, better on 14 of 21 days
  (Wilcoxon p 0.145). Six days filled from week outlooks scored 2.42. Band since
  the 11-23 calibration: all hours 8% below / 11% above; busy hours 11% / 5%
  (targets 15% / 10%), now a little wide. POOR + 14 mph hours (17 on 4 days):
  forecast 0.21 after the scale-down (1.03 before), actual 0.71.
- **Kelvin forms and the residual feature** (`analysis/december_checks/
  test_kelvin_forms.py`, 18 origins in Oct-Dec). No correction 4.753 vs the
  switch 4.346 (p 0.05): the correction itself holds up. Against the switch:
  always-on -0.092 (p 0.41), ramp 0.5-1.0 ft -0.024; dropping
  `tide_resid_dev_prior_ft` helped in every form (switch -0.077, ramp -0.126,
  always -0.219, p 0.19); near the gate (283 h, prior residual 0.6-0.9 ft)
  always-on 3.94 vs the switch 4.42. Over the whole record
  (`residual_windows.py`) the feature is now -0.044 (better in 10 of 16).
  Consistent direction, nothing significant.
- **Top-end hinge, the pre-set main look at 91 dates.** Hinge at 20 beats the
  production line on 55 of 91 dates, Wilcoxon p 0.022 (MAE 4.954 vs 5.114; bias
  on actual 30+ -10.9 vs -13.0). Restricted to dates after the 10-26 count change
  (58 scored dates from 11-03): 36 of 58, p 0.034. Lead 1 alone: 23 of 48, p 0.47
  (MAE 4.387 vs 4.496). Meets Joel's p < 0.05 rule on the pre-registered
  all-leads test.
- **Rough conditions and a very big swell** (`test_rough_conditions.py`, 16
  origins, base 5.336): rough-factor count +0.054 (p 0.03, worse), the five
  flags -0.026 (p 0.58), nearshore 700+ kJ or High Surf +0.016, days since a
  flood +0.001; day-shuffled placebo +0.005 to +0.142. The December storm days
  were already forecast near zero (12-28 0.7, 12-29 0.1); 11-03 is still the
  miss (actual 1.3, forecast 7.9). The pattern at surfable tide is real but the
  model's existing inputs already carry it.
- **Three-look count** (65 days, 688 hours): 1.37x the hourly count; trained on
  it 4.18 vs the current model x ratio 4.24 vs 4.60; better on 37 of 65 days.
- **El Nino scenario.** December averaged 0.92 ft of extra water against the
  scenario's 1.07; the month ended at 1.2-1.5 ft (1-01: 1.47), near January's
  1.43.
- **Still waiting on labels:** the tracked count (scrubbed truth), hand counts
  (nine review days), the rain gate (96 frames), the standing set.
