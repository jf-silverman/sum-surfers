# The Sum Surfers Project

**An automated tool for counting surfers and crowd size.**

<p align="center">
  <img src="docs/images/hero_two_surfers_wide.png" width="75%" alt="Two surfers riding a wave at Jack's, Pleasure Point — a frame from the camera this project counts">
</p>

**Contents:**
[Why count surfers?](#why-count-surfers) ·
[Yesterday's counts and the forecast](#yesterdays-surfer-counts-and-the-near-term-surf-crowd-forecast) ·
[How it works](#how-it-works) ·
[What the data shows](#what-the-data-shows-so-far) ·
[How accurate is this tool?](#how-accurate-is-this-tool) ·
[Limits](#limits-and-missing-data) ·
[What's next](#whats-next) ·
[Try it yourself](#try-it-yourself) ·
[Learn more](#learn-more)

**TLDR:**
- **What it does:** a computer-vision model counts the surfers on a public surf video camera every daylight hour, and a second model forecasts future surf crowd levels.
- **Where:** Jack's, near Pleasure Point in Santa Cruz, California.
- **How long:** Collecting data since fall of 2025 (more than 1,950 hours across 152 days).

## Why count surfers?

***Online surf sites forecast the conditions, but they don't forecast how many people will be there.*** As the crowd grows, so does the competition for each wave, and it gets harder to avoid dropping in on someone or being dropped in on.

As a local surfer in the area, I always want to pick a time with both good conditions and the smallest crowd, or at least know how crowded it will be. As a data scientist, I also thought it would be an interesting project to hone my skills in computer vision, machine learning predictions, and LLM prompt engineering.  ***In short, it's me training an Ai to tell me how crowded my surf break will be each day.***

Crowd forecasting for surf is rare. I haven't found a published study that forecasts hourly surfer counts at a break from surf and weather conditions; the closest work forecasts general beach attendance from camera counts. A few apps show how crowded a spot usually is, and one open-source project, [crowdfactor](https://github.com/craigmulligan/crowdfactor), counts surfers on a Surfline camera in Los Angeles and predicts from the day, time, weather and surf rating. What this project adds is a measured record: the object detector is checked against hand counts, and every forecast is written down before the day and scored afterwards. Sources are in [works cited](docs/works_cited.md).

## Yesterday's surfer counts and the near-term surf crowd forecast

<!-- ====================================================================
     AUTO-GENERATED BLOCK - DO NOT EDIT BETWEEN THE MARKERS BELOW.
     Everything between the DAILY_CHART_START and DAILY_CHART_END markers is
     deleted and rewritten in full by code/plot_daily_prediction.py
     (update_readme) on every nightly run. Hand edits inside that region
     survive until 20:30 and are then silently lost.

     To change this wording, edit the caption templates in that file:
         DETECTION_CAPTION   the detection-GIF paragraph
         FORECAST_CAPTION    the daily-forecast-chart paragraph
         WEEK_CAPTION        the week-ahead-grid paragraph
     The headings and image links are assembled in update_readme() itself.
     ==================================================================== -->
<!-- DAILY_CHART_START -->
#### A Full Day of Surfer Detections: Wednesday, December 16, 2026

Each green box is a surfer, according to the detection model. Each hour is shown twice, first bare and then with the boxes, so you can try spotting the surfers yourself first. It still misses some surfers and occasionally boxes something else: [what isn't a surfer](docs/non_surfer_objects.md).
![Detections through Wednesday, December 16, 2026](https://raw.githubusercontent.com/jf-silverman/sum-surfers/assets/latest_detection.gif?v=20261216)

#### The Surfer Crowd Forecast for: Thursday, December 17, 2026

The forecast for each hour of the coming day, made the evening before. The aqua line is the best guess, the shaded band is the likely range, the dashed green line is the tide, and the right-hand column rates each hour from 1 (near-empty) to 5 (packed).
![Latest daily prediction chart](https://raw.githubusercontent.com/jf-silverman/sum-surfers/assets/latest.png?v=20261216)

#### The Week Ahead: December 17 - December 23, 2026

The same forecast run out a week, with each hour's crowd level from 1 (near-empty) to 5 (packed). A green outline marks an hour mostly under 3 ft of tide, and a purple line inside it means Surfline also rates the surf fair or better. The further right, the less certain: read the end of the week as a shape, not a number.
![Crowd outlook for the week ahead](https://raw.githubusercontent.com/jf-silverman/sum-surfers/assets/latest_week.png?v=20261216)

<!-- DAILY_CHART_END -->
<!-- ====================================================================
     END AUTO-GENERATED BLOCK. Everything below here is hand-written and is
     never touched by the nightly run.
     ==================================================================== -->

## How it works

**A camera, two models, and a nightly job.** The images follow one real hour, 4:20 pm on Friday, September 25, 2026, through each step.

1. **Watch.** Every daylight hour, the project saves a short clip from a public surf camera pointed at the break, and keeps a full-width strip of the water where the surfers sit. → [The pipeline, end to end](docs/HOW_IT_WORKS.md#the-pipeline-end-to-end)

   ![The full camera frame, with the strip kept for counting outlined](docs/images/pipeline_1_watch.png)

2. **Spot.** A detection model, trained on thousands of surfers labeled by hand, draws a box around every surfer it can find. → [The model](docs/HOW_IT_WORKS.md#the-model-yolov8)

   ![The right half of the strip, enlarged, with a box on each surfer found](docs/images/pipeline_2_spot.png)

3. **Count.** The boxes become one number per hour from five frames a second apart: their median on near-empty water, their max once 6 or more surfers are out, so a surfer hidden behind a wave in one frame still counts. Frames too dark, foggy or blurry to count are thrown out rather than guessed at. → [Image-quality gate](docs/HOW_IT_WORKS.md#image-quality-gate)

   ![40 surfers at 4:20 pm on Friday, September 25, 2026](docs/images/pipeline_3_count.png)

4. **Match.** Tide, swell, wind and weather for that hour are stored next to each count. → [Predictors](docs/HOW_IT_WORKS.md#predictors-weather-tide-swell-wind-energy-consistency)

   ![Tide 1.3 ft, surf 1-2 ft, swell 5.8 ft at 10 s, wind 0.4 mph, 81 °F and clear, a Friday](docs/images/pipeline_4_match.png)

5. **Forecast.** A second model learns which conditions bring people out, then predicts each hour of the coming days with a likely range around each number. The whole thing runs and republishes itself every night. → [Forecast accuracy](docs/HOW_IT_WORKS.md#forecast-accuracy-and-calibration)

   ![That day's forecast, made the evening before, with the likely range and the counts](docs/images/pipeline_5_forecast.png)

## What the data shows so far

**Tide is by far the biggest driver of the crowd.** The lineup is busiest with the tide between 0 and 3 feet (a typical 23 to 28 surfers), and nearly empty above 4 feet (3 or fewer).

![Typical surfer count by tide height](docs/images/tide_vs_count.png)

Above about 3 feet the waves here usually stop breaking, and the stairs down the cliff to the beach become hard to use, so that is where the crowd normally thins. This fall, El Niño sent about an extra foot of water up the coast that the tide charts don't include, so the crowd dropped off at tides about a foot lower than usual.

**At low tide, weekends are busier all day.** Between 8am and 5pm, a typical weekend hour has 37 surfers out, against 24 on a weekday. Each cell is the typical count for that hour and day, using only hours with the tide below 3 feet, so the tide doesn't hide the weekly pattern.

![Typical surfers in the water, by hour and day of week](docs/images/when_to_go.png)

**The weekend effect is stronger in some months than others.** Counting only hours with the tide below 3 feet, weekends ran from about 1.1x as busy as weekdays (October 2025) to 2.0x and 2.5x (November and December 2025, the late-autumn months, when weekday crowds drop off most). October 2026 so far is 1.3x. Several months rest on only two to four low-tide weekend days, so treat single months loosely.

![Average surfer count by month, weekday vs weekend](docs/images/weekend_by_month.png)

**When the tide is right, the crowd is steady through most of the year.** Counting only hours with the tide under 3 feet, a typical hour had 22 to 33 surfers from July to November 2026, much as in October 2025. What changes more is how much surfable tide each day offers: about 8 to 9 daylight hours a day in spring, but only about 2 in October and November 2026, against 3.4 to 4.2 a year earlier, because this fall's extra foot of El Niño water kept the tide high. If this El Niño follows the strongest past ones, that water lingers through winter, leaving about 3 to 4 surfable hours a day from December to January instead of 5 to 7. Four calendar months have not been recorded yet.

*Sources: tides and monthly sea level from [NOAA CO-OPS](https://tidesandcurrents.noaa.gov/stationhome.html?id=9413450) (Monterey, 9413450); the El Niño outlook from the [WMO](https://wmo.int/resources/publication-series/el-ninola-nina-updates/november-2026); how El Niño raises West Coast sea level from [NOAA](https://oceanservice.noaa.gov/news/may26/el-nino-flooding.html), [NOAA PMEL on 1997–98](https://nctr.pmel.noaa.gov/Sea_level_1997_98/sea_level_1997_98.html) and [Climate.gov](https://www.climate.gov/news-features/blogs/el-nino-means-even-floodier-future-coastal-horizon). The coming months are a scenario built from the 1982–83 and 1997–98 El Niños, not a forecast.*

![Typical count at surfable tide, and daylight hours a day of surfable tide, by month for 2025, 2026 and the coming year](docs/images/seasons.png)

## How accurate is this tool?

### The object detector

**It finds about 9 in 10 surfers, and almost never boxes something that isn't one.** Checked by hand, box by box, on 220 frames from 16 days across a year, holding 3,880 surfers:

| | |
|---|---|
| of the boxes it drew, how many were on a surfer | **98.7%** |
| of the surfers really there, how many it found | **91.9%** |
| average count error | **1.5 surfers** per frame |

![Hourly count against a hand count, one point per reviewed frame](https://raw.githubusercontent.com/jf-silverman/sum-surfers/assets/detector_accuracy.png?v=20261216e)

In a single frame it counts about 7% low: about 6% low with fewer than 10 surfers out, and 8% low with 10 to 40. **The hourly count makes up nearly all of that** by looking at five frames a second apart and keeping the highest once 6 or more surfers are out, since a surfer hidden behind a wave in one frame is usually visible in another. Against the same hand counts the hour's count is less than 1% low overall (about 1% with fewer than 10 out, under 1% with 10 or more), where the old average of three frames ran 7% low. In the chart above, that change (October 2026) raised the fitted line's slope from 0.94 to 0.99, so the count now tracks the hand count almost one for one; r² rose only slightly, from 0.974 to 0.980, because the old count was already consistently proportional, just low. **Surfers lying flat on their boards (paddling) are the hardest for the object detector to spot**: two out of three misses were surfers in a flat position, and only 10 of 316 were standing.

![Standing, sitting and lying-down surfers, enlarged from one frame](docs/images/surfer_poses.png)

### The forecast

**The night before, it typically misses by about 5 surfers in an hour.** Over 770 scored hours (65 days), the average miss was 5.3 surfers, and 61% of hours were within 5. The 75% likely range held the actual count 72% of the time. A forecast a week out is a little worse (an average miss of 6.2).

![How often the forecast lands within N surfers](docs/images/forecast_within_n.png)

![Forecast vs. actual surfer counts for the most recently scored day, with tide](https://raw.githubusercontent.com/jf-silverman/sum-surfers/assets/latest_forecast_vs_actual.png?v=20261216)

*Above is the most recently scored day (rebuilt each night): the blue line is what was forecast the evening before, the coral line is what the object detector counted, and the dashed green line is the tide.*

**Recent improvements (fall 2026).** The likely range handles quiet hours better, using a model that first asks whether anyone will be out at all (October 21). The forecast corrects itself each night against its own scored record (October 22). Since November 23, the edges of the likely range are also recalibrated nightly, so each is missed about as often as intended. Details are in [how it works](docs/HOW_IT_WORKS.md#forecast-accuracy-and-calibration).

## Limits and missing data

- **One season of forecasts scored.** The forecast uses data starting in fall of 2025, but has only been scored starting in autumn of 2026, and four calendar months (January, February, April and June) have never been recorded at all, but new counts are being added daily, so every month should be represented by June of 2027.
- **The forecast is scored against the object detector, not a person.** Since the object detector runs about 7% low, so does the yardstick.
- **One camera.** It sees just one break in Santa Cruz of many.
- **Missing predictors.** Holidays, school calendars, local events and contests all bring people out, and none are in the model yet.
- **What would help most:** more hand-labeled frames of crowded lineups and lying-down surfers, and better forecasts of empty hours as winter arrives.

## What's next

- **Surf-quality metrics that include the crowd.** For example, the number of waves per surfer, or a "worth it" score that combines the surf rating with the crowd level. Surfline's rating alone barely separates the crowd at this break:

  ![Surfer counts by Surfline surf rating](docs/images/crowd_vs_rating.png)

- **Standing surfers per hour, as a measure of rides.** This needs a small second model that tells standing surfers from sitting and lying ones. The poses are already in the hand labels, but the current object detector finds only "surfer."
- **Other spots.** Try the object detector on other cameras, and measure how much relabeling each one needs.
- **Share it with surfers.** Is this useful to you? [Open an issue](https://github.com/jf-silverman/sum-surfers/issues) and tell me.

## Try it yourself

None of these needs an account or a token. Set up once:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r docs/requirements.txt
```

- **Count surfers on the live camera:** `python code/watch_live.py --once` (needs [ffmpeg](https://ffmpeg.org/))
- **Run the object detector on 20 hand-labeled test frames:** `python code/eval_detector.py --coco-dir data/demo --split test --skip-tile-metrics`
- **Check the forecast model on days it never saw:** `python code/eval_surf_count_model.py`

The full setup, including the scheduled pipeline, environment variables and where the data lives, is in [SETUP.md](docs/SETUP.md).

## Built with

Python 3.13, and these libraries:

| What it does | Libraries |
|---|---|
| Surfer detection | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [PyTorch](https://pytorch.org/), torchvision |
| Video frames and image processing | [OpenCV](https://opencv.org/) |
| Crowd forecast and statistical testing | [scikit-learn](https://scikit-learn.org/) (Poisson gradient-boosted trees), [statsmodels](https://www.statsmodels.org/), [SciPy](https://scipy.org/) |
| Data handling | [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) |
| Charts | [Matplotlib](https://matplotlib.org/) |
| Surfline, Open-Meteo and NOAA data | [Requests](https://requests.readthedocs.io/) |
| First and last light, time zones | [Astral](https://astral.readthedocs.io/), pytz |
| Hand-labeling surfers | [CVAT](https://www.cvat.ai/) (a tool, not a library) |

Exact versions are pinned in [docs/requirements.txt](docs/requirements.txt).

## Learn more

- [How it works](docs/HOW_IT_WORKS.md): the pipeline step by step, both models, accuracy in depth, and a glossary
- [Model card](MODEL_CARD.md): intended use, measured performance and failure modes for both models
- [Project history](docs/PROJECT_HISTORY.md): how it was built, tested and tuned, in order
- [What isn't a surfer](docs/non_surfer_objects.md): the birds, glare and wind socks that fool the object detector
- [Works cited](docs/works_cited.md): the research this project draws on
- [Project files](docs/PROJECT_FILES.md): what every script and folder is for

## License and acknowledgements

The **code** is [GNU AGPL v3.0](LICENSE), and the **data and model weights** are [CC BY-SA 4.0](LICENSE-DATA). The camera footage belongs to Surfline and is not redistributed here. See [LICENSE-DATA](LICENSE-DATA) for the full breakdown.

Thanks to [Surfline](https://www.surfline.com/) for the camera and forecast data, [Open-Meteo](https://open-meteo.com/) for observed weather, [NOAA](https://tidesandcurrents.noaa.gov/) for tides, [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8, and [CVAT](https://www.cvat.ai/) for the labeling tool.
