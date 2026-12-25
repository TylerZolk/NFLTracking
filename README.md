# NFLTracking

Takes a football clip and shows every player moving on a 2D field with their speed, then
scores the result against the NFL's own player tracking data.

## Results

Ten plays from ten games were held back and scored once, after all settings were frozen.
Nine could be processed.

| Measure | Result | Target |
|---|---|---|
| Median position error | 0.38 yards | 1.5 or less |
| Median speed error | 0.54 mph | 1.5 or less |
| Visible players tracked | 89% | 85% or more |
| Identity switches per play | 16.7 | none set |

Averages are over the nine processed plays. Errors cover matched players only: a player
with no track within 3 yards counts against coverage instead.

**Where it struggles**

- **One of the ten test clips failed.** Smoke hid most of the field paint, and the tool
  refused to guess where the field was.
- **Low cameras.** Coverage fell to 68% in one stadium, where players hide each other.
- **Identities.** Tracks swap or restart about 17 times a play, mostly in crowds.
- **Everyone on the field is tracked,** including officials. Teams are not told apart yet.

## Setup

Windows, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```powershell
uv sync
uv run pytest
```

Keep the repo out of OneDrive or any other synced folder.

## Use

```powershell
uv run nfltrack calibrate 58582_003121   # click a few known field points, once per clip
uv run nfltrack run 58582_003121         # video and CSV in outputs/
uv run nfltrack eval --split dev         # score against the NFL tracking
```

## Data

Game video and tracking come from Kaggle's *1st and Future - Player Contact Detection*
competition. You need your own Kaggle account and must accept the competition rules. No
video or tracking data is stored in this repo. Files are expected in `C:/dev/nfl-data`, or
wherever `NFLTRACK_DATA` points: clips in `clips/`, CSVs in `tables/`.

## How it works

1. **Find the field** (`calibrate.py`). A few clicks give a rough mapping, which snaps onto
   the painted lines and follows the camera frame by frame. It also corrects lens
   curvature, which otherwise puts the picture's edges 10 to 20 pixels off.
2. **Find people** (`detect.py`). A pretrained RF-DETR runs on overlapping tiles, because
   players are only about 40 pixels tall in the wide view.
3. **Link them** (`track.py`). BoT-SORT, then broken tracks are rejoined in field yards.
4. **Measure speed** (`kinematics.py`). A Kalman smoother over the whole track.
5. **Score** (`evaluate.py`). NFL tracking is only used here, never as an input. Scoring
   also picks the field direction and one time offset per clip (up to 0.65 s seen).
