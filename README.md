# NFLTracking

Takes a football clip and shows every player moving on a 2D field with their speed, team and
jersey number, then scores the result against the NFL's own player tracking data.

## Results

Twenty plays from twenty games are held back for testing. They are scored once per milestone,
after all settings are frozen, and never used to choose settings. Eighteen could be processed.

| Measure | Result | Target |
|---|---|---|
| Median position error | 0.46 yards | 1.5 or less |
| Median speed error | 0.56 mph | 1.5 or less |
| Visible players tracked | 86% | 85% or more |
| Identity switches per play | 6.9 | 12 or less |
| Players on the right team | 93.3% | 95% or more (missed) |
| Players mistaken for officials or staff | 4.0% | 2% or less (missed) |
| Players given a jersey number | 57% | none set |
| Of those, the right number | 92% | 90% or more |

Both misses come from one clip, which was filmed after the final whistle with both full squads
walking around the field. It was drawn at random like the rest, so it counts. Without it, 95.9%
of players are on the right team and 1.4% are mistaken for someone else.

Averages are over the processed plays. Errors cover matched players only: a player with no
track within 3 yards counts against coverage instead. "Right team" means the two teams are
told apart, not which one is at home. A player hidden for up to a second is given a
straight-line guess, which counts as tracked and is marked `hidden` in the output.

Ten of the test plays were added for the latest version, and scored with the version before it
first, so that both could be judged on plays nobody had tuned for:

| Identity switches per play | Before | Now |
|---|---|---|
| Ten original test plays (9 processed) | 18.3 | 7.8 |
| Ten new test plays (9 processed) | 16.2 | 6.1 |
| Twenty development plays | 16.7 | 7.2 |

Officials are not in the NFL data, so they are scored on five development plays, where people
were labelled by hand: 98% of officials were recognised. Each of those plays is judged by a
model that has not seen it, but other settings were chosen on them.

**Where it struggles**

- **Two of the twenty test clips failed.** Smoke hid most of the field paint in one, and snow
  in the other. The tool refused to guess where the field was.
- **Low cameras and haze.** Coverage fell to 69% in one stadium, where players hide each
  other, and to 43% on a hazy development play.
- **Crowds.** On the development plays, seven in ten of the remaining switches happen with at
  least two other players within 2.5 yards.
- **Teams.** Apart from the clip after the whistle, the worst test play has 85% of players on
  the right team.
- **Numbers.** A number is only shown when it is clearly ahead of every other, so four in ten
  player-moments have none.
- **The sidelines.** Coaches and substitutes at the edge can pass for players or officials.

## Setup

Windows, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```powershell
uv sync
uv run pytest
```

Keep the repo out of OneDrive or any other synced folder.

## Use

```powershell
uv run nfltrack run 58582_003121         # video and CSV in outputs/, downloads models once
uv run nfltrack eval --split dev         # score against the NFL tracking
```

If the field is not found in a clip, it can be marked by hand:

```powershell
uv run nfltrack calibrate 58582_003121   # click a few known field points
uv run nfltrack run 58582_003121 --clicks
```

## Data

Game video and tracking come from Kaggle's *1st and Future - Player Contact Detection*
competition. You need your own Kaggle account and must accept the competition rules. No
video or tracking data is stored in this repo. Files are expected in `C:/dev/nfl-data`, or
wherever `NFLTRACK_DATA` points: clips in `clips/`, CSVs in `tables/`. Jersey numbers need the
Endzone or Sideline clip of a play as well as the wide one (All29).

Game-day rosters and the schedule come from [nflverse](https://github.com/nflverse/nflverse-data)
(CC BY 4.0) and are downloaded when first needed. They limit jersey numbers to players who were
dressed, and give their names. The game is found from the date of the clip and the home team,
which is read off the field logo and written in `configs/home_teams.yaml`. Plays that are not
listed there still work, without names.

## How it works

1. **Find the field** (`locate.py`, `calibrate.py`). Hundreds of thousands of plausible camera
   positions are tried on one picture, and the best are nudged until the lines they expect land
   on paint. The painted yard numbers then settle which line is which. Five pictures are worked
   out separately, and the clip is refused unless at least three agree. The mapping then snaps
   onto the painted lines and follows the camera frame by frame. It also corrects lens
   curvature, which otherwise puts the picture's edges 10 to 20 pixels off.
2. **Find people** (`detect.py`). A pretrained RF-DETR runs on overlapping tiles, because
   players are only about 40 pixels tall in the wide view.
3. **Link them** (`track.py`). BoT-SORT follows each person from frame to frame.
4. **Tell them apart** (`appearance.py`, `teams.py`). A small classifier on ResNet-18 features
   spots officials, staff and the cable camera, learnt from hand labels in `configs/people`.
   The two teams are found from jersey colours in each clip, and called light and dark.
5. **Place the closer cameras** (`closeup.py`). Jerseys are too small to read in the wide view,
   and the Endzone and Sideline views do not show enough paint to locate. So the people in the
   wide view act as markers: the right camera position, direction and zoom is the one that
   makes them land on the people in the closer picture. It needs no clicks.
6. **Read the numbers** (`jerseys.py`, `rosters.py`). PARSeq reads each jersey about ten times
   a second. Clear looks count most, and so do looks where it is obvious whose jersey it is.
7. **Settle who is who** (`linking.py`). A tracker guesses when players run into each other, so
   every track is cut wherever two people touch. Then all the pieces are joined again at once,
   as a network flow problem: smooth movement, one team and one number per player, eleven a
   side. The closer views vouch for who came out of a crowd. A Kalman smoother
   (`kinematics.py`) then gives positions and speeds.
8. **Score** (`evaluate.py`). NFL tracking is only used here, never as an input. Scoring
   also picks the field direction and one time offset per clip (up to 1.06 s seen).
