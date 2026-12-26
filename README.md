# NFLTracking

Takes a football clip and shows every player moving on a 2D field with their speed, team and
jersey number, then scores the result against the NFL's own player tracking data.

## Results

Give it a clip and it finds the field, the players, their teams and their numbers. Nobody has to
mark anything on the video.

Forty plays from forty games are held back for testing, and never used to choose settings.
Thirty-six could be processed.

| Measure | Result | Target |
|---|---|---|
| Median position error | 0.44 yards | 1.5 or less |
| Median speed error | 0.52 mph | 1.5 or less |
| Visible players tracked | 89% | 85% or more |
| Identity switches per play | 5.9 | 12 or less |
| Players on the right team | 94.0% | 95% or more (missed) |
| Players mistaken for officials or staff | 2.8% | 2% or less (missed) |
| Players given a jersey number | 58% | none set |
| Of those, the right number | 93% | 90% or more |

Both misses come from one clip, which was filmed after the final whistle with both full squads
walking around the field. It was drawn at random like the rest, so it counts. Without it, 95.4%
of players are on the right team and 1.3% are mistaken for someone else.

Averages are over the processed plays. Errors cover matched players only: a player with no
track within 3 yards counts against coverage instead. "Right team" means the two teams are
told apart, not which one is at home. A player hidden for up to a second is given a
straight-line guess, which counts as tracked and is marked `hidden` in the output.

**Finding the field without clicks**

| Plays | Field found |
|---|---|
| Twenty development plays | 20 |
| Twenty test plays that had been marked by hand | 17, and by hand 18 |
| Twenty new test plays that nobody had marked | 19 |

- Where both exist, the automatic field and the hand-marked one are within 0.07 yards.
- On the 17 test plays that work both ways, accuracy is level. Switches are 7.5 per play against
  6.6 by hand, which is within the noise: moving a map by one centimetre changes the average by
  about as much.
- No field was put in the wrong place. The new plays were checked against the NFL tracking and
  by eye.
- One new clip crashed the scoring at first. That bug was fixed after seeing it, and nothing else
  was changed after seeing test results.

Officials are not in the NFL data, so they are scored on five development plays, where people
were labelled by hand: 98% of officials were recognised. Each of those plays is judged by a
model that has not seen it, but other settings were chosen on them.

**Where it struggles**

- **Four of the forty test clips are refused**, rather than guessing where the field is. Smoke hid
  most of the paint in one and snow in another. The third has an unusually low camera, and works
  if marked by hand. The fourth is a smaller picture (1280 x 720).
- **Cameras that zoom a lot during the play.** Lens curvature changes with zoom, but one value is
  used per clip. In two of the new plays this puts the field 0.25 to 0.7 yards out for a tenth to
  a fifth of the clip, and more at the edge of the picture.
- **Bunched players and haze.** Apart from the clip after the whistle, the lowest coverage on a
  test play is 53%, with both teams packed together at the goal line. On a hazy development play
  it is 43%.
- **Crowds.** On the development plays, seven in ten of the switches happen with at least two
  other players within 2.5 yards.
- **Teams.** Apart from the clip after the whistle, the worst test play has 81% of players on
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
