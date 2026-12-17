"""Count pass receptions, attempted passes and completions in SkillCorner data."""

from pathlib import Path

import pandas as pd
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
edition = HERE.parent / "data/nwsl/1093"
# The downloader preserves gzip files. Use a single copy of each match.
files = sorted(edition.glob("*/player_possessions.csv"))
files.extend(p for p in sorted(edition.glob("*/player_possessions.csv.gz"))
             if not p.with_suffix("").is_file())
if not files:
    raise FileNotFoundError("No SkillCorner possession files found. See README.md for download instructions.")

columns = ["match_id", "period", "index", "event_id", "team_id", "player_id",
           "player_targeted_id", "start_type", "third_start", "channel_start", "x_start", "y_start",
           "overall_pressure_start",
           "end_type", "pass_outcome", "pass_direction"]
events = pd.concat([pd.read_csv(f, usecols=columns) for f in files], ignore_index=True)
if events.duplicated(["match_id", "period", "event_id"]).any() or events.duplicated(
        ["match_id", "period", "index"]).any():
    raise ValueError("Duplicate possession events. Check the input files.")

# Start when a player receives a pass. Missing pressure is different from 'no_pressure'.
receptions = events[events.start_type == "pass_reception"]
rated = receptions.dropna(subset=["overall_pressure_start"])
known = rated[rated.end_type.notna() & (rated.end_type != "unknown")].copy()
print(f"Matches: {known.match_id.nunique()} | Pass receptions: {len(receptions):,}")
print(f"Missing pressure: {len(receptions) - len(rated):,}")
print(f"Unknown action after filtering: {len(rated) - len(known):,}")
print(f"Receptions analyzed: {len(known):,}")

# A shot or a loss of the ball is a non-pass. Only passes can be completed.
known["passed"] = known.end_type == "pass"
outcomes = known.loc[known.passed, "pass_outcome"]
if not outcomes.isin(["successful", "unsuccessful", "offside"]).all():
    raise ValueError("Check missing or unexpected pass outcomes.")
known["completed"] = known.passed & (known.pass_outcome == "successful")

counts = known.groupby(["third_start", "channel_start", "overall_pressure_start"], dropna=False).agg(
    receptions=("event_id", "size"),
    passes=("passed", "sum"),
    completed=("completed", "sum"),
)
TABLES.mkdir(exist_ok=True)
counts.to_csv(TABLES / "counts.csv")

# Locations are already relative to the team in possession, attacking to the right.
# At each metre, count all receptions within 8 m and those under strong pressure.
strong = known.overall_pressure_start.isin(["high_pressure", "very_high_pressure"])
points = pd.MultiIndex.from_product(
    [range(-52, 53), range(-34, 35)], names=["x_m", "y_m"]
).to_frame(index=False)
local = points.copy()
for name, sample in [("receptions", known), ("high_or_very_high", known[strong])]:
    tree = cKDTree(sample[["x_start", "y_start"]])
    local[name] = tree.query_ball_point(points, r=8, return_length=True)
local.to_csv(TABLES / "local-pressure.csv", index=False)

# Look up the next player in the full sequence so filtering cannot skip a possession.
pressed = known[known.completed & strong]
ordered = events.sort_values(["match_id", "period", "index"])
following = ordered.groupby(["match_id", "period"]).shift(-1).loc[pressed.index]
matched = (
    (following["index"] == pressed["index"] + 1)
    & (following.start_type == "pass_reception")
    & (following.team_id == pressed.team_id)
    & (following.player_id == pressed.player_targeted_id)
)
usable = matched & following.overall_pressure_start.notna()
print(f"Completed after high or very high pressure: {len(pressed):,}")
print(f"Unmatched: {(~matched).sum():,} | Missing receiver pressure: {(matched & ~usable).sum():,}")

# Both ratings describe the instant that each player received the ball.
direction = pressed.loc[usable, "pass_direction"].replace(
    {"sideway_left": "sideways", "sideway_right": "sideways"}
)
if not direction.isin(["backward", "sideways", "forward"]).all():
    raise ValueError("Check missing or unexpected pass directions.")
relieved = following.loc[usable, "overall_pressure_start"].isin(["no_pressure", "low_pressure"])
relief = relieved.groupby(direction).agg(completions="size", relieved="sum")
relief.to_csv(TABLES / "relief.csv")
