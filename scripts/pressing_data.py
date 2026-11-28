"""Build reception-level pressing opportunities from local SkillCorner v3 files."""

import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from skillcorner_data import EVENT_TABLES


EDITIONS = Path(__file__).resolve().parent.parent / "data" / "nwsl" / "1093"
PRESS_TYPES = {"pressure", "pressing", "counter_press", "recovery_press"}
NARROW_TYPES = {"pressing", "counter_press"}
WINDOWS = (3, 5, 8)
FRAME_RATE = 10
LANE_DISTANCE = 25
LANE_WIDTH = 1.5
SUPPORT_DISTANCE = 8
PRESSURE_RADIUS_METERS = 4
REFERENCE_SPEED = 5.0
ACCESS_MARGIN = 0.4
SPACE_GRID_SHAPE = (12, 18)
FRAME_PREFIX = re.compile(rb'^\s*\{\s*"frame"\s*:\s*(\d+)')

POSSESSION_COLUMNS = (
    "match_id", "period", "event_id", "player_id", "team_id", "frame_start",
    "frame_end", "minute_start", "second_start", "team_score", "opponent_team_score",
    "x_start", "y_start", "start_type", "end_type", "pass_outcome", "last_line_break",
    "game_interruption_before", "game_interruption_after",
    "first_player_possession_in_team_possession",
)
ENGAGEMENT_COLUMNS = (
    "match_id", "period", "event_id", "associated_player_possession_event_id",
    "player_id", "team_id", "frame_start", "frame_end", "event_subtype",
    "interplayer_distance_start",
)
GEOMETRY_COLUMNS = (
    "nearest_defender_m", "defenders_within_8m", "covered", "forward_receivers", "open_lane_share",
    "defensive_pitch_share", "attacking_forward_share",
)
RESTART_PREFIXES = ("throw_in", "free_kick", "goal_kick", "corner", "kick_off", "kickoff", "penalty")


def local_file(folder, name):
    plain = folder / name
    compressed = folder / (name + ".gz")
    return next((path for path in (plain, compressed) if path.is_file() and path.stat().st_size), None)


def complete_matches(root=EDITIONS):
    names = ("match.json", "tracking.jsonl", *(table + ".csv" for table in EVENT_TABLES))
    complete = []
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and folder.name.isdigit():
            files = {name: local_file(folder, name) for name in names}
            if all(files.values()):
                complete.append(files)
    return complete


def open_binary(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def read_events(path, columns, match_id):
    events = pd.read_csv(path, usecols=columns)
    if not events["match_id"].eq(match_id).all() or events["event_id"].isna().any():
        raise ValueError(f"Invalid event IDs in {path}.")
    if events.duplicated(["period", "event_id"]).any():
        raise ValueError(f"Duplicate event key in {path}.")
    return events


def flag(value):
    return pd.notna(value) and (value is True or str(value).lower() == "true")


def recorded(value):
    return pd.notna(value) and bool(str(value).strip())


def restart(row):
    return recorded(row.game_interruption_before) or str(row.start_type).startswith(RESTART_PREFIXES)


def read_tracking(path, wanted):
    """Keep only exact, period-matched frames needed for receptions and lane changes."""
    frames = {}
    if not wanted:
        return frames
    with open_binary(path) as source:
        for line in source:
            prefix = FRAME_PREFIX.match(line)
            if prefix and int(prefix[1]) not in wanted:
                continue
            row = json.loads(line)
            number = row["frame"]
            if row["period"] in wanted.get(number, ()):
                key = (row["period"], number)
                if key in frames:
                    raise ValueError(f"Duplicate tracking frame {key} in {path}.")
                frames[key] = row
    return frames


def lineup(players):
    intervals = defaultdict(list)
    for player in players:
        info = player.get("playing_time") or {}
        for span in info.get("sequences") or info.get("by_period") or ():
            label = span.get("period") or span.get("name")
            if label is None or span.get("start_frame") is None or span.get("end_frame") is None:
                continue
            period = int(str(label).removeprefix("period_"))
            intervals[(period, player["team_id"])].append(
                (span["start_frame"], span["end_frame"], player["id"])
            )
    return intervals


def positions(frame, on_pitch, direction, detected_only):
    points = {}
    if frame is None:
        return points
    for player in frame.get("player_data") or ():
        player_id = player["player_id"]
        x, y = player.get("x"), player.get("y")
        if player_id in on_pitch and x is not None and y is not None and (
            not detected_only or player.get("is_detected")
        ) and math.isfinite(x) and math.isfinite(y):
            points[player_id] = (x * direction, y * direction)
    return points


def open_lanes(carrier, receivers, defenders):
    """Return one boolean per receiver for the interior of the passing segment."""
    vectors = receivers - carrier
    projects = (defenders - carrier) @ vectors.T / np.sum(vectors * vectors, axis=1)
    offsets = defenders[:, None, :] - carrier - projects[:, :, None] * vectors
    blocked = (
        (projects >= 0.1) & (projects <= 0.9)
        & (np.sum(offsets * offsets, axis=2) <= LANE_WIDTH ** 2)
    ).any(axis=0)
    return ~blocked


def proximity_index(points, defenders):
    """Map locations to a bounded index of defensive proximity (0–100)."""
    offsets = np.asarray(points)[..., None, :] - np.asarray(defenders)
    distance_squared = np.sum(offsets * offsets, axis=-1)
    influence = np.exp(-distance_squared / (2 * PRESSURE_RADIUS_METERS ** 2))
    return 100 * (1 - np.prod(1 - influence, axis=-1))


def pitch_grid(length, width, shape):
    """Return the center of each equal-area cell on a centered pitch."""
    rows, columns = shape
    x = ((np.arange(columns) + 0.5) / columns - 0.5) * length
    y = ((np.arange(rows) + 0.5) / rows - 0.5) * width
    return np.stack(np.meshgrid(x, y), axis=-1)


def arrival_advantage(grid, attackers, defenders):
    """Seconds by which the nearest defender reaches each cell ahead of the nearest attacker."""
    def nearest(points):
        offset = grid[..., None, :] - np.asarray(points)
        return np.sqrt(np.min(np.sum(offset * offset, axis=-1), axis=-1))

    return (nearest(attackers) - nearest(defenders)) / REFERENCE_SPEED


def access_shares(field, grid, reception_x):
    """Return percentages of the whole pitch and of the area ahead of reception."""
    defense_share = 100 * (field >= ACCESS_MARGIN).mean(axis=(-2, -1))
    cell_width = grid[0, 1, 0] - grid[0, 0, 0]
    forward_fraction = np.clip((grid[..., 0] + cell_width / 2 - reception_x) / cell_width, 0, 1)
    forward_area = forward_fraction.sum()
    attack_share = (100 * ((field <= -ACCESS_MARGIN) * forward_fraction).sum(axis=(-2, -1)) / forward_area
                    if forward_area > 0 else np.full(field.shape[:-2], np.nan))
    return defense_share, attack_share


def pitch_access_change(grid, before, after, attack, defense):
    """Compare identical players and cells across the reception window."""
    attacking_ids = sorted(attack & before.keys() & after.keys())
    defending_ids = sorted(defense & before.keys() & after.keys())
    if min(len(attacking_ids), len(defending_ids)) < 7:
        return None
    early = arrival_advantage(grid, [before[pid] for pid in attacking_ids], [before[pid] for pid in defending_ids])
    late = arrival_advantage(grid, [after[pid] for pid in attacking_ids], [after[pid] for pid in defending_ids])
    return late - early


def geometry(points, carrier_id, attack, defense, grid, reception_x):
    teammates = {pid: points[pid] for pid in attack if pid in points and pid != carrier_id}
    defenders = {pid: points[pid] for pid in defense if pid in points}
    if carrier_id not in points or len(teammates) < 6 or len(defenders) < 7:
        return {}, ()
    carrier = np.asarray(points[carrier_id])
    defense_xy = np.asarray(list(defenders.values()))
    distances = np.linalg.norm(defense_xy - carrier, axis=1)
    nearest = int(np.argmin(distances))
    separation = np.linalg.norm(defense_xy - defense_xy[nearest], axis=1)
    support = (defense_xy[:, 0] > carrier[0]) & (separation <= SUPPORT_DISTANCE)
    support[nearest] = False
    receivers = tuple(
        pid for pid, xy in teammates.items()
        if xy[0] > carrier[0] and np.linalg.norm(np.asarray(xy) - carrier) <= LANE_DISTANCE
    )
    # No eligible forward receiver means there is no open forward route in this radius.
    share = 0.0
    if receivers:
        target_xy = np.asarray([points[pid] for pid in receivers])
        share = float(open_lanes(carrier, target_xy, defense_xy).mean())
    field = arrival_advantage(grid, [carrier, *teammates.values()], defense_xy)
    defensive_share, attacking_share = access_shares(field, grid, reception_x)
    return {
        "nearest_defender_m": distances[nearest],
        "defenders_within_8m": int((distances <= SUPPORT_DISTANCE).sum()),
        "covered": int(support.any()),
        "forward_receivers": len(receivers),
        "open_lane_share": share,
        "defensive_pitch_share": float(defensive_share),
        "attacking_forward_share": float(attacking_share),
    }, receivers


def lane_change(before, after, carrier_id, receivers, defense):
    defenders = [pid for pid in defense if pid in before and pid in after]
    if len(defenders) < 7 or not receivers or any(pid not in after for pid in (carrier_id, *receivers)):
        return {}
    before_carrier = np.asarray(before[carrier_id])
    after_carrier = np.asarray(after[carrier_id])
    eligible = [pid for pid in receivers if np.linalg.norm(np.asarray(after[pid]) - after_carrier) > 0]
    if not eligible:
        return {}
    prior = open_lanes(before_carrier, np.asarray([before[pid] for pid in eligible]),
                       np.asarray([before[pid] for pid in defenders]))
    later = open_lanes(after_carrier, np.asarray([after[pid] for pid in eligible]),
                       np.asarray([after[pid] for pid in defenders]))
    return {
        "lanes_observed": len(eligible),
        "lanes_initially_open": int(prior.sum()),
        "lanes_initially_covered": int((~prior).sum()),
        "lanes_closed": int((prior & ~later).sum()),
        "lanes_opened": int((~prior & later).sum()),
    }


def decisive_event(sequence, index, period_end):
    """Find the first observed regain, escape, or stoppage up to eight seconds."""
    origin = sequence[index]
    limit = min(period_end, origin.frame_start + max(WINDOWS) * FRAME_RATE)
    for offset in range(index, len(sequence)):
        row = sequence[offset]
        if row.frame_start > limit:
            break
        if offset != index and restart(row):
            return row.frame_start, "neither", "restart_boundary"
        if offset != index and row.team_id != origin.team_id:
            return row.frame_start, "regain", "defending_possession"
        if pd.isna(row.frame_end) or row.frame_end < row.frame_start:
            return row.frame_start, None, "invalid_event_end"
        if row.frame_end > limit:
            break
        if row.end_type == "shot":
            return row.frame_end, "escape", "shot"
        following = sequence[offset + 1] if offset + 1 < len(sequence) else None
        if (
            row.end_type == "pass" and row.pass_outcome == "successful" and flag(row.last_line_break)
            and following is not None and following.frame_start <= limit
            and following.team_id == origin.team_id and not restart(following)
        ):
            return following.frame_start, "escape", "completed_last_line_break"
        if row.end_type == "foul_suffered" or recorded(row.game_interruption_after):
            # Interruption-after describes the boundary to the following possession.
            # If the following restart is beyond the window, the exact stoppage time is unknown.
            if row.end_type == "foul_suffered":
                return row.frame_end, "neither", "foul"
            if following is not None and following.frame_start <= limit:
                return following.frame_start, "neither", "interruption_after"
            break
    return None, None, "no_decisive_event"


def classify(sequence, index, period_end):
    origin = sequence[index]
    frame, outcome, reason = decisive_event(sequence, index, period_end)
    labels = {}
    for seconds in WINDOWS:
        horizon = origin.frame_start + seconds * FRAME_RATE
        if frame is not None and frame <= horizon:
            label = outcome
        else:
            label = "neither" if horizon <= period_end else None
        labels[f"outcome_{seconds}s"] = label
    return labels | {"decisive_frame": frame, "decisive_reason": reason}


def lead_engager(active, points, carrier):
    if not active:
        return None

    def distance(event):
        if carrier in points and event.player_id in points:
            return (0, math.dist(points[carrier], points[event.player_id]), event.player_id)
        distance_at_event = event.interplayer_distance_start
        return (1, distance_at_event if pd.notna(distance_at_event) else math.inf, event.player_id)

    return min(active, key=distance).player_id


def build_match(files, *, reception_grid=None):
    with open_binary(files["match.json"]) as source:
        match = json.load(source)
    mid = match["id"]
    if files["match.json"].parent.name != str(mid):
        raise ValueError(f"Match metadata ID disagrees with directory for {mid}.")
    teams = {match[key]["id"]: match[key]["name"] for key in ("home_team", "away_team")}
    home = match["home_team"]["id"]
    team_ids = set(teams)
    intervals = lineup(match["players"])
    names = {player["id"]: player.get("short_name") or str(player["id"]) for player in match["players"]}
    possessions = read_events(files["player_possessions.csv"], POSSESSION_COLUMNS, mid)
    engagements = read_events(files["on_ball_engagements.csv"], ENGAGEMENT_COLUMNS, mid)
    if not possessions["team_id"].isin(team_ids).all():
        raise ValueError(f"Unexpected possession team in match {mid}.")
    timing = possessions[["period", "frame_start", "frame_end"]]
    if timing.isna().any().any() or (possessions.frame_end < possessions.frame_start).any():
        raise ValueError(f"Invalid possession timing in match {mid}.")
    ends = {period["period"]: period["end_frame"] for period in match["match_periods"]
            if period.get("end_frame") is not None}
    keys = set(zip(possessions["period"], possessions["event_id"]))
    press = defaultdict(list)
    unmatched = 0
    for event in engagements.itertuples(index=False):
        if event.event_subtype not in PRESS_TYPES:
            continue
        key = (event.period, event.associated_player_possession_event_id)
        if key not in keys:
            unmatched += 1
        else:
            press[key].append(event)

    eligible = [row for row in possessions.itertuples(index=False) if not restart(row)]
    wanted = defaultdict(set)
    for row in eligible:
        wanted[row.frame_start - 1].add(row.period)
        wanted[row.frame_start].add(row.period)
        if row.frame_end > row.frame_start + 5:
            wanted[row.frame_start + 5].add(row.period)
    tracking = read_tracking(files["tracking.jsonl"], wanted)

    result = []
    pitch_length = float(match["pitch_length"])
    pitch_width = float(match["pitch_width"])
    grid = pitch_grid(pitch_length, pitch_width, SPACE_GRID_SHAPE)
    space_sums = np.zeros((2, *SPACE_GRID_SHAPE))
    space_counts = np.zeros(2, dtype=int)
    periods = possessions.sort_values(["period", "frame_start", "frame_end", "event_id"]).groupby("period")
    for period, period_rows in periods:
        if period not in ends or not 1 <= period <= len(match["home_team_side"]):
            raise ValueError(f"Missing period metadata for match {mid}, period {period}.")
        home_side = match["home_team_side"][period - 1]
        if home_side not in {"left_to_right", "right_to_left"}:
            raise ValueError(f"Unexpected attack direction for match {mid}, period {period}.")
        sequence = list(period_rows.itertuples(index=False))
        observed_end = min(ends[period], period_rows["frame_end"].max())
        for index, row in enumerate(sequence):
            if restart(row):
                continue
            defense_team, = team_ids - {row.team_id}
            direction = 1 if (row.team_id == home) == (home_side == "left_to_right") else -1
            on_pitch = {
                team: {pid for start, end, pid in intervals[(period, team)] if start <= row.frame_start <= end}
                for team in teams
            }
            attack, defense = on_pitch[row.team_id], on_pitch[defense_team]
            active = [
                event for event in press[(period, row.event_id)]
                if event.team_id == defense_team and event.frame_start <= row.frame_start < event.frame_end
            ]
            previous = tracking.get((period, row.frame_start - 1))
            reception = tracking.get((period, row.frame_start))
            available = attack | defense
            before = positions(previous, available, direction, detected_only=False)
            detected = positions(previous, available, direction, detected_only=True)
            at_reception = positions(reception, available, direction, detected_only=False)
            # Dynamic Events coordinates already face the attacking direction.
            reception_x = row.x_start
            geom, receivers = geometry(before, row.player_id, attack, defense, grid, reception_x)
            detected_geom, _ = geometry(detected, row.player_id, attack, defense, grid, reception_x)
            after = {}
            reception_change = None
            if geom and row.frame_end > row.frame_start + 5:
                after = positions(tracking.get((period, row.frame_start + 5)), available, direction, detected_only=False)
            if after and row.player_id in after:
                change = pitch_access_change(grid, before, after, attack, defense)
                if change is not None:
                    group = int(bool(active))
                    space_sums[group] += change
                    space_counts[group] += 1
                    if reception_grid is not None and np.isfinite([reception_x, row.y_start]).all():
                        across = 1 if row.y_start <= 0 else -1
                        absolute_grid = reception_grid * (1, across) + (reception_x, row.y_start)
                        reception_change = pitch_access_change(absolute_grid, before, after, attack, defense)
                        on_field = (np.abs(absolute_grid) <= (pitch_length / 2, pitch_width / 2)).all(axis=-1)
                        reception_change = np.where(on_field, reception_change, np.nan).astype(np.float32)
            credit = lead_engager(active, at_reception or before, row.player_id)
            x = reception_x / pitch_length + 0.5
            y = row.y_start / pitch_width + 0.5
            zone = ("Defensive third" if x < 1 / 3 else "Middle third" if x < 2 / 3 else "Attacking third") if pd.notna(x) else None
            result.append({
                "match_id": mid, "date": match["date_time"], "period": period,
                "event_id": row.event_id, "frame": row.frame_start,
                "team_id": defense_team, "team": teams[defense_team],
                "player_id": credit, "player": names.get(credit),
                "on_pitch": tuple((pid, names.get(pid, str(pid))) for pid in sorted(defense)),
                "press": int(bool(active)), "narrow_press": int(any(e.event_subtype in NARROW_TYPES for e in active)),
                "engagers": len({e.player_id for e in active}),
                "opponent_x": x, "opponent_y": y, "zone": zone,
                "minute": row.minute_start + row.second_start / 60,
                "score_difference": row.opponent_team_score - row.team_score,
                "first_possession": flag(row.first_player_possession_in_team_possession),
                "geometry_observed": bool(geom),
                "detected_geometry_observed": bool(detected_geom),
                **classify(sequence, index, observed_end),
                **geom,
                "proximity_at_reception": float(proximity_index(
                    before[row.player_id], [before[pid] for pid in defense if pid in before],
                )) if geom else np.nan,
                **{f"detected_{key}": value for key, value in detected_geom.items()},
                **(lane_change(before, after, row.player_id, receivers, defense) if after else {}),
                **({"reception_access_change": reception_change} if reception_grid is not None else {}),
            })
    audit = {
        "match_id": mid, "opportunities": len(result), "excluded_restarts": len(possessions) - len(result),
        "unmatched_press_engagements": unmatched,
        "space_no_press": int(space_counts[0]), "space_press": int(space_counts[1]),
    }
    space_means = np.divide(space_sums, space_counts[:, None, None],
                            out=np.full_like(space_sums, np.nan), where=space_counts[:, None, None] > 0)
    return result, audit, space_means
