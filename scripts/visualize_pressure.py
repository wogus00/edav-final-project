"""Draw an aggregate pressure heatmap or a private 10 Hz tracking GIF."""

import argparse
import json
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle

from pressing_data import (
    EDITIONS, ENGAGEMENT_COLUMNS, FRAME_RATE, POSSESSION_COLUMNS, PRESS_TYPES,
    access_shares, arrival_advantage, local_file, open_binary, pitch_grid, positions, read_events,
    read_tracking, restart,
)


CLIPS = EDITIONS.parents[2] / "outputs" / "pressure_clips"


def pitch(axis, length, width):
    axis.add_patch(Rectangle((-length / 2, -width / 2), length, width, fill=False, color="0.42"))
    axis.plot([0, 0], [-width / 2, width / 2], color="0.55", linewidth=0.8)
    axis.add_patch(Circle((0, 0), 9.15, fill=False, color="0.55", linewidth=0.8))
    axis.set(aspect="equal", xlim=(-length / 2, length / 2), ylim=(-width / 2, width / 2))
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("Initial attacking direction →")


def season_heatmap(data, destination):
    """Summarize recorded pressure and geometric proximity on a normalized pitch."""
    x = (data["opponent_x"] - 0.5) * 105
    y = (data["opponent_y"] - 0.5) * 68
    x_edges, y_edges = np.linspace(-52.5, 52.5, 19), np.linspace(-34, 34, 13)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    layers = (
        (data["press"] * 100, "Recorded pressure at reception (%)"),
        (data["proximity_at_reception"], "Mean pre-reception proximity index"),
    )
    for axis, (values, title) in zip(axes, layers):
        valid = x.notna() & y.notna() & values.notna()
        counts = np.histogram2d(x[valid], y[valid], bins=(x_edges, y_edges))[0]
        sums = np.histogram2d(x[valid], y[valid], bins=(x_edges, y_edges), weights=values[valid])[0]
        averages = np.divide(sums, counts, out=np.full_like(counts, np.nan), where=counts >= 25)
        axis.set_facecolor("#eeeeee")
        image = axis.pcolormesh(x_edges, y_edges, averages.T, cmap="magma", vmin=0, vmax=100)
        pitch(axis, 105, 68)
        axis.set_title(title)
        fig.colorbar(image, ax=axis, shrink=0.67, ticks=np.arange(0, 101, 25))
    fig.suptitle("NWSL pressure by reception location\nGray cells contain fewer than 25 eligible receptions")
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def space_change_heatmap(space, coverage, destination):
    """Compare within-match spatial change by pressure at reception, with equal match weights."""
    common = np.isfinite(space).all(axis=(1, 2, 3))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    if common.sum() >= 5:
        without, with_pressure = space[common].mean(axis=0)
        counts = coverage.loc[common, ["space_no_press", "space_press"]].sum()
        layers = (with_pressure, without, with_pressure - without)
        titles = (f"Recorded pressure · n={counts['space_press']:,}",
                  f"No pressure at reception · n={counts['space_no_press']:,}", "Pressure minus no pressure")
        scale = max(0.1, max(np.abs(layer).max() for layer in layers))
        for axis, layer, title in zip(axes, layers, titles):
            image = axis.imshow(layer, origin="lower", extent=(-52.5, 52.5, -34, 34),
                                cmap="RdBu_r", vmin=-scale, vmax=scale)
            pitch(axis, 105, 68)
            axis.set_title(title, fontsize=10)
        fig.colorbar(image, ax=list(axes), shrink=0.7, label="Change in defensive arrival advantage (seconds)")
        fig.suptitle(f"How pitch access changed around reception\n"
                     f"0.5 s after vs. 0.1 s before · {common.sum()} matches · equal match weights")
    else:
        for axis in axes:
            axis.set_axis_off()
        fig.suptitle("Insufficient matches with tracking in both pressure groups")
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def select_reception(possessions, engagements, period, frame):
    eligible = [row for row in possessions.itertuples(index=False) if not restart(row)]
    if frame is not None:
        matches = [row for row in eligible if row.period == period and row.frame_start == frame]
        if len(matches) != 1:
            raise ValueError("Choose a period and frame that uniquely identify an open-play reception.")
        return matches[0]

    targets = {(row.period, row.event_id): row for row in eligible}
    active = []
    for event in engagements.itertuples(index=False):
        key = (event.period, event.associated_player_possession_event_id)
        row = targets.get(key)
        if (
            row is not None and event.event_subtype in PRESS_TYPES and event.team_id != row.team_id
            and event.frame_start <= row.frame_start < event.frame_end
        ):
            active.append(row)
    if not active:
        raise ValueError("This match has no eligible reception with recorded pressure.")
    return min(active, key=lambda row: (row.period, row.frame_start, row.event_id))


def clip_data(root, match_id, period, frame, before, after):
    folder = root / str(match_id)
    names = ("match.json", "tracking.jsonl", "player_possessions.csv", "on_ball_engagements.csv")
    files = {name: local_file(folder, name) for name in names}
    if not all(files.values()):
        raise ValueError(f"Required v3 files are missing under {folder}.")
    with open_binary(files["match.json"]) as source:
        metadata = json.load(source)
    if metadata["id"] != match_id:
        raise ValueError("Match metadata does not match the selected directory.")
    possessions = read_events(files["player_possessions.csv"], POSSESSION_COLUMNS, match_id)
    engagements = read_events(files["on_ball_engagements.csv"], ENGAGEMENT_COLUMNS, match_id)
    event = select_reception(possessions, engagements, period, frame)
    bounds = next(item for item in metadata["match_periods"] if item["period"] == event.period)
    start = max(bounds["start_frame"], event.frame_start - round(before * FRAME_RATE))
    end = min(bounds["end_frame"], event.frame_start + round(after * FRAME_RATE))
    numbers = list(range(start, end + 1))
    if len(numbers) < 2:
        raise ValueError("The selected window must contain at least two frames in the same period.")
    tracking = read_tracking(files["tracking.jsonl"], {number: {event.period} for number in numbers})
    if not tracking:
        raise ValueError("No tracking frames were found in this clip.")

    home = metadata["home_team"]["id"]
    home_side = metadata["home_team_side"][event.period - 1]
    if home_side not in {"left_to_right", "right_to_left"}:
        raise ValueError("Attack direction is missing for this period.")
    direction = 1 if (home == event.team_id) == (home_side == "left_to_right") else -1
    by_team = {
        side: {player["id"] for player in metadata["players"]
               if (player["team_id"] == event.team_id) == (side == "attack")}
        for side in ("attack", "defense")
    }
    clip = []
    for number in numbers:
        tracking_row = tracking.get((event.period, number))
        attack = positions(tracking_row, by_team["attack"], direction, detected_only=False)
        defense = positions(tracking_row, by_team["defense"], direction, detected_only=False)
        ball = (tracking_row.get("ball_data") or {}) if tracking_row else {}
        xy = (ball.get("x"), ball.get("y"))
        ball_position = tuple(value * direction for value in xy) if all(
            value is not None and math.isfinite(value) for value in xy
        ) else None
        clip.append((attack, defense, ball_position))
    seconds = (np.asarray(numbers) - event.frame_start) / FRAME_RATE
    return metadata, event, seconds, clip, event.x_start


def clip_access(grid, seconds, clip, reception_x):
    visible = [index for index, (attack, defense, _) in enumerate(clip) if min(len(attack), len(defense)) >= 7]
    if not visible:
        raise ValueError("No clip frames contain at least seven located players from each side.")
    attackers = set.intersection(*(set(clip[index][0]) for index in visible))
    defenders = set.intersection(*(set(clip[index][1]) for index in visible))
    if min(len(attackers), len(defenders)) < 7:
        raise ValueError("Too few players are tracked consistently. Try a shorter clip around the reception.")
    fields = np.full((len(clip), *grid.shape[:2]), np.nan)
    for index in visible:
        attack, defense, _ = clip[index]
        fields[index] = arrival_advantage(grid, [attack[pid] for pid in sorted(attackers)],
                                         [defense[pid] for pid in sorted(defenders)])
    earlier = [index for index in visible if seconds[index] < 0]
    reference = earlier[-1] if earlier else visible[0]
    defensive_share = np.full(len(clip), np.nan)
    forward_share = np.full(len(clip), np.nan)
    defensive_share[visible], forward_share[visible] = access_shares(fields[visible], grid, reception_x)
    return fields, reference, defensive_share, forward_share


def write_gif(metadata, seconds, clip, reception_x, destination):
    length, width = float(metadata["pitch_length"]), float(metadata["pitch_width"])
    grid = pitch_grid(length, width, (36, 54))
    fields, reference, defensive_share, forward_share = clip_access(grid, seconds, clip, reception_x)
    empty_field = np.full(grid.shape[:2], np.nan)
    fig = plt.figure(figsize=(10, 6), layout="constrained")
    layout = fig.add_gridspec(2, 2, height_ratios=[3, 1])
    left, right = fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1])
    timeline = fig.add_subplot(layout[1, :])
    title = fig.suptitle("Pitch access · private tracking review")
    options = {"origin": "lower", "extent": (-length / 2, length / 2, -width / 2, width / 2), "cmap": "RdBu_r"}
    current = left.imshow(empty_field, vmin=-3, vmax=3, **options)
    change = right.imshow(empty_field, vmin=-1.5, vmax=1.5, **options)
    fig.colorbar(current, ax=left, orientation="horizontal", label="Seconds · blue favors attack, red favors defense")
    fig.colorbar(change, ax=right, orientation="horizontal", label="Seconds gained by either side · same cells")
    left.set_title("Arrival advantage across the pitch")
    right.set_title(f"Change since {seconds[reference]:+.1f} s")
    for axis in (left, right):
        pitch(axis, length, width)
        if math.isfinite(reception_x):
            axis.axvline(reception_x, color="0.35", linewidth=0.8, linestyle=":")
    ball = left.scatter([], [], color="white", edgecolors="black", s=24, label="Ball", zorder=4)
    timeline.axvline(0, color="0.6", linewidth=0.8, linestyle="--")
    defense_line, = timeline.plot([], [], color="#b33a32", linewidth=2, label="Defensive share of whole pitch")
    attack_line, = timeline.plot([], [], color="#2a5589", linewidth=2, label="Attacking share ahead of reception")
    timeline.set(xlim=(seconds[0], seconds[-1]), ylim=(0, 100), ylabel="Area (%)",
                 xlabel="Seconds from reception (10 Hz)")
    timeline.legend(loc="upper left", ncols=2, frameon=False, fontsize=8)

    def update(index):
        _, _, ball_position = clip[index]
        ball.set_offsets(np.asarray([ball_position] if ball_position is not None else []).reshape(-1, 2))
        current.set_data(fields[index])
        change.set_data(fields[index] - fields[reference])
        defense_line.set_data(seconds[:index + 1], defensive_share[:index + 1])
        attack_line.set_data(seconds[:index + 1], forward_share[:index + 1])
        availability = "" if np.isfinite(defensive_share[index]) else " · tracking unavailable"
        title.set_text(f"Pitch access · {seconds[index]:+.1f} s{availability}")

    animation = FuncAnimation(fig, update, frames=len(clip), interval=1000 / FRAME_RATE)
    try:
        animation.save(destination, writer=PillowWriter(fps=FRAME_RATE), dpi=100)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=int, required=True, help="Match ID under data/nwsl/1093.")
    parser.add_argument("--period", type=int, help="Period for an exact reception.")
    parser.add_argument("--frame", type=int, help="Exact reception frame from private_label_audit.csv.")
    parser.add_argument("--before", type=float, default=2, help="Seconds before reception, from 0 to 10.")
    parser.add_argument("--after", type=float, default=5, help="Seconds after reception, from 0 to 10.")
    args = parser.parse_args()
    if (args.period is None) != (args.frame is None):
        parser.error("--period and --frame must be provided together.")
    if not all(0 <= seconds <= 10 for seconds in (args.before, args.after)):
        parser.error("Clip durations must be between 0 and 10 seconds.")

    try:
        metadata, event, seconds, clip, reception_x = clip_data(
            EDITIONS, args.match, args.period, args.frame, args.before, args.after,
        )
    except ValueError as error:
        parser.error(str(error))
    CLIPS.parent.mkdir(mode=0o700, exist_ok=True)
    CLIPS.mkdir(mode=0o700, exist_ok=True)
    destination = CLIPS / f"space_{args.match}_period_{event.period}_frame_{event.frame_start}.gif"
    try:
        write_gif(metadata, seconds, clip, reception_x, destination)
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved {len(clip)} frames at {FRAME_RATE} fps to {destination}.")


if __name__ == "__main__":
    main()
