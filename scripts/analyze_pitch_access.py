"""Measure the incremental value of pitch access and compare shifts around receptions."""

from pathlib import Path

import numpy as np
import pandas as pd

from model_pressing import (
    BOOTSTRAPS, FEATURES, OUTCOMES, chronological_split, errors, fit, load_opportunities,
    match_interval, model_rows, probabilities, save_figure, validation_score,
)
from matplotlib import pyplot as plt

from pressing_data import GEOMETRY_COLUMNS


OUTPUT = Path(__file__).resolve().parent.parent / "outputs" / "report_figures"
PITCH_FEATURES = ("defensive_pitch_share", "attacking_forward_share")
ABLATION_MODELS = {
    "events": FEATURES["context_and_pressure"],
    "local_geometry": [key for key in FEATURES["tracking"] if key not in PITCH_FEATURES],
    "pitch_access": FEATURES["tracking"],
}
MODEL_STEPS = (
    ("events", "local_geometry", "Add local geometry"),
    ("local_geometry", "pitch_access", "Add pitch-wide access"),
)
X, Y = np.arange(-25, 41, 5), np.arange(-20, 56, 5)
GRID = np.stack(np.meshgrid(X, Y), axis=-1)
NEAR = np.linalg.norm(GRID, axis=-1) <= 15
ACROSS = (np.abs(GRID[..., 0]) <= 15) & (GRID[..., 1] >= 25) & (GRID[..., 1] <= 40)
REGIONS = ("Near reception", "Across the pitch", "Near minus across")
CONTEXT = ("zone", "corridor", "distance_band", "covered", "lane_band")
MIN_GROUP_RECEPTIONS = 10
MIN_GROUP_MATCHES = 5
OUTCOME_NAMES = {"regain": "Defensive regain", "escape": "Attacking escape", "neither": "Neither outcome"}


def ablation(data):
    rows = model_rows(data).dropna(subset=list(GEOMETRY_COLUMNS))
    train, validation, test = [rows.loc[rows["match_id"].isin(ids)] for ids in chronological_split(data)]
    development = pd.concat([train, validation])
    losses, scores, changes = {}, [], []
    for name, columns in ABLATION_MODELS.items():
        regularization = min((0.1, 1.0, 10.0), key=lambda c: validation_score(train, validation, columns, c))
        prediction = probabilities(fit(development, columns, regularization), test, columns)
        losses[name] = errors(test, prediction)
        for outcome in OUTCOMES[:2]:
            scores.append({"model": name, "outcome": outcome, "brier": losses[name][outcome].mean(),
                           "C": regularization, "test_receptions": len(test), "test_matches": test["match_id"].nunique()})
    for earlier, later, label in MODEL_STEPS:
        paired = losses[earlier] - losses[later]
        for outcome in OUTCOMES[:2]:
            mean = paired[outcome].mean()
            low, high = match_interval(test, paired[outcome])
            changes.append({"step": label, "outcome": outcome, "brier_improvement": mean,
                            "low": low, "high": high,
                            "relative_improvement_pct": 100 * mean / losses[earlier][outcome].mean()})
    return pd.DataFrame(scores), pd.DataFrame(changes)


def region_mean(fields, mask):
    samples = fields[:, mask]
    counts = np.isfinite(samples).sum(axis=1)
    return np.divide(np.nansum(samples, axis=1, dtype=float), counts,
                     out=np.full(len(fields), np.nan), where=counts >= 5)


def prepare_spatial_rows(data):
    keep = ["match_id", "press", "outcome_5s", "zone", "opponent_y", "nearest_defender_m",
            "covered", "open_lane_share", "reception_access_change"]
    rows = data[keep].dropna().reset_index(drop=True)
    if rows.empty:
        raise ValueError("No paired tracking is available for the spatial analysis.")
    fields = np.stack(rows.pop("reception_access_change"))
    near, across = region_mean(fields, NEAR), region_mean(fields, ACROSS)
    available = np.isfinite(near) & np.isfinite(across)
    rows = rows.loc[available].reset_index(drop=True)
    rows["corridor"] = np.digitize((rows["opponent_y"] - 0.5).abs(), [1 / 6, 1 / 3])
    rows["distance_band"] = np.digitize(rows["nearest_defender_m"], [3, 6])
    rows["lane_band"] = np.digitize(rows["open_lane_share"], [1 / 3, 2 / 3])
    values = np.column_stack((near, across, near - across))[available]
    return rows, fields[available], values


def overlap_difference(sums, counts):
    """Average within-stratum pressure differences with smaller-group weights."""
    means = np.divide(sums, counts[..., None], out=np.zeros_like(sums), where=counts[..., None] > 0)
    weights = counts.min(axis=-1)
    differences = means[..., 1, :] - means[..., 0, :]
    return (differences * weights[..., None]).sum(axis=-2) / weights.sum(axis=-1)[..., None]


def spatial_outcome(rows, fields, values, match_ids, draws, outcome):
    group = rows.loc[rows["outcome_5s"].eq(outcome)]
    grid_sums, grid_weights = np.zeros(GRID.shape[:2]), np.zeros(GRID.shape[:2])
    match_sums, match_counts = [], []
    used = []
    for _, stratum in group.groupby(list(CONTEXT), observed=True, sort=False):
        by_press = [stratum.loc[stratum["press"].eq(value)] for value in (0, 1)]
        if any(len(part) < MIN_GROUP_RECEPTIONS or part["match_id"].nunique() < MIN_GROUP_MATCHES for part in by_press):
            continue
        counts = np.zeros((len(match_ids), 2))
        sums = np.zeros((len(match_ids), 2, len(REGIONS)))
        cell_counts, cell_means = [], []
        for pressure, part in enumerate(by_press):
            indices = part.index.to_numpy()
            positions = match_ids.searchsorted(part["match_id"])
            np.add.at(counts[:, pressure], positions, 1)
            np.add.at(sums[:, pressure], positions, values[indices])
            cells = fields[indices]
            observed = np.isfinite(cells).sum(axis=0)
            cell_counts.append(observed)
            cell_means.append(np.divide(np.nansum(cells, axis=0, dtype=float), observed,
                                        out=np.zeros_like(grid_sums), where=observed > 0))
        weights = np.minimum(*cell_counts)
        weights[weights < 5] = 0
        grid_sums += weights * (cell_means[1] - cell_means[0])
        grid_weights += weights
        match_sums.append(sums)
        match_counts.append(counts)
        used.append(stratum)

    if not used:
        raise ValueError(f"Insufficient common support for {outcome}.")
    sums = np.stack(match_sums, axis=1)
    counts = np.stack(match_counts, axis=1)
    estimate = overlap_difference(sums.sum(axis=0), counts.sum(axis=0))
    boot_sums = (draws @ sums.reshape(len(match_ids), -1)).reshape(-1, *sums.shape[1:])
    boot_counts = (draws @ counts.reshape(len(match_ids), -1)).reshape(-1, *counts.shape[1:])
    supported = boot_counts.min(axis=-1).sum(axis=1) > 0
    bounds = np.quantile(overlap_difference(boot_sums[supported], boot_counts[supported]), [0.025, 0.975], axis=0)
    included = pd.concat(used)
    metadata = {
        "outcome": outcome, "available_receptions": len(group), "strata": len(used),
        "matches": included["match_id"].nunique(), "pressure_receptions": int(included["press"].sum()),
        "comparison_receptions": int(included["press"].eq(0).sum()),
        "overlap_receptions_per_group": int(counts.sum(axis=0).min(axis=-1).sum()),
    }
    summary = [
        {**metadata, "region": region, "difference_seconds": mean, "low": low, "high": high}
        for region, mean, low, high in zip(REGIONS, estimate, *bounds)
    ]
    cell_effect = np.divide(grid_sums, grid_weights, out=np.full_like(grid_sums, np.nan), where=grid_weights >= 50)
    return summary, cell_effect, grid_weights


def spatial_analysis(data):
    rows, fields, values = prepare_spatial_rows(data)
    matches = np.sort(data["match_id"].unique())
    weights = np.full(len(matches), 1 / len(matches))
    draws = np.random.default_rng(2027).multinomial(len(matches), weights, size=BOOTSTRAPS)
    summaries, cells = [], []
    for outcome in OUTCOMES:
        summary, field, support = spatial_outcome(rows, fields, values, matches, draws, outcome)
        summaries.extend(summary)
        cells.append(pd.DataFrame({
            "outcome": outcome, "forward_m": GRID[..., 0].ravel(), "across_m": GRID[..., 1].ravel(),
            "difference_seconds": field.ravel(), "overlap_receptions_per_group": support.ravel().astype(int),
        }))
    return pd.DataFrame(summaries), pd.concat(cells, ignore_index=True)


def ablation_figure(scores, changes):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout="constrained", sharey=True)
    plotted = changes[["low", "high"]].to_numpy() * 1000
    xlim = (min(-0.35, plotted.min() - .35), plotted.max() + 1.5)
    for ax, outcome in zip(axes, OUTCOMES[:2]):
        rows = changes.loc[changes["outcome"].eq(outcome)]
        ax.axvline(0, color="0.55", linewidth=.8)
        for y, row in enumerate(rows.itertuples(index=False)):
            color = ("#315879", "#008578")[y]
            ax.hlines(y, row.low * 1000, row.high * 1000, color=color, linewidth=2)
            ax.plot(row.brier_improvement * 1000, y, "o", color=color)
            ax.annotate(f"{row.brier_improvement * 1000:+.2f}", (row.high * 1000, y),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=color)
        ax.set(xlim=xlim, ylim=(1.55, -.55), yticks=range(2), yticklabels=rows["step"],
               title=OUTCOME_NAMES[outcome], xlabel="Brier error reduction × 1,000")
        ax.grid(axis="x", color="#e1e7ed", linewidth=.8)
        ax.set_axisbelow(True)
    n = scores["test_receptions"].iloc[0]
    fig.suptitle(f"What does pitch-wide access add?\n{n:,} held-out receptions · paired 95% match bootstrap intervals")
    save_figure(fig, OUTPUT, "pitch_access_ablation")


def spatial_figure(summary, cells):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.5), layout="constrained", sharey=True)
    scale = max(0.05, cells["difference_seconds"].abs().max())
    extent = (X[0] - 2.5, X[-1] + 2.5, Y[0] - 2.5, Y[-1] + 2.5)
    for ax, outcome in zip(axes, OUTCOMES):
        data = cells.loc[cells["outcome"].eq(outcome)]
        field = data.pivot(index="across_m", columns="forward_m", values="difference_seconds").to_numpy()
        image = ax.imshow(field, origin="lower", extent=extent, cmap="RdBu_r", vmin=-scale, vmax=scale)
        ax.set_facecolor("#dedede")
        ax.axhline(0, color="0.35", linestyle=":", linewidth=.7)
        ax.axvline(0, color="0.35", linestyle=":", linewidth=.7)
        ax.plot(0, 0, marker="o", color="white", markeredgecolor="black", markersize=4)
        groups = summary.loc[summary["outcome"].eq(outcome)].iloc[0]
        ax.set(title=f"{OUTCOME_NAMES[outcome]}\n{groups['overlap_receptions_per_group']:,} overlap per group",
               xlabel="Meters along attack")
    axes[0].set_ylabel("Meters toward far touchline")
    fig.colorbar(image, ax=list(axes), shrink=.72, label="Difference in defensive arrival advantage (s)")
    fig.suptitle("Where space shifted from −0.1 to +0.5 s\nRecorded pressure minus no recorded pressure · gray shows limited overlap")
    save_figure(fig, OUTPUT, "ball_relative_space_change")


def region_figure(summary):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7), layout="constrained", sharey=True)
    extent = max(.03, summary[["low", "high"]].abs().max().max()) * 1.18
    for ax, outcome in zip(axes, OUTCOMES):
        ax.axvline(0, color=".55", linewidth=.8)
        rows = summary.loc[summary["outcome"].eq(outcome)]
        for y, row in enumerate(rows.itertuples(index=False)):
            color = ("#9b4b37", "#316686", "#45445f")[y]
            ax.hlines(y, row.low, row.high, color=color, linewidth=2)
            ax.plot(row.difference_seconds, y, "o", color=color)
        ax.set(title=OUTCOME_NAMES[outcome], xlim=(-extent, extent), ylim=(2.55, -.55),
               xlabel="Defensive advantage (s)", yticks=range(len(REGIONS)), yticklabels=REGIONS)
        ax.grid(axis="x", color="#e1e7ed", linewidth=.8)
        ax.set_axisbelow(True)
    fig.suptitle("Space changes near and across from the ball\nPressure minus comparison · 95% match bootstrap intervals")
    save_figure(fig, OUTPUT, "near_across_space_change")


def main():
    data, _, _ = load_opportunities(reception_grid=GRID)
    scores, improvements = ablation(data)
    regions, cells = spatial_analysis(data)
    OUTPUT.parent.mkdir(mode=0o700, exist_ok=True)
    OUTPUT.mkdir(mode=0o700, exist_ok=True)
    for name, table in {
        "pitch_access_ablation_scores": scores, "pitch_access_ablation_changes": improvements,
        "ball_relative_space_cells": cells, "near_across_space_summary": regions,
    }.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    ablation_figure(scores, improvements)
    spatial_figure(regions, cells)
    region_figure(regions)
    print(f"Saved ablation and spatial comparisons to {OUTPUT}.", flush=True)


if __name__ == "__main__":
    main()
