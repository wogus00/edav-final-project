"""Analyze pressure at reception in the 160 complete NWSL 2025 v3 matches."""

import argparse

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pressing_data import EDITIONS, GEOMETRY_COLUMNS, WINDOWS, build_match, complete_matches

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from visualize_pressure import season_heatmap, space_change_heatmap


OUTPUT = EDITIONS.parents[2] / "outputs" / "modeling"
OUTCOMES = ("regain", "escape", "neither")
CONTEXT = ["opponent_x", "opponent_y", "minute", "score_difference"]
FEATURES = {
    "context": CONTEXT,
    "context_and_pressure": CONTEXT + ["press"],
    "tracking": CONTEXT + ["press", *GEOMETRY_COLUMNS, "press_x_open_lane_share"],
}
ZONES = ("Defensive third", "Middle third", "Attacking third")
BOOTSTRAPS = 1000
MIN_PROFILE_PRESSURES = 50
MIN_MATCHES = 5


def load_opportunities(*, reception_grid=None):
    matches = complete_matches()
    if len(matches) != 160:
        raise SystemExit(f"Expected 160 complete v3 matches under {EDITIONS}; found {len(matches)}.")
    rows, audits, space = [], [], []
    for index, files in enumerate(matches, start=1):
        print(f"Reading match {files['match.json'].parent.name} ({index}/{len(matches)})", flush=True)
        opportunities, audit, match_space = build_match(files, reception_grid=reception_grid)
        rows.extend(opportunities)
        audits.append(audit)
        space.append(match_space)
    data = pd.DataFrame(rows)
    data["date"] = pd.to_datetime(data["date"], utc=True)
    geometry = [*GEOMETRY_COLUMNS, *(f"detected_{key}" for key in GEOMETRY_COLUMNS)]
    data = data.reindex(columns=data.columns.union(geometry, sort=False))
    return data, pd.DataFrame(audits), np.stack(space)


def model_rows(data, window=5, *, narrow=False, detected=False, first=False):
    rows = data.copy()
    if first:
        rows = rows.loc[rows["first_possession"]].copy()
    if narrow:
        rows["press"] = rows["narrow_press"]
    if detected:
        for column in GEOMETRY_COLUMNS:
            rows[column] = rows[f"detected_{column}"]
    rows["outcome"] = rows[f"outcome_{window}s"]
    rows["press_x_open_lane_share"] = rows["press"] * rows["open_lane_share"]
    return rows.dropna(subset=["outcome", *CONTEXT])


def chronological_split(data):
    matches = data[["match_id", "date"]].drop_duplicates().sort_values(["date", "match_id"])
    if len(matches) != 160 or matches["date"].isna().any():
        raise ValueError("The chronological split requires 160 matches with valid kickoff times.")
    return tuple(matches["match_id"].iloc[start:end] for start, end in ((0, 96), (96, 128), (128, 160)))


def fit(rows, columns, regularization):
    if set(rows["outcome"]) != set(OUTCOMES):
        raise ValueError("Model training requires at least one event of each outcome.")
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, max_iter=1000))
    return pipeline.fit(rows[columns], rows["outcome"])


def probabilities(pipeline, rows, columns):
    return pd.DataFrame(pipeline.predict_proba(rows[columns]), index=rows.index,
                        columns=pipeline.classes_)[list(OUTCOMES)]


def errors(rows, predicted):
    return pd.DataFrame({
        outcome: (predicted[outcome] - rows["outcome"].eq(outcome)) ** 2
        for outcome in OUTCOMES[:2]
    }, index=rows.index)


def validation_score(training, validation, columns, regularization):
    model = fit(training, columns, regularization)
    return errors(validation, probabilities(model, validation, columns)).to_numpy().mean()


def match_interval(rows, values):
    """Percentile bootstrap of an opportunity-weighted mean, resampling whole matches."""
    frame = pd.DataFrame({"match_id": rows["match_id"], "value": values}).dropna()
    per_match = frame.groupby("match_id")["value"].agg(["sum", "size"]).to_numpy()
    if len(per_match) < 2:
        return np.nan, np.nan
    draw = np.random.default_rng(2027).integers(0, len(per_match), size=(BOOTSTRAPS, len(per_match)))
    totals = per_match[draw].sum(axis=1)
    return tuple(np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]))


def evaluation_rows(test, predicted, name, regularization):
    losses = errors(test, predicted)
    output = []
    for outcome in OUTCOMES[:2]:
        low, high = match_interval(test, losses[outcome])
        output.append({
            "model": name, "outcome": outcome, "C": regularization,
            "test_matches": test["match_id"].nunique(), "test_opportunities": len(test),
            "brier": losses[outcome].mean(), "low": low, "high": high,
            "observed_rate": test["outcome"].eq(outcome).mean(),
            "mean_prediction": predicted[outcome].mean(),
        })
    return output


def evaluate(rows, split):
    train_ids, validation_ids, test_ids = split
    comparable = rows.dropna(subset=list(GEOMETRY_COLUMNS))
    train, validation, test = [comparable.loc[comparable["match_id"].isin(ids)] for ids in split]
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("Tracking coverage is too low to fit all three chronological partitions.")
    development = pd.concat([train, validation])
    fitted, test_predictions, metrics = {}, {}, []
    for name, columns in FEATURES.items():
        candidates = (0.1, 1.0, 10.0)
        regularization = min(candidates, key=lambda c: validation_score(train, validation, columns, c))
        model = fit(development, columns, regularization)
        predicted = probabilities(model, test, columns)
        fitted[name] = (model, regularization)
        test_predictions[name] = predicted
        metrics.extend(evaluation_rows(test, predicted, name, regularization))
    event_only = FEATURES["context_and_pressure"]
    regularization = fitted["context_and_pressure"][1]
    all_event_test = rows.loc[rows["match_id"].isin(test_ids)]
    event_model = fit(rows.loc[rows["match_id"].isin([*train_ids, *validation_ids])], event_only, regularization)
    event_preds = probabilities(event_model, all_event_test, event_only)
    metrics.extend(evaluation_rows(all_event_test, event_preds, "context_and_pressure_all_events", regularization))
    return test, fitted, test_predictions, pd.DataFrame(metrics)


def enough_overlap(group):
    return all(
        len(subset := group.loc[group["press"].eq(value)]) >= 25
        and subset["match_id"].nunique() >= MIN_MATCHES
        for value in (0, 1)
    )


def tradeoffs(rows, model):
    """Standardize both pressure states over held-out opportunities in supported contexts."""
    columns = FEATURES["tracking"]
    with_pressure = probabilities(model, rows.assign(press=1, press_x_open_lane_share=rows["open_lane_share"]), columns)
    without_pressure = probabilities(model, rows.assign(press=0, press_x_open_lane_share=0), columns)
    differences = (with_pressure - without_pressure) * 100
    results = []
    for (zone, covered), group in rows.groupby(["zone", "covered"]):
        if not enough_overlap(group):
            continue
        press_count = int(group["press"].sum())
        result = {
            "zone": zone, "covered": bool(covered), "opportunities": len(group),
            "press": press_count, "no_press": len(group) - press_count, "matches": group["match_id"].nunique(),
        }
        delta = differences.loc[group.index]
        for key, values in {
            "extra_regains": delta["regain"],
            "extra_escapes": delta["escape"],
            "net_value": delta["regain"] - delta["escape"],
            "net_value_half_escape_cost": delta["regain"] - 0.5 * delta["escape"],
            "net_value_double_escape_cost": delta["regain"] - 2 * delta["escape"],
        }.items():
            result[key] = values.mean()
            result[f"{key}_low"], result[f"{key}_high"] = match_interval(group, values)
        results.append(result)
    return pd.DataFrame(results)


def sensitivities(data, split, regularization):
    specs = [
        ("three_seconds", 3, {}),
        ("eight_seconds", 8, {}),
        ("narrow_press", 5, {"narrow": True}),
        ("detected_only", 5, {"detected": True}),
        ("first_possession_only", 5, {"first": True}),
    ]
    results = []
    for name, window, filters in specs:
        rows = model_rows(data, window, **filters).dropna(subset=list(GEOMETRY_COLUMNS))
        development = rows.loc[rows["match_id"].isin([*split[0], *split[1]])]
        test = rows.loc[rows["match_id"].isin(split[2])]
        if set(development["outcome"]) != set(OUTCOMES) or test.empty:
            results.append(pd.DataFrame([{"analysis": name, "status": "insufficient coverage"}]))
            continue
        model = fit(development, FEATURES["tracking"], regularization)
        summary = tradeoffs(test, model)
        if summary.empty:
            results.append(pd.DataFrame([{"analysis": name, "status": "insufficient overlap"}]))
        else:
            results.append(summary.assign(analysis=name, status="estimated"))
    return pd.concat(results, ignore_index=True)


def out_of_fold(rows, regularization):
    columns = FEATURES["tracking"]
    predictions = []
    folds = GroupKFold(n_splits=5)
    for train, test in folds.split(rows, groups=rows["match_id"]):
        training, held_out = rows.iloc[train], rows.iloc[test]
        model = fit(training, columns, regularization)
        predictions.append(probabilities(model, held_out, columns))
    return pd.concat(predictions).reindex(rows.index)


def effectiveness(group):
    output = {"modeled_presses": len(group), "modeled_matches": group["match_id"].nunique()}
    for outcome in OUTCOMES[:2]:
        observed = group["outcome"].eq(outcome)
        expected = group[f"expected_{outcome}"]
        residual = (observed - expected) * 100
        output[f"{outcome}_per_100_presses"] = 100 * observed.mean()
        output[f"expected_{outcome}_per_100_presses"] = 100 * expected.mean()
        output[f"{outcome}_vs_expected"] = residual.mean()
        output[f"{outcome}_vs_expected_low"], output[f"{outcome}_vs_expected_high"] = match_interval(group, residual)
    net = ((group["outcome"].eq("regain") - group["expected_regain"])
           - (group["outcome"].eq("escape") - group["expected_escape"])) * 100
    output["net_vs_expected"] = net.mean()
    output["net_vs_expected_low"], output["net_vs_expected_high"] = match_interval(group, net)
    return output


def press_rates(group, credits):
    frequency = 100 * credits.astype(float)
    low, high = match_interval(group, frequency)
    return {
        "opportunities": len(group), "matches": group["match_id"].nunique(),
        "presses": int(credits.sum()), "presses_per_100": frequency.mean(),
        "frequency_low": low, "frequency_high": high,
    }


def season_profiles(data, comparable, regularization):
    oof = out_of_fold(comparable, regularization).add_prefix("expected_")
    pressed = comparable.join(oof).loc[lambda df: df["press"].eq(1)]
    teams, players, contexts = [], [], []
    for team_id, group in data.groupby("team_id"):
        observed = pressed.loc[pressed["team_id"].eq(team_id)]
        if len(observed) < MIN_PROFILE_PRESSURES or observed["match_id"].nunique() < MIN_MATCHES:
            continue
        teams.append({"team_id": team_id, "team": group["team"].iloc[0],
                      **press_rates(group, group["press"]), **effectiveness(observed)})
        for (zone, covered), context in observed.groupby(["zone", "covered"]):
            if len(context) >= 25 and context["match_id"].nunique() >= MIN_MATCHES:
                contexts.append({"team_id": team_id, "team": group["team"].iloc[0],
                                 "zone": zone, "covered": bool(covered), **effectiveness(context)})
    eligible_players = pressed.groupby("player_id").agg(
        presses=("match_id", "size"), matches=("match_id", "nunique")
    )
    eligible_ids = set(eligible_players.index[
        eligible_players["presses"].ge(MIN_PROFILE_PRESSURES) & eligible_players["matches"].ge(MIN_MATCHES)
    ])
    exposure = data.loc[:, ["match_id", "player_id", "on_pitch"]].explode("on_pitch").dropna(subset=["on_pitch"])
    exposure["defender_id"] = exposure["on_pitch"].map(lambda item: item[0])
    for player_id, group in exposure.loc[exposure["defender_id"].isin(eligible_ids)].groupby("defender_id"):
        observed = pressed.loc[pressed["player_id"].eq(player_id)]
        players.append({"player_id": int(player_id), "player": observed["player"].iloc[0],
                        "teams": " / ".join(sorted(observed["team"].unique())),
                        **press_rates(group, group["player_id"].eq(player_id)), **effectiveness(observed)})
    return pd.DataFrame(teams), pd.DataFrame(players), pd.DataFrame(contexts)


def coaching_candidates(contexts, teams):
    """Surface supported situations for film review, using only aggregate evidence."""
    if contexts.empty or teams.empty:
        return pd.DataFrame()
    candidates = []
    ordered = teams.sort_values("presses_per_100")
    for _, team in ordered.iloc[[0, -1]].drop_duplicates("team_id").iterrows():
        subset = contexts.loc[contexts["team_id"].eq(team["team_id"])]
        for purpose, direction in (("maintain", 1), ("review", -1)):
            supported = subset.loc[subset["net_vs_expected_low"].gt(0) if direction == 1
                                   else subset["net_vs_expected_high"].lt(0)]
            if not supported.empty:
                row = supported.sort_values("net_vs_expected", ascending=direction == -1).iloc[0]
                candidates.append({**row.to_dict(), "purpose": purpose,
                                   "team_presses_per_100": team["presses_per_100"]})
    return pd.DataFrame(candidates)


def lane_summary(data):
    with_followup = data.dropna(subset=["lanes_observed"]) if "lanes_observed" in data else data.iloc[0:0]
    results = []
    for (zone, covered, press), group in with_followup.groupby(["zone", "covered", "press"]):
        if len(group) < 25 or group["match_id"].nunique() < MIN_MATCHES:
            continue
        result = {"zone": zone, "covered": bool(covered), "press": bool(press),
                  "opportunities": len(group), "matches": group["match_id"].nunique()}
        for event, denominator in (("closed", "initially_open"), ("opened", "initially_covered")):
            eligible = group.loc[group[f"lanes_{denominator}"].gt(0)]
            values = 100 * eligible[f"lanes_{event}"] / eligible[f"lanes_{denominator}"]
            result[f"pct_{event}_per_reception"] = values.mean()
            result[f"pct_{event}_low"], result[f"pct_{event}_high"] = match_interval(eligible, values)
        results.append(result)
    return pd.DataFrame(results)


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def calibration_figure(test, predictions, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, outcome in zip(axes, OUTCOMES[:2]):
        axis.plot([0, 1], [0, 1], color="0.7", linestyle="--", label="Perfect calibration")
        for name, predicted in predictions.items():
            observed, expected = calibration_curve(test["outcome"].eq(outcome), predicted[outcome],
                                                  n_bins=8, strategy="quantile")
            axis.plot(expected, observed, "o-", label=name.replace("_", " "))
        axis.set(title=outcome.title(), xlabel="Predicted probability", ylabel="Observed frequency")
    axes[1].legend(frameon=False, fontsize=8)
    save_figure(fig, output, "heldout_calibration")


def tradeoff_figure(summary, output):
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for covered, group in summary.groupby("covered"):
        color = "#16846d" if covered else "#6b548d"
        for row in group.itertuples(index=False):
            ax.scatter(row.extra_escapes, row.extra_regains, color=color)
            ax.hlines(row.extra_regains, row.extra_escapes_low, row.extra_escapes_high, color=color)
            ax.vlines(row.extra_escapes, row.extra_regains_low, row.extra_regains_high, color=color)
            ax.annotate(f"{row.zone} · n={row.opportunities}", (row.extra_escapes, row.extra_regains),
                        xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.scatter([], [], color=color, label="Goal-side support" if covered else "No goal-side support")
    ax.axhline(0, color="0.65", linewidth=0.8)
    ax.axvline(0, color="0.65", linewidth=0.8)
    ax.set(xlabel="Extra escapes per 100 opportunities", ylabel="Extra regains per 100 opportunities",
           title="Pressure at reception by pitch zone and support")
    ax.legend(frameon=False)
    save_figure(fig, output, "press_tradeoff")


def team_figure(teams, output):
    if teams.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.axhline(0, color="0.6", linewidth=0.8)
    for row in teams.itertuples(index=False):
        ax.scatter(row.presses_per_100, row.net_vs_expected, color="#245c82")
        ax.vlines(row.presses_per_100, row.net_vs_expected_low, row.net_vs_expected_high, color="#245c82")
        ax.hlines(row.net_vs_expected, row.frequency_low, row.frequency_high, color="#245c82")
        ax.annotate(row.team, (row.presses_per_100, row.net_vs_expected), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Presses per 100 opposition opportunities",
           ylabel="Net regains above league expectation per 100 presses",
           title="Press frequency and adjusted effectiveness")
    save_figure(fig, output, "team_press_profiles")


def lane_figure(summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1.4]})
    carrier, receiver, presser = (4, 10), (25, 18), (7, 8)
    for axis, support, title in zip(axes[:2], [(17, 5), (15, 14)], ["Escape route open", "Teammate blocks the lane"]):
        axis.add_patch(Rectangle((0, 0), 32, 24, fill=False, color="0.7"))
        axis.plot([carrier[0], receiver[0]], [carrier[1], receiver[1]], "--", color="#245c82")
        axis.scatter(*zip(carrier, receiver), color="#245c82", label="Attack", zorder=3)
        axis.scatter(*zip(presser, support), color="#be512e", label="Defense", zorder=3)
        axis.set(xlim=(-1, 33), ylim=(-1, 25), aspect="equal", title=title)
        axis.axis("off")
    axes[0].legend(frameon=False, loc="lower right")
    empirical = axes[2]
    if not summary.empty:
        displayed = summary.loc[summary["press"]].dropna(subset=["pct_closed_per_reception"])
        for covered, group in displayed.groupby("covered"):
            x = np.array([ZONES.index(zone) for zone in group["zone"]]) + (0.09 if covered else -0.09)
            empirical.scatter(x, group["pct_closed_per_reception"],
                              label="Support" if covered else "No support")
            empirical.vlines(x, group["pct_closed_low"], group["pct_closed_high"], color="0.4")
        empirical.set(xticks=range(len(ZONES)), xticklabels=["Defensive", "Middle", "Attacking"],
                      ylabel="Initially open lanes closed (%)", title="Observed pressured receptions")
        if not displayed.empty:
            empirical.legend(frameon=False, fontsize=8)
    else:
        empirical.text(0.5, 0.5, "Insufficient observed lane changes", ha="center", va="center", wrap=True)
        empirical.axis("off")
    fig.suptitle("An escape-route schematic and the first half-second of pressure")
    save_figure(fig, output, "press_coordination")


def audit_sample(data, output):
    audit_columns = ["match_id", "period", "event_id", "frame", "press", "engagers",
                     "decisive_frame", "decisive_reason", "outcome_5s",
                     "geometry_observed", "detected_geometry_observed", *GEOMETRY_COLUMNS]
    groups = data.groupby(["press", "decisive_reason", "outcome_5s"], dropna=False)
    sample = pd.concat([group.sample(n=min(3, len(group)), random_state=2027) for _, group in groups])
    sample[audit_columns].to_csv(output / "private_label_audit.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    data, coverage, space = load_opportunities()
    split = chronological_split(data)
    rows = model_rows(data)
    comparable = rows.dropna(subset=list(GEOMETRY_COLUMNS))
    test, models, predictions, metrics = evaluate(rows, split)
    tracking_model, regularization = models["tracking"]
    main_tradeoff = tradeoffs(test, tracking_model)
    robustness = sensitivities(data, split, regularization)
    teams, players, contexts = season_profiles(data, comparable, regularization)
    lanes = lane_summary(data)
    splits = pd.DataFrame(
        [(int(match_id), partition) for partition, ids in zip(("training", "validation", "test"), split)
         for match_id in ids], columns=["match_id", "partition"]
    )
    per_match = data.groupby("match_id").agg(
        active_press=("press", "sum"),
        outcome_observed=("outcome_5s", "count"),
        geometry_observed=("geometry_observed", "sum"),
        detected_geometry_observed=("detected_geometry_observed", "sum"),
    ).reset_index()
    model_counts = comparable.groupby("match_id").size().rename("modeled_opportunities")
    coverage = coverage.merge(per_match, on="match_id").merge(splits, on="match_id")
    coverage["modeled_opportunities"] = coverage["match_id"].map(model_counts).fillna(0).astype(int)

    OUTPUT.parent.mkdir(mode=0o700, exist_ok=True)
    OUTPUT.mkdir(mode=0o700, exist_ok=True)
    for name, table in {
        "heldout_metrics": metrics, "press_tradeoff": main_tradeoff, "sensitivities": robustness,
        "team_profiles": teams, "player_profiles": players, "team_contexts": contexts,
        "coaching_review": coaching_candidates(contexts, teams), "lane_changes": lanes,
        "private_match_coverage": coverage,
    }.items():
        if len(table.columns) == 0:
            table = pd.DataFrame([{"status": "insufficient coverage or no supported result"}])
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
    audit_sample(data, OUTPUT)
    calibration_figure(test, predictions, OUTPUT)
    tradeoff_figure(main_tradeoff, OUTPUT)
    team_figure(teams, OUTPUT)
    lane_figure(lanes, OUTPUT)
    season_heatmap(data, OUTPUT / "pressure_heatmap.png")
    space_change_heatmap(space, coverage, OUTPUT / "pitch_access_heatmap.png")
    print(f"Saved analysis to {OUTPUT}. {len(data):,} opportunities; {len(comparable):,} modeled with tracking.")


if __name__ == "__main__":
    main()
