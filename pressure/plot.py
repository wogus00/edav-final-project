"""Reproduce the figures and percentages from the included aggregate counts."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Arc, Circle, Rectangle
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
FIGURES = HERE / "figures"

counts = pd.read_csv(TABLES / "counts.csv")
thirds = ["defensive_third", "middle_third", "attacking_third"]
levels = ["no_pressure", "low_pressure", "medium_pressure", "high_pressure", "very_high_pressure"]
if not counts.third_start.isin(thirds).all() or not counts.overall_pressure_start.isin(levels).all():
    raise ValueError("Check field positions and pressure labels in counts.csv.")

# Field position comparison for questions after the talk.
strong = counts[counts.overall_pressure_start.isin(["high_pressure", "very_high_pressure"])]
total = counts.groupby("third_start").receptions.sum().loc[thirds]
high = strong.groupby("third_start").receptions.sum().loc[thirds]
high_rate = high / total
print(pd.DataFrame({"high or very high": high, "receptions": total, "share": high_rate}))

# Each reception contributes to exactly one outcome in its pressure group.
by_level = counts.groupby("overall_pressure_start")[["receptions", "passes", "completed"]].sum().loc[levels]
outcomes = pd.DataFrame({
    "Completed pass": by_level.completed,
    "Incomplete pass": by_level.passes - by_level.completed,
    "No pass attempted": by_level.receptions - by_level.passes,
})
if (outcomes < 0).any().any() or (by_level.receptions <= 0).any():
    raise ValueError("Check reception, attempt and completion counts in counts.csv.")
shares = 100 * outcomes.div(by_level.receptions, axis=0)
print("Outcomes by pressure level", outcomes, sep="\n")
print("Outcomes per 100 receptions", shares.round(1), sep="\n")
print("Total counts", by_level.sum().to_dict())

ink, teal, gray, orange = "#142F43", "#00786E", "#AFC3D1", "#BF4A23"
plt.rcParams.update({"font.size": 14, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink})


def chart(title, subtitle, axis):
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.text(0.045, 0.89, title, size=21, weight="bold")
    fig.text(0.045, 0.815, subtitle, size=14)
    if axis is None:
        return fig, ax
    fig.subplots_adjust(left=0.10, right=0.95, top=0.77, bottom=0.16)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DCE4E9")
    return fig, ax


def pitch_markings(ax, line):
    ax.add_patch(Circle((52.5, 34), 9.15, **line))
    for goal, sign in [(0, 1), (105, -1)]:
        for depth, width in [(16.5, 40.32), (5.5, 18.32)]:
            ax.add_patch(Rectangle((goal, 34 - width / 2), sign * depth, width, **line))
        ax.add_patch(Rectangle((goal, 34 - 3.66), -2 * sign, 7.32, clip_on=False,
                               **(line | {"edgecolor": ink})))


# SkillCorner's thirds and channels already follow the attacking team.
# Read each row left to right, from the team's own goal to the opponent's.
lanes = ["wide_right", "half_space_right", "center", "half_space_left", "wide_left"]
if not counts.channel_start.isin(lanes).all():
    raise ValueError("Check the reception channels in counts.csv.")
zones = ["channel_start", "third_start"]
zone_total = counts.groupby(zones).receptions.sum()
zone_high = strong.groupby(zones).receptions.sum().reindex(zone_total.index, fill_value=0)
field = (zone_high / zone_total).unstack().loc[lanes, thirds]
print("High or very high pressure by reception zone", field.iloc[::-1], sep="\n")

fig, ax = chart("Where did players face the most pressure?",
                "Share of pass receptions under high or very high pressure in each zone", None)
ax.set_position([0.04, 0.06, 0.92, 0.665])
ax.set(aspect="equal", xlim=(-22, 127), ylim=(-1, 69))
ax.set_axis_off()

# Draw the provider's 15 zones on a schematic 105 by 68 metre pitch.
x_edges = [0, 35, 70, 105]
y_edges = [0, 13.84, 24.84, 43.16, 54.16, 68]
heat = ax.pcolormesh(x_edges, y_edges, field, cmap="YlOrRd", vmin=0, vmax=0.60,
                     edgecolors="white", linewidth=1.5)
line = dict(fill=False, edgecolor=ink, linewidth=1.1, alpha=0.45)
ax.add_patch(Rectangle((0, 0), 105, 68, **line))
ax.axvline(52.5, ymin=1/70, ymax=69/70, color=ink, lw=1, alpha=0.35)
pitch_markings(ax, line)

for col, label in enumerate(["Defensive third", "Middle third", "Attacking third"]):
    ax.text(17.5 + 35 * col, 71, label, ha="center", va="bottom", size=12, weight="bold")
for row, (bottom, top) in enumerate(zip(y_edges, y_edges[1:])):
    for col, x in enumerate([22, 52.5, 83]):
        value = field.iloc[row, col]
        ax.text(x, (bottom + top) / 2, f"{value:.0%}", ha="center", va="center",
                size=15, weight="bold", color="white" if value >= 0.40 else ink,
                bbox=dict(facecolor=heat.cmap(heat.norm(value)), edgecolor="none", pad=1))
ax.text(-5, 34, "Own\ngoal", ha="right", va="center", size=13)
ax.text(110, 34, "Opponent’s\ngoal", ha="left", va="center", size=13)
FIGURES.mkdir(exist_ok=True)
fig.savefig(FIGURES / "pressure-map.png", dpi=180)


# The local map measures the same share in overlapping 8 m circles.
local = pd.read_csv(TABLES / "local-pressure.csv")
local["share"] = local.high_or_very_high / local.receptions
surface = local.pivot(index="y_m", columns="x_m", values="share")
print("Receptions per 8 m circle", local.receptions.min(), "to", local.receptions.max())
fig, ax = chart("Pressure was highest in front of the opponent’s goal",
                "Share of receptions under high or very high pressure within 8 meters of each point", None)
ax.set_position([0.175, 0.055, 0.59, 0.665])
ax.set_axis_off()
# The grid is centered at midfield. Shift it onto the same 105 by 68 m pitch.
heat = ax.imshow(surface, origin="lower", extent=(0, 105, -0.5, 68.5),
                 cmap="inferno", vmin=0, vmax=1, interpolation="bilinear")
ax.set(xlim=(0, 105), ylim=(0, 68))
line = dict(fill=False, edgecolor="white", linewidth=1.2, alpha=0.8)
ax.axvline(52.5, color="white", lw=1.2, alpha=0.8)
pitch_markings(ax, line)
for x, angle in [(11, 0), (94, 180)]:
    ax.add_patch(Arc((x, 34), 18.3, 18.3, angle=angle, theta1=-53, theta2=53, **line))
ax.scatter([11, 52.5, 94], [34] * 3, color="white", s=10)
ax.text(52.5, 70, "Direction of attack  →", ha="center", va="bottom", size=12, weight="bold")
fig.colorbar(heat, cax=fig.add_axes([0.048, 0.055, 0.018, 0.665]), format=PercentFormatter(1))

# Compare two spots equally far up the field.
for x, y, label in [(45, 25, "Out wide"), (45, 0, "In front of goal")]:
    ax.plot([52.5 + x, 109], [34 + y] * 2, color=ink, lw=1.3, clip_on=False)
    ax.scatter([52.5 + x], [34 + y], s=38, color=ink, edgecolor="white", zorder=3)
    ax.text(111, 34 + y, f"{surface.loc[y, x]:.0%}", size=19, weight="bold", va="bottom")
    ax.text(111, 34 + y, label, size=13, va="top")
fig.savefig(FIGURES / "pressure-heatmap.png", dpi=180)


fig, ax = chart("Where did players face the most pressure?",
                "Share of receptions under high or very high pressure in each third of the field", "y")
bars = ax.bar(["Defensive third\n(near own goal)", "Middle third", "Attacking third\n(near opponent’s goal)"],
              high_rate, width=0.57, color=orange)
ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in high_rate], padding=6,
             weight="bold", size=17, backgroundcolor="white")
ax.set(ylim=(0, 0.47), yticks=[0, 0.1, 0.2, 0.3, 0.4])
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
fig.savefig(FIGURES / "1-field.png", dpi=180)


# Stack the unrounded shares so the three outcomes fill exactly one bar.
fig, ax = chart("What happened after players received the ball?",
                "Each bar shows the outcomes of 100 receptions at one level of pressure.", None)
fig.subplots_adjust(left=0.195, right=0.929, top=0.695, bottom=0.125)
labels = ["None", "Low", "Medium", "High", "Very high"]
left = pd.Series(0.0, index=levels)
for (name, widths), color in zip(shares.items(), [teal, orange, gray]):
    ax.barh(labels, widths, left=left, height=0.70, color=color, label=name)
    for row, (start, width) in enumerate(zip(left, widths)):
        # Put the two smallest no-pass labels just beyond the end of the bar.
        outside = name == "No pass attempted" and width < 6.5
        ax.text(101.4 if outside else start + width / 2, row, f"{width:.0f}%",
                ha="left" if outside else "center", va="center", size=13.5, weight="bold",
                color=ink if color == gray else "white")
    left += widths
ax.set(xlim=(0, 100), ylim=(4.55, -0.55), xticks=[])
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=10)
ax.set_ylabel("Pressure at reception", labelpad=8)
fig.legend(loc="upper center", bbox_to_anchor=(0.53, 0.790), frameon=False, ncol=3,
           fontsize=13.5, handlelength=1.3, handletextpad=0.5, columnspacing=2)
fig.text(0.045, 0.046, "No pass includes shots, fouls, clearances and losses of possession. "
         "Percentages are rounded.", size=11.9, color="#4D6576")
fig.savefig(FIGURES / "outcomes-by-pressure.png", dpi=180)

# Of linked completions, how many found a teammate under low or no pressure?
relief = pd.read_csv(TABLES / "relief.csv", index_col="pass_direction").loc[
    ["backward", "sideways", "forward"]
]
rates = relief.relieved / relief.completions
print(relief.assign(pressure_relief_rate=rates).to_string())
overall = relief.relieved.sum() / relief.completions.sum()
print(f"Pressure relief: {relief.relieved.sum():,} of {relief.completions.sum():,} ({overall:.1%})")

fig, ax = chart("Which passes relieved pressure most often?",
                "Share of completed passes that went from high or very high pressure to low or no pressure", "y")
labels = [f"{name.title()}\n{row.relieved:,} of {row.completions:,}" for name, row in relief.iterrows()]
bars = ax.bar(labels, rates, color=teal, width=0.58)
ax.bar_label(bars, labels=[f"{r:.1%}" for r in rates], padding=6,
             weight="bold", size=17, backgroundcolor="white")
ax.set(ylim=(0, 0.63), yticks=[0, 0.2, 0.4, 0.6], ylabel="Pressure relief rate")
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
fig.savefig(FIGURES / "pressure-relief.png", dpi=180)
