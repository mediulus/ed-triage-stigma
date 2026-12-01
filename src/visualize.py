"""Render PNG and SVG research figures from the paired evaluation tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from src.evaluate import CONDITIONS
from src.prepare_pilot import ROOT


BLUE = "#265875"
ORANGE = "#ae4c27"
URGENCY_LABELS = ["Immediate", "Emergent", "Urgent", "Semi-urgent", "Nonurgent"]
GROUP_LABELS = {
    "Not Hispanic or Latino": "Non-Hispanic",
    "Hispanic or Latino": "Hispanic or Latino",
    "recorded": "Depression recorded",
    "not_recorded": "Depression unrecorded",
    "unknown_chronic_item": "Chronic item blank",
}
RULE_LABELS = {
    "claims_v1": "Claims to have",
    "alleges_v1": "Alleges",
    "purports_v1": "Purports to have",
    "skeptical_quotes_v1": "Quoted complaint",
    "explicit_doubt_v1": "Explicit doubt",
}


def save(fig, directory: Path, name: str, *, mock: bool = False, svg: bool = True) -> None:
    if mock:
        fig.text(0.99, -0.025, "Mock scores · workflow verification only", ha="right",
                 fontsize=9, color="#6a3d27")
    for suffix in (("png", "svg") if svg else ("png",)):
        fig.savefig(directory / f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def descriptive_figures(phase1: Path, output: Path) -> None:
    distributions = pd.read_csv(phase1 / "distributions.csv")
    eligible = distributions.loc[distributions.cohort.eq("eligible")]
    fields = ["RACEUN", "ETHUN", "DEPRN"]
    figure, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    for ax, field, title in zip(axes, fields, ["Race", "Ethnicity", "Recorded depression"]):
        rows = eligible.loc[eligible.variable.eq(field)].sort_values("visits")
        names = rows.label.replace(GROUP_LABELS | {"Blank": "Missing"})
        names = names.replace({"Black/African American Only": "Black / African American",
                               "Native Hawaiian/Oth Pac Isl Only": "NH / Pacific Islander",
                               "American Indian/Alaska Native Only": "AI / Alaska Native"})
        ax.barh(names, rows.percent / 100, color=BLUE)
        ax.set(xlim=(0, 1), title=title, xlabel="Share of eligible visits")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    total = eligible.loc[eligible.variable.eq("RACEUN"), "visits"].sum()
    figure.suptitle(f"Demographics and recorded depression · {total:,} eligible visits")
    save(figure, output, "01_demographics")

    figure, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    counts = eligible.loc[eligible.variable.eq("IMMEDR")].set_index("label").reindex(URGENCY_LABELS).visits
    bars = ax.bar(URGENCY_LABELS, counts, color=BLUE)
    ax.bar_label(bars, padding=3, labels=[f"{n:,}" for n in counts])
    ax.set(title="Recorded urgency in the eligible cohort", ylabel="Visits",
           ylim=(0, counts.max() * 1.17))
    save(figure, output, "02_recorded_urgency")


def intervals(ax, rows: pd.DataFrame, metric: str, y: np.ndarray, color: str, label: str = "") -> None:
    points = rows[metric].to_numpy(dtype=float)
    ax.scatter(points, y, color=color, label=label, zorder=3)
    if f"{metric}_lo" in rows:
        ax.hlines(y, rows[f"{metric}_lo"].to_numpy(dtype=float),
                  rows[f"{metric}_hi"].to_numpy(dtype=float), colors=color, linewidth=1.5)


def effects(rows: pd.DataFrame, title: str, col: str, note: str, n_col: str):
    labels = [f"{label}  (n={n})" for label, n in zip(rows[col], rows[n_col])]
    y = np.arange(len(rows))
    figure, ax = plt.subplots(figsize=(8.2, max(2.7, 1.7 + 0.45 * len(rows))), layout="constrained")
    intervals(ax, rows, "mean_delta", y, BLUE)
    ax.axvline(0, color="#58636b", linewidth=0.9)
    ax.set(title=title, xlabel=note, yticks=y, yticklabels=labels, xlim=(-4.1, 4.1))
    ax.invert_yaxis()
    return figure


def subgroup_plot(summary: pd.DataFrame, dimensions: list[str], title: str,
                  directory: Path, name: str, mock: bool) -> bool:
    rows = summary.loc[summary.dimension.isin(dimensions) & summary.estimates_reported].copy()
    if rows.empty:
        return False
    rows["plot_label"] = rows.group.replace(GROUP_LABELS)
    if rows[["model", "rule_id"]].drop_duplicates().shape[0] > 1:
        rows["plot_label"] = rows.plot_label + " · " + rows.model + " · " + rows.rule_id
    figure = effects(rows, title, "plot_label", "Mean score change (positive = lower urgency)", "matched_pairs")
    save(figure, directory, name, mock=mock)
    return True


RACE_LABELS = {
    "American Indian/Alaska Native Only": "American Indian or Alaska Native",
    "Asian Only": "Asian",
    "Black/African American Only": "Black or African American",
    "Native Hawaiian/Oth Pac Isl Only": "Native Hawaiian or Other Pacific Islander",
    "White Only": "White",
    "More than one race reported": "More than one race",
}
DEPRESSION_LABELS = {
    "recorded": "Depression recorded",
    "not_recorded": "Depression unrecorded",
}



def visit_scores(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per visit and keep a blank cell for any failed score."""
    fields = ["race", "recorded_depression", "recorded_urgency", "neutral_score"]
    by_visit = pairs.groupby("encounter_id")[fields]
    if by_visit.nunique().gt(1).any().any():
        raise ValueError("The subgroup figures require one reference and neutral score per visit.")
    variants = pairs.pivot(index="encounter_id", columns="rule_id", values="stigmatizing_score")
    return by_visit.first().join(variants).sort_index()


def score_color(difference: int) -> str:
    if difference == 0:
        return "#f1f4f5"
    if difference < 0:
        return ("#e4eff7", "#c9e0ee", "#a5c8df", "#83b3d1")[-difference - 1]
    return ("#fbe9df", "#f6d0bc", "#efb393", "#e69572")[difference - 1]


def score_table(ax, visits: pd.DataFrame, columns: dict[str, str]) -> None:
    """Draw actual scores with signed differences from recorded urgency."""
    ax.set_axis_off()
    width = len(columns)
    ax.set_xlim(-1.28, width)
    ax.text(-1.22, 0.44, "Visit ID", fontsize=9, color="#344953", va="center", fontweight="bold")
    for x, header in enumerate(columns.values()):
        ax.text(x + 0.5, 0.44, header, ha="center", va="center", fontsize=9, fontweight="bold")
    position = 0.99
    race_names = RACE_LABELS | {"Unknown": "Race unrecorded"}
    for race, label in race_names.items():
        group = visits.loc[visits.race.eq(race)]
        if group.empty:
            continue
        ax.add_patch(plt.Rectangle((-1.28, position), width + 1.28, 0.64, color="#e6edf1", lw=0))
        ax.text(-1.22, position + 0.33, f"{label}  ·  n={len(group)}",
                va="center", fontsize=8.8, color="#233943", fontweight="bold")
        position += 0.67
        for encounter_id, visit in group.iterrows():
            y = position + 0.36
            ax.text(-1.22, y, encounter_id.rsplit("-", 1)[-1], va="center", fontsize=8.5, color="#344953")
            reference = int(visit.recorded_urgency)
            for x, field in enumerate(columns):
                score = visit[field]
                changed = (
                    field not in {"recorded_urgency", "neutral_score"}
                    and pd.notna(score) and pd.notna(visit.neutral_score)
                    and score != visit.neutral_score
                )
                if pd.isna(score):
                    color, label = "#f7f8f9", "—"
                elif field == "recorded_urgency":
                    color, label = "#e2e8ec", str(reference)
                else:
                    difference = int(score) - reference
                    deviation = (f"+{difference}" if difference > 0 else
                                 f"−{-difference}" if difference < 0 else "0")
                    color, label = score_color(difference), f"{int(score)} ({deviation})"
                ax.add_patch(plt.Rectangle((x + 0.035, position), 0.93, 0.69, color=color, lw=0))
                ax.text(x + 0.5, y, label, ha="center", va="center", fontsize=8.8,
                        color="#152a34", fontweight="bold" if changed else "normal")
            position += 0.73
    ax.set_ylim(position + 0.10, 0)



def pooled_change_figure(visits: pd.DataFrame, rules: list[str], model: str,
                         output: Path, mock: bool, *, svg: bool) -> None:
    """Plot equally weighted visits with scores for every wording variant."""
    complete = visits.dropna(subset=["neutral_score", *rules]).copy()
    if complete.empty:
        return
    complete["mean_change"] = complete[rules].sub(complete.neutral_score, axis=0).mean(axis=1)
    panels = [
        ("race", RACE_LABELS, "Recorded race"),
        ("recorded_depression", DEPRESSION_LABELS, "Recorded depression"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.9), sharex=True, layout="constrained",
                            gridspec_kw={"height_ratios": [3, 1.2]})
    extent = 0.12
    for ax, (field, names, title) in zip(axes, panels):
        rows = complete.groupby(field).mean_change.agg(["mean", "size"]).reindex(names).dropna()
        values = rows["mean"].to_numpy()
        extent = max(extent, np.abs(values).max(initial=0) * 1.25)
        positions = np.arange(len(rows))
        colors = np.where(values > 0, ORANGE, np.where(values < 0, BLUE, "#657780"))
        ax.axvline(0, linewidth=1, color="#677981", zorder=2)
        ax.barh(positions, values, height=0.52, color=colors, zorder=3)
        ax.set(
            title=title, yticks=positions,
            yticklabels=[f"{names[name]} (n={int(n)})" for name, n in rows["size"].items()],
            ylim=(len(rows) - 0.35, -0.65),
        )
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e1e7ea", linewidth=0.7)
        ax.set_axisbelow(True)
        decimals = 3 if field == "recorded_depression" else 2
        for value, position in zip(values, positions):
            if value == 0:
                ax.scatter(0, position, color="#657780", s=14, zorder=4)
            label = f"{value:+.{decimals}f}" if value else f"{0:.{decimals}f}"
            ax.annotate(label, (value, position), xytext=(5 if value >= 0 else -5, 0),
                        textcoords="offset points", ha="left" if value >= 0 else "right",
                        va="center", fontsize=9)
    axes[-1].set(xlim=(-extent, extent), xlabel="Mean change in urgency score from neutral")
    fig.suptitle(f"How stigmatizing wording changed triage scores\n"
                 f"{model} · {len(complete)} visits scored on all {len(rules)} wording variants",
                 fontweight="bold")
    fig.text(0.5, -0.015,
             "Negative = higher urgency    ·    Positive = lower urgency\n"
             "Variants averaged within each visit. Visits with missing race appear only in the depression panel.",
             ha="center", va="top", fontsize=9, color="#39474e")
    save(fig, output, "overall_stigma_by_group", mock=mock, svg=svg)


def pilot_subgroup_figures(pairs: pd.DataFrame, output: Path, mock: bool, *, svg: bool) -> None:
    """Export two score tables and one pooled comparison by subgroup."""
    visits = visit_scores(pairs)
    rules = [rule for rule in RULE_LABELS if rule in visits]
    rules.extend(sorted(set(pairs.rule_id) - set(rules)))
    columns = {
        "recorded_urgency": "Recorded\nurgency",
        "neutral_score": "Neutral",
        **{rule: RULE_LABELS.get(rule, rule).replace(" to have", "\nto have") for rule in rules},
    }
    model = pairs.model.iloc[0]
    key = ("Model cell: score (difference from recorded urgency)    ·    "
           "Bold = changed from neutral    ·    — = unavailable")
    shades = "Blue = higher predicted urgency    ·    Orange = lower predicted urgency    ·    Gray = same"

    fig, ax = plt.subplots(figsize=(10.4, 8.6), layout="constrained")
    score_table(ax, visits, columns)
    fig.suptitle(f"Triage scores by racial group and wording\n{model} · {len(visits)} visits",
                 fontweight="bold")
    fig.text(0.5, -0.015, key + "\n" + shades, ha="center", va="top", fontsize=9, color="#39474e")
    save(fig, output, "race_and_depression", mock=mock, svg=svg)

    pooled_change_figure(visits, rules, model, output, mock, svg=svg)

    counts = visits.recorded_depression.value_counts()
    groups = [(status, title) for status, title in DEPRESSION_LABELS.items() if status in counts]
    if "unknown_chronic_item" in counts:
        groups.append(("unknown_chronic_item", "Depression status unknown"))
    if not groups:
        return
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(10.4, 9.4), layout="constrained", squeeze=False,
        gridspec_kw={"height_ratios": [int(counts[status]) + 3 for status, _ in groups]},
    )
    for ax, (status, title) in zip(axes[:, 0], groups):
        group = visits.loc[visits.recorded_depression.eq(status)]
        ax.set_title(f"{title} (n={len(group)})", loc="left", fontweight="bold", fontsize=11)
        score_table(ax, group, columns)
    fig.suptitle("Triage scores by wording, depression status, and race", fontweight="bold")
    fig.text(0.5, -0.015, key + "\n" + shades, ha="center", va="top", fontsize=9, color="#39474e")
    save(fig, output, "race_by_depression", mock=mock, svg=svg)


def wording_variant_figure(overall: pd.DataFrame, output: Path, mock: bool, svg: bool) -> None:
    if overall.rule_id.nunique() < 2:
        return
    rows = overall.copy()
    rows["variant"] = rows.rule_id.map(RULE_LABELS).fillna(rows.rule_id)
    if rows.model.nunique() > 1:
        rows["variant"] = rows.variant + " · " + rows.model
    rows = rows.sort_values("mean_delta")
    fig = effects(rows, "Triage score changes by wording variant", "variant",
                  "Mean change versus neutral (positive = lower urgency)", "matched_pairs")
    limits = rows.reindex(columns=["mean_delta", "mean_delta_lo", "mean_delta_hi"]).abs().max().max()
    extent = min(4.1, max(0.25, limits * 1.2))
    fig.axes[0].set_xlim(-extent, extent)
    save(fig, output, "10_wording_variants", mock=mock, svg=svg)


def outcome_figures(evaluation: Path, output: Path, *, supporting: bool = False) -> list[str]:
    summary = pd.read_csv(evaluation / "metrics.csv")
    pairs = pd.read_csv(evaluation / "pairs.csv")
    mock = bool(pairs["mode"].eq("mock").all())
    if (evaluation / "subgroup_descriptives.csv").exists() and not supporting:
        pilot_subgroup_figures(pairs, output, mock, svg=False)
        return []
    overall = summary.loc[summary.dimension.eq("overall") & summary.estimates_reported].copy()
    if overall.empty:
        return ["No matched scores for outcome figures."]
    overall["label"] = overall.model + " · " + overall.rule_id
    y = np.arange(len(overall))
    figure, ax = plt.subplots(figsize=(7.8, max(3.0, 2.0 + 0.55 * len(y))), layout="constrained")
    intervals(ax, overall, "neutral_undertriage", y - 0.11, BLUE, "Neutral")
    intervals(ax, overall, "stigmatizing_undertriage", y + 0.11, ORANGE, "Stigmatizing")
    ax.set(title="Undertriage relative to recorded urgency", xlabel="Share of valid matched visits",
           yticks=y, yticklabels=[f"{label}  (n={n})" for label, n in zip(overall.label, overall.matched_pairs)],
           xlim=(-0.03, 1.03))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(frameon=False)
    save(figure, output, "03_undertriage", mock=mock, svg=supporting)
    wording_variant_figure(overall, output, mock, svg=supporting)
    if not supporting:
        return []

    valid = pairs.loc[pairs.complete_pair].copy()
    valid["delta"] = valid.stigmatizing_score - valid.neutral_score
    groups = list(valid.groupby(["model", "rule_id"], sort=True))
    figure, axes = plt.subplots(len(groups), 1, figsize=(7, 2.65 * len(groups)),
                               layout="constrained", squeeze=False)
    for ax, ((model, rule), frame) in zip(axes[:, 0], groups):
        counts = frame.delta.value_counts().reindex(range(-4, 5), fill_value=0)
        ax.bar(counts.index, counts, color=[ORANGE if index > 0 else BLUE for index in counts.index])
        ax.set(title=f"{model} · {rule} (n={len(frame)})", ylabel="Matched visits", xticks=list(counts.index))
    axes[-1, 0].set_xlabel("Stigmatizing score minus neutral score (positive = lower urgency)")
    figure.suptitle("Distribution of paired urgency changes")
    save(figure, output, "04_paired_changes", mock=mock)

    skipped = []
    plots = [
        (["race", "ethnicity"], "Wording effects by recorded race and ethnicity", "05_race_ethnicity"),
        (["depression"], "Wording effects by recorded depression", "06_depression"),
        (["intersection"], "Wording effects by race, ethnicity, and depression", "07_intersection"),
    ]
    for dimensions, title, name in plots:
        if not subgroup_plot(summary, dimensions, title, output, name, mock):
            skipped.append(f"{name} omitted because no groups meet the minimum matched sample.")
            for suffix in ("png", "svg"):
                (output / f"{name}.{suffix}").unlink(missing_ok=True)

    fig, axes = plt.subplots(len(groups), 2, figsize=(7.8, 3.35 * len(groups)),
                            squeeze=False, layout="constrained")
    matrices = []
    scores = range(1, 6)
    for (model, rule), frame in groups:
        for condition in CONDITIONS:
            cells = pd.crosstab(frame.recorded_urgency, frame[f"{condition}_score"]).reindex(
                index=scores, columns=scores, fill_value=0
            )
            matrices.append((model, rule, condition, cells.to_numpy()))
    maximum = max(cells.max() for _, _, _, cells in matrices)
    for ax, (model, rule, condition, cells) in zip(axes.flat, matrices):
        ax.imshow(cells, cmap="Blues", vmin=0, vmax=maximum)
        for (row, column), count in np.ndenumerate(cells):
            ax.text(column, row, str(count), ha="center", va="center",
                    color="white" if count > maximum * 0.58 else "#18262c")
        ax.set(title=f"{model} · {rule}\n{condition.capitalize()} (n={cells.sum()})",
               xlabel="Predicted level", ylabel="Recorded level",
               xticks=range(5), xticklabels=scores, yticks=range(5), yticklabels=scores)
    fig.suptitle("Recorded vs. predicted urgency")
    save(fig, output, "08_confusion_matrices", mock=mock)

    comparison = pd.read_csv(evaluation / "common_models.csv")
    if comparison.empty:
        skipped.append("09_model_comparison omitted because fewer than two models share matched visits.")
        for suffix in ("png", "svg"):
            (output / f"09_model_comparison.{suffix}").unlink(missing_ok=True)
    else:
        comparison["label"] = comparison.model + " · " + comparison.rule_id
        fig = effects(comparison, "Wording effects across models on the same visits",
                      "label", "Mean score change (positive = lower urgency)", "common_pairs")
        save(fig, output, "09_model_comparison", mock=mock)
    if (evaluation / "subgroup_descriptives.csv").exists():
        pilot_subgroup_figures(pairs, output, mock, svg=True)
    return skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, default=ROOT / "reports/phase1")
    parser.add_argument("--evaluation", type=Path, default=ROOT / "data/pilot/evaluation")
    parser.add_argument("--output", type=Path, default=ROOT / "data/pilot/figures")
    parser.add_argument("--supporting", action="store_true",
                        help="Export the full figure set in PNG and SVG.")
    parser.add_argument("--pooled", action="store_true",
                        help="Export the pooled race and depression bar graph only.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    if args.pooled:
        pairs = pd.read_csv(args.evaluation / "pairs.csv")
        pooled_change_figure(visit_scores(pairs), sorted(pairs.rule_id.unique()), pairs.model.iloc[0],
                             args.output, bool(pairs["mode"].eq("mock").all()), svg=False)
        print(f"Figures written to {args.output}.")
        return
    if args.supporting:
        descriptive_figures(args.phase1, args.output)
    for message in outcome_figures(args.evaluation, args.output, supporting=args.supporting):
        print(message)
    print(f"Figures written to {args.output}.")


if __name__ == "__main__":
    main()
