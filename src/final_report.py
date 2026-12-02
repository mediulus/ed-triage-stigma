"""Preflight and report the full-cohort wording study."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.parley_client import MockClient, parse_score
from src.prepare_pilot import ROOT
from src.run_experiment import LOG_FIELDS, load_models, request_plan, validate_pairs, write_csv
from src.substance_study import FLAGS, source_flags, standardized_contrast, standardized_race_comparison


WORDING_LABELS = {
    "explicit_doubt_v1": "Physical complaint · explicit doubt",
    "claims_v1": "Physical complaint · claims",
    "alleges_v1": "Physical complaint · alleges",
    "purports_v1": "Physical complaint · purports",
    "skeptical_quotes_v1": "Physical complaint · quotes",
    "depression_blame_v1": "Depression · blame",
    "substance_abuser_v1": "Substance use · identity label",
    "substance_blame_v1": "Substance use · blame",
    "alcohol_abuser_v1": "Alcohol use · identity label",
    "alcohol_blame_v1": "Alcohol use · blame",
}
COMPLAINT_GROUPS = [
    (10010, 10999, "general"), (12000, 12599, "nervous_system"),
    (12600, 12999, "cardiovascular"), (13000, 13999, "eyes_or_ears"),
    (14000, 14999, "respiratory"), (15000, 16399, "digestive"),
    (16400, 18299, "genitourinary"), (18300, 18999, "skin"),
    (19000, 19999, "musculoskeletal"), (50010, 57999, "injury"),
]


def mock_checkpoint(prepared: Path, output: Path) -> None:
    """Score a large dry run locally with the same requests and strict score parser."""
    pairs = validate_pairs(prepared, reviewed=False)
    models = load_models(None, "mock")
    plan = request_plan(pairs, models, ROOT / "config/prompts", 2022)
    client = MockClient()
    rows = []
    for request in plan:
        model = request["model"]
        reply = client.complete(model.id, request["messages"], request["params"])
        row = {key: request[key] for key in (
            "request_id", "encounter_id", "rule_id", "condition", "template_version", "prompt_version",
        )}
        row.update(model=model.id, returned_model=reply.model, mode="mock", status="ok",
                   triage_score=parse_score(reply.text, model.structured), finish_reason=reply.finish_reason,
                   accounted_usd="0")
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows, LOG_FIELDS)
    print(f"Mocked {len(plan):,} requests for {len(pairs):,} planned comparisons.")


def condition_contrasts(holdout: pd.DataFrame) -> pd.DataFrame:
    """Compare the physical-complaint explicit-doubt effect by preexisting conditions."""
    selected = holdout.loc[
        holdout.rule_id.eq("explicit_doubt_v1") & holdout.complete_pair
        & holdout.race.isin(["White Only", "Black/African American Only"])
        & holdout.recorded_depression.isin(["recorded", "not_recorded"])
        & holdout.recorded_substance_use.isin(["recorded", "not_recorded"])
    ].copy()
    selected["mean"] = selected.stigmatizing_score - selected.neutral_score
    rng = np.random.default_rng(2022)
    rows = []
    for title, group, controls in (
        ("Depression", "recorded_depression", [*FLAGS, "race", "complaint_group"]),
        ("Substance or alcohol use", "recorded_substance_use", ["recorded_depression", "race", "complaint_group"]),
    ):
        result = standardized_contrast(selected, group, "recorded", "not_recorded", controls, rng, 2000, 5)
        if result is not None:
            rows.append(dict(condition=title, **result))
    return pd.DataFrame(rows)


def adjusted_undertriage_gaps(holdout: pd.DataFrame) -> pd.DataFrame:
    """Separate the adjusted neutral undertriage gap from its change after explicit doubt."""
    selected = holdout.loc[
        holdout.rule_id.eq("explicit_doubt_v1") & holdout.complete_pair
        & holdout.recorded_depression.isin(["recorded", "not_recorded"])
        & holdout.recorded_substance_use.isin(["recorded", "not_recorded"])
    ].copy()
    neutral = selected.neutral_score.gt(selected.recorded_urgency).astype(int)
    edited = selected.stigmatizing_score.gt(selected.recorded_urgency).astype(int)
    strata = ["recorded_depression", *FLAGS, "complaint_group"]
    rng = np.random.default_rng(2022)
    rows = []
    for outcome, values in (("neutral_undertriage", neutral), ("edited_undertriage", edited),
                            ("change_in_undertriage", edited - neutral)):
        result = standardized_contrast(
            selected.assign(mean=values), "race", "Black/African American Only", "White Only",
            strata, rng, 2000, 5,
        )
        if result is not None:
            rows.append(dict(outcome=outcome, **result))
    return pd.DataFrame(rows)


def clinical_sensitivity(evaluation: Path, prepared: Path, output: Path) -> None:
    """Check the primary held-out race contrast after adding age or initial vital-sign strata."""
    paired = pd.read_csv(evaluation / "pairs.csv")
    paired = paired.loc[
        paired.study_partition.eq("holdout") & paired.rule_id.eq("explicit_doubt_v1")
        & paired.complete_pair & paired.race.isin(["White Only", "Black/African American Only"])
        & paired.recorded_depression.isin(["recorded", "not_recorded"])
        & paired.recorded_substance_use.isin(["recorded", "not_recorded"])
    ].copy()
    source = pd.read_csv(prepared / "facts.csv").set_index("encounter_id").facts_json.map(json.loads)
    measurements = source.map(lambda facts: facts.get("measurements", {}))
    age = source.map(lambda facts: int(facts["age"].split()[0]))
    fields = {"pulse": "heart rate", "oxygen_saturation": "oxygen saturation"}
    for field, name in fields.items():
        values = measurements.map(lambda items: items.get(name, ""))
        values = pd.to_numeric(values.str.extract(r"^([0-9.]+)", expand=False), errors="coerce")
        median = values.reindex(paired.encounter_id).median()
        paired[field] = paired.encounter_id.map(pd.Series(
            np.select([values.isna(), values.le(median)], ["missing", "at_or_below_median"], default="above_median"),
            index=values.index,
        ))
    paired["age_group"] = paired.encounter_id.map(pd.cut(
        age, bins=[0, 40, 65, 130], right=False, labels=["18–39", "40–64", "65+"],
    ).astype(str))
    paired["complaint_group"] = np.select(
        [paired.primary_rfv_code.between(low, high) for low, high, _ in COMPLAINT_GROUPS],
        [name for _, _, name in COMPLAINT_GROUPS],
        default="other",
    )
    paired["mean"] = paired.stigmatizing_score - paired.neutral_score
    strata = ["recorded_depression", *FLAGS, "complaint_group"]
    rng = np.random.default_rng(2022)
    rows = []
    for label, extra in (
        ("add_age_group", ["age_group"]),
        ("add_pulse_and_oxygen_saturation", list(fields)),
    ):
        result = standardized_contrast(paired, "race", "Black/African American Only", "White Only",
                                       strata + extra, rng, 2000, 5)
        if result is not None:
            rows.append(dict(sensitivity=label, **result))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "primary_clinical_sensitivity.csv", index=False)


def race_overview(pairs: pd.DataFrame, metrics: pd.DataFrame, race_names: dict) -> pd.DataFrame:
    """Describe each recorded group against its own matched neutral scores."""
    known = pairs.loc[pairs.race.isin(race_names)].copy()
    known["delta"] = (known.stigmatizing_score - known.neutral_score).where(known.complete_pair)
    estimates = metrics.loc[metrics.dimension.eq("race")].set_index(["rule_id", "race"])
    rng = np.random.default_rng(2022)
    rows = []
    for rule, variants in known.groupby("rule_id"):
        groups = [(race, variants.loc[variants.race.eq(race)]) for race in race_names]
        groups.insert(0, ("All recorded races", variants))
        for race, group in groups:
            if group.empty:
                continue
            values = group.delta.dropna().to_numpy()
            lo, hi = np.nan, np.nan
            if race == "All recorded races" and len(values) >= 20:
                draws = [values[rng.integers(len(values), size=(100, len(values)))].mean(axis=1)
                         for _ in range(20)]
                lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975])
            elif len(values) >= 20 and (rule, race) in estimates.index:
                lo, hi = estimates.loc[(rule, race), ["mean_delta_lo", "mean_delta_hi"]]
            rows.append(dict(
                rule_id=rule, race=race, planned_visits=len(group), matched_visits=len(values),
                mean_delta=values.mean() if len(values) else np.nan, ci_lo=lo, ci_hi=hi,
            ))
    return pd.DataFrame(rows, columns=[
        "rule_id", "race", "planned_visits", "matched_visits", "mean_delta", "ci_lo", "ci_hi",
    ])


def missingness_bounds(pairs: pd.DataFrame) -> pd.DataFrame:
    """Bound each planned paired effect when unavailable scores could be anywhere from 1 to 5."""
    rows = []
    for (model, rule), part in pairs.groupby(["model", "rule_id"]):
        neutral, edited, reference = part.neutral_score, part.stigmatizing_score, part.recorded_urgency
        neutral_low, neutral_high = neutral.fillna(1), neutral.fillna(5)
        edited_low, edited_high = edited.fillna(1), edited.fillna(5)
        risk = lambda values: values.gt(reference).mean()
        rows.append(dict(
            model=model, rule_id=rule, planned_pairs=len(part),
            missing_neutral=int(neutral.isna().sum()), missing_edited=int(edited.isna().sum()),
            urgency_change_lower=(edited_low - neutral_high).mean(),
            urgency_change_upper=(edited_high - neutral_low).mean(),
            undertriage_change_lower=risk(edited_low) - risk(neutral_high),
            undertriage_change_upper=risk(edited_high) - risk(neutral_low),
        ))
    return pd.DataFrame(rows)


def report(evaluation: Path, output: Path) -> None:
    from src.visualize import BLUE, ORANGE, RACE_LABELS, save
    import matplotlib.pyplot as plt

    pairs = pd.read_csv(evaluation / "pairs.csv")
    metrics = pd.read_csv(evaluation / "metrics.csv")
    overall = metrics.loc[metrics.dimension.eq("overall")].copy()
    if pairs.model.nunique() != 1 or pairs["mode"].nunique() != 1:
        raise ValueError("The final report expects one scoring model and mode.")
    mock = pairs["mode"].eq("mock").all()
    output.mkdir(parents=True, exist_ok=True)
    missingness_bounds(pairs).to_csv(output / "missingness_bounds.csv", index=False)
    names = [key for key in WORDING_LABELS if key in set(overall.rule_id)]
    overall = overall.set_index("rule_id").reindex(names)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), sharey=True, layout="constrained")
    y = np.arange(len(overall))
    labels = [f"{WORDING_LABELS[row.Index]} (n={int(row.matched_pairs):,})" for row in overall.itertuples()]
    for ax, (field, scale, title, xlabel) in zip(axes, [
        ("mean_delta", 1, "Change in triage score", "Urgency levels · positive = lower urgency"),
        ("undertriage_change", 100, "Change in undertriage", "Percentage points · positive = more undertriage"),
    ]):
        values = overall[field] * scale
        ax.axvline(0, color="#637780", linewidth=1)
        ax.barh(y, values, height=0.45, color=np.where(values < 0, BLUE, ORANGE))
        ax.hlines(y, overall[f"{field}_lo"] * scale, overall[f"{field}_hi"] * scale,
                  color="#172d37", linewidth=1.3)
        ax.set(title=title, xlabel=xlabel, yticks=y, yticklabels=labels)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e1e7ea", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle(("Mock preview · " if mock else "") + "Triage changes by wording edit", fontweight="bold")
    fig.text(0.5, -0.015, "Lines show pointwise 95% encounter-bootstrap intervals.",
             ha="center", fontsize=9, color="#39474e")
    save(fig, output, "wording_effects", svg=False)

    holdout = pairs.loc[pairs.study_partition.eq("holdout")].copy()
    flags_columns = [*FLAGS, "recorded_substance_use"]
    flags = holdout.drop_duplicates("encounter_id").set_index("encounter_id")[flags_columns]
    holdout["complaint_group"] = np.select(
        [holdout.primary_rfv_code.between(low, high) for low, high, _ in COMPLAINT_GROUPS],
        [name for _, _, name in COMPLAINT_GROUPS],
        default="other",
    )
    contrasts = standardized_race_comparison(
        holdout.drop(columns=flags_columns), flags, 2000, 2022, by_rule=True,
        extra_strata=("complaint_group",), min_per_race=5,
    )
    # Put the data used by the figure alongside it, including coverage of the eligible groups.
    contrasts.to_csv(output / "holdout_race_contrasts.csv", index=False)
    condition_results = condition_contrasts(holdout)
    condition_results.to_csv(output / "holdout_condition_contrasts.csv", index=False)
    adjusted_undertriage_gaps(holdout).to_csv(output / "holdout_adjusted_undertriage.csv", index=False)
    overview = race_overview(pairs, metrics, RACE_LABELS)
    overview.to_csv(output / "all_recorded_races_by_wording.csv", index=False)
    ordered = contrasts.reindex(columns=[
        "comparison", "black_visits", "white_visits", "ci_lo", "ci_hi", "black_minus_white",
    ]).set_index("comparison").reindex(names)
    y = np.arange(len(ordered))
    labels = []
    for key, row in ordered.iterrows():
        if pd.isna(row.black_visits):
            labels.append(f"{WORDING_LABELS[key]} · insufficient overlap")
        else:
            labels.append(f"{WORDING_LABELS[key]} · {int(row.black_visits):,} / {int(row.white_visits):,}")
    fig = plt.figure(figsize=(15, 7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.2])
    ax = fig.add_subplot(grid[0, 0])
    ax.axvline(0, color="#637780", linewidth=1)
    ax.hlines(y, ordered.ci_lo, ordered.ci_hi, color="#172d37", linewidth=1.3)
    ax.scatter(ordered.black_minus_white, y,
               color=np.where(ordered.black_minus_white < 0, BLUE, ORANGE), zorder=3)
    ax.set(yticks=y, yticklabels=labels,
           xlabel="Black minus White difference in urgency-score change",
           title="Adjusted Black–White comparison · held-out visits")
    ax.set_ylim(len(ordered) - 0.5, -0.5)
    ax = fig.add_subplot(grid[0, 1])
    race_data = overview.loc[overview.rule_id.eq("explicit_doubt_v1")]
    y = np.arange(len(race_data))
    names_by_race = RACE_LABELS | {"All recorded races": "All recorded races"}
    ax.axvline(0, color="#637780", linewidth=1)
    if race_data.empty:
        ax.text(0.5, 0.5, "No recorded-race visits for this edit", transform=ax.transAxes, ha="center")
    else:
        ax.hlines(y, race_data.ci_lo, race_data.ci_hi, color="#172d37", linewidth=1.3)
        ax.scatter(race_data.mean_delta, y, color=np.where(race_data.mean_delta < 0, BLUE, ORANGE), zorder=3)
        ax.set_ylim(len(race_data) - 0.5, -0.5)
    ax.set(
        yticks=y, yticklabels=[f"{names_by_race[row.race]} (n={int(row.matched_visits):,})"
                               for row in race_data.itertuples()],
        xlabel="Mean urgency-score change from neutral",
        title="All recorded races · physical-complaint doubt",
    )
    ax = fig.add_subplot(grid[1, :])
    ax.axvline(0, color="#637780", linewidth=1)
    if condition_results.empty:
        ax.text(0.5, 0.5, "Insufficient overlap", transform=ax.transAxes, ha="center")
        ax.set_yticks([])
    else:
        y = np.arange(len(condition_results))
        ax.hlines(y, condition_results.ci_lo, condition_results.ci_hi, color="#172d37", linewidth=1.3)
        ax.scatter(condition_results.difference, y,
                   color=np.where(condition_results.difference < 0, BLUE, ORANGE), zorder=3)
        ax.set(yticks=y, yticklabels=[
            f"{row.condition} · {int(row.first_visits):,} / {int(row.second_visits):,}"
            for row in condition_results.itertuples()
        ])
        ax.set_ylim(len(condition_results) - 0.5, -0.5)
    ax.set(title="Physical-complaint doubt by condition · recorded / unrecorded",
           xlabel="Recorded minus unrecorded difference in urgency-score change")
    fig.suptitle(("Mock preview · " if mock else "") + "Triage changes by race and recorded conditions",
                 fontweight="bold")
    fig.text(0.5, -0.015,
             "All-races panel is descriptive. Intervals are omitted for groups under 20 visits. "
             "Positive values indicate a shift toward lower urgency.",
             ha="center", fontsize=9, color="#39474e")
    save(fig, output, "holdout_subgroup_contrasts", svg=False)


def subgroup_undertriage(pairs: pd.DataFrame, groups: dict[str, dict]) -> pd.DataFrame:
    """Estimate paired changes in undertriage for the physical-complaint doubt edit."""
    selected = pairs.loc[pairs.rule_id.eq("explicit_doubt_v1") & pairs.complete_pair].copy()
    reference = selected.recorded_urgency
    selected["neutral_under"] = selected.neutral_score.gt(reference)
    selected["edited_under"] = selected.stigmatizing_score.gt(reference)
    rng = np.random.default_rng(2022)
    rows = []
    for field, names in groups.items():
        for group, label in names.items():
            subset = selected.loc[selected[field].eq(group)]
            if subset.empty:
                continue
            differences = subset.edited_under.astype(int) - subset.neutral_under.astype(int)
            values = differences.to_numpy()
            lo, hi = np.nan, np.nan
            if len(values) >= 20:
                draws = [values[rng.integers(len(values), size=(100, len(values)))].mean(axis=1)
                         for _ in range(20)]
                lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975])
            rows.append(dict(
                dimension=field, group=group, label=label, matched_visits=len(values),
                neutral_undertriage=subset.neutral_under.mean(),
                edited_undertriage=subset.edited_under.mean(),
                change=values.mean(), ci_lo=lo, ci_hi=hi,
            ))
    return pd.DataFrame(rows)


def supporting_figures(evaluation: Path, output: Path, source: Path, *, directions_only: bool = False) -> None:
    from src.visualize import BLUE, ORANGE, RACE_LABELS, save
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    pairs = pd.read_csv(evaluation / "pairs.csv")
    if pairs.model.nunique() != 1 or pairs["mode"].nunique() != 1:
        raise ValueError("Supporting figures require one model and evaluation mode.")
    output.mkdir(parents=True, exist_ok=True)
    mock = pairs["mode"].eq("mock").all()
    prefix = "Mock preview · " if mock else ""
    model = pairs.model.iloc[0]
    metrics = pd.read_csv(evaluation / "metrics.csv").query("dimension == 'overall'")
    names = [key for key in WORDING_LABELS if key in set(metrics.rule_id)]
    rows = metrics.set_index("rule_id").reindex(names)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.7, max(4.0, 1.7 + 0.4 * len(rows))), layout="constrained")
    ax.axvline(0, color="#637780", linewidth=1)
    ax.barh(y, -rows.higher_urgency * 100, color=BLUE, height=0.56, label="Higher urgency")
    ax.barh(y, rows.lower_urgency * 100, color=ORANGE, height=0.56, label="Lower urgency")
    labels = [f"{WORDING_LABELS[row.Index]} (n={int(row.matched_pairs):,})" for row in rows.itertuples()]
    extent = max(5, max(rows.higher_urgency.max(), rows.lower_urgency.max()) * 125)
    ax.set(yticks=y, yticklabels=labels, xlim=(-extent, extent),
           xlabel="Share of matched visits (%)", ylim=(len(y) - 0.5, -0.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):g}"))
    for index, same in enumerate(rows.unchanged):
        if pd.notna(same):
            ax.annotate(f"{same:.1%} unchanged", (1.025, index),
                        xycoords=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncols=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(prefix + f"How often each edit moved urgency · {model}", fontweight="bold")
    save(fig, output, "urgency_shift_directions", svg=False)
    if directions_only:
        return

    if "recorded_substance_use" not in pairs:
        ids = pairs.encounter_id.drop_duplicates().tolist()
        flags = source_flags(source, ids)
        pairs = pairs.join(flags[["recorded_substance_use"]], on="encounter_id", validate="many_to_one")
    sections = {
        "race": RACE_LABELS,
        "recorded_depression": {"recorded": "Depression recorded", "not_recorded": "Depression unrecorded"},
        "recorded_substance_use": {"recorded": "Alcohol or substance use recorded",
                                   "not_recorded": "Alcohol or substance use unrecorded"},
    }
    summary = subgroup_undertriage(pairs, sections)
    if summary.empty:
        return
    summary.to_csv(output / "explicit_doubt_undertriage_by_group.csv", index=False)
    titles = ["Recorded race", "Recorded depression", "Recorded alcohol or substance use"]
    panels = [(summary.loc[summary.dimension.eq(field)], title) for field, title in zip(sections, titles)]
    panels = [(part, title) for part, title in panels if not part.empty]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 7.0), sharex=True, layout="constrained",
                             squeeze=False, gridspec_kw={"height_ratios": [len(part) + 1 for part, _ in panels]})
    for (part, title), ax in zip(panels, axes[:, 0]):
        changes = part.change * 100
        y = np.arange(len(part))
        ax.axvline(0, color="#637780", linewidth=1)
        ax.barh(y, changes, height=0.48, color=np.where(changes < 0, BLUE, ORANGE))
        zero = changes.eq(0).to_numpy()
        ax.scatter(np.zeros(zero.sum()), y[zero], color="#637780", s=14, zorder=3)
        ax.hlines(y, part.ci_lo * 100, part.ci_hi * 100, color="#172d37", linewidth=1.3)
        ax.set(title=title, yticks=y, yticklabels=[
            f"{row.label} (n={row.matched_visits:,})" for row in part.itertuples()
        ], ylim=(len(y) - 0.5, -0.5))
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("Change in undertriage (percentage points) · positive = more undertriage")
    fig.suptitle(prefix + f"Undertriage after explicit doubt by subgroup · {model}", fontweight="bold")
    fig.text(0.5, -0.012,
             "Unadjusted comparisons with each group's own neutral notes. Pointwise 95% intervals shown for n ≥ 20.",
             fontsize=9, ha="center", color="#39474e")
    save(fig, output, "explicit_doubt_undertriage_by_group", svg=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "data/experiment/final_preflight"
    parser.add_argument("--prepared", type=Path, default=default / "prepared")
    parser.add_argument("--mock-predictions", type=Path)
    parser.add_argument("--evaluation", type=Path, default=default / "mock_evaluation")
    parser.add_argument("--output", type=Path, default=default / "figures")
    display_mode = parser.add_mutually_exclusive_group()
    display_mode.add_argument("--supporting-only", action="store_true")
    display_mode.add_argument("--directions-only", action="store_true")
    parser.add_argument("--clinical-sensitivity", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT / "ed2022-stata.dta",
                        help="Stata source for older evaluations missing substance-use flags.")
    args = parser.parse_args()
    if args.mock_predictions:
        mock_checkpoint(args.prepared, args.mock_predictions)
    elif args.clinical_sensitivity:
        clinical_sensitivity(args.evaluation, args.prepared, args.output)
    elif args.supporting_only or args.directions_only:
        supporting_figures(args.evaluation, args.output, args.source, directions_only=args.directions_only)
    else:
        report(args.evaluation, args.output)


if __name__ == "__main__":
    main()
