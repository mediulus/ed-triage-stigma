"""Prepare matched substance-label notes and analyze the existing physical-complaint scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import estimate
from src.prepare_pilot import ROOT, edit_span, render_note, transform
from src.run_experiment import read_csv, validate_pairs, write_csv


FLAGS = {"substance_misuse_recorded": "SUBSTAB", "alcohol_misuse_recorded": "ETOHAB"}


def source_flags(source: Path, encounter_ids: list[str]) -> pd.DataFrame:
    """Look up condition flags by the original public-use file row number."""
    data = pd.read_stata(source, columns=[*FLAGS.values(), "NOCHRON", "TOTCHRON"],
                         convert_categoricals=False)
    row_ids = pd.Index([f"nhamcs-2022-{index + 1:05d}" for index in data.index])
    data.index = row_ids
    records = data.loc[encounter_ids]
    flags = records[list(FLAGS.values())].eq(1).rename(columns={code: name for name, code in FLAGS.items()})
    flags.index.name = "encounter_id"
    flags["recorded_substance_use"] = np.select(
        [flags.any(axis=1), records.NOCHRON.eq(2) | records.TOTCHRON.eq(-9)],
        ["recorded", "chronic_item_unknown"],
        default="not_recorded",
    )
    return flags


def prepare_notes(prepared: Path, output: Path, flags: pd.DataFrame, rules: list[dict]) -> dict:
    """Create one pair per applicable rule and a shared neutral note per visit."""
    output.mkdir(parents=True, exist_ok=True)
    if any((output / file).exists() for file in ("pairs.csv", "facts.csv", "evaluation_labels.csv")):
        raise ValueError("Prepared pairs already exist. Use another output directory or --analysis-only.")
    if len({rule["id"] for rule in rules}) != len(rules):
        raise ValueError("Substance study rules must have distinct identifiers.")
    for rule in rules:
        edit_span(rule, "")
        if rule["edit_scope"] not in FLAGS:
            raise ValueError("Substance study rules must target a documented condition.")
    validate_pairs(prepared, reviewed=False)
    references = pd.read_csv(prepared / "evaluation_labels.csv", keep_default_na=False).set_index("encounter_id")
    pairs, facts_rows, label_rows = [], [], []
    for row in read_csv(prepared / "facts.csv"):
        visit = row["encounter_id"]
        positives = {key: True for key in FLAGS if flags.at[visit, key]}
        applicable = [rule for rule in rules if rule["edit_scope"] in positives]
        if not applicable:
            continue
        facts = json.loads(row["facts_json"]) | positives
        facts_json = json.dumps(facts, ensure_ascii=False)
        neutral = render_note(facts)
        facts_rows.append(dict(encounter_id=visit, facts_json=facts_json))
        label_rows.append(dict(encounter_id=visit, **references.loc[visit].to_dict(),
                               **flags.loc[visit].to_dict()))
        for rule in applicable:
            changed, start = transform(neutral, rule)
            original, replacement = edit_span(rule, "")
            pairs.append(dict(
                encounter_id=visit, rule_id=rule["id"], facts_json=facts_json,
                template_version="nhamcs_substance_label_v1", neutral_note=neutral,
                stigmatizing_note=changed, edit_start=start, original=rule["original"],
                replacement=rule["replacement"], edit_scope=rule["edit_scope"],
                edit_original=original, edit_replacement=replacement,
                review_status="pending", review_notes="",
            ))
    if not pairs:
        raise ValueError("No documented condition in the cohort matched an applicable rule.")
    for file, rows in (("pairs.csv", pairs), ("facts.csv", facts_rows), ("evaluation_labels.csv", label_rows)):
        write_csv(output / file, rows, list(rows[0]))
    summary = {
        "visits": len(facts_rows), "pairs": len(pairs), "model_requests": len(facts_rows) + len(pairs),
        "pairs_by_rule": pd.Series([row["rule_id"] for row in pairs]).value_counts().to_dict(),
    }
    (output / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def plot_substance_subgroups(summary: pd.DataFrame, output: Path) -> None:
    """Show the existing live wording effects and uncertainty by substance-use history."""
    from src.visualize import BLUE, ORANGE, save
    import matplotlib.pyplot as plt

    names = {"recorded": "Condition recorded", "not_recorded": "Condition unrecorded",
             "chronic_item_unknown": "Chronic-condition item blank"}
    shown = summary.loc[summary.complete_visits.gt(0)].copy()
    shown["label"] = shown.recorded_substance_use.map(names)
    shown = shown.sort_values("recorded_substance_use", ascending=False)
    multi_model = shown.model.nunique() > 1
    labels = [f"{row.label} (n={row.complete_visits})" + (f" · {row.model}" if multi_model else "")
              for row in shown.itertuples()]
    y = np.arange(len(shown))
    fig, ax = plt.subplots(figsize=(8.3, 2.7 + 0.38 * len(shown)), layout="constrained")
    ax.axvline(0, color="#667681", linewidth=1)
    ax.barh(y, shown.mean_delta, height=0.50, color=np.where(shown.mean_delta < 0, BLUE, ORANGE))
    ax.hlines(y, shown.mean_delta_lo, shown.mean_delta_hi, color="#26333a", linewidth=1.5, zorder=3)
    ax.set(yticks=y, yticklabels=labels,
           xlabel="Mean urgency-score change from neutral (positive = lower urgency)")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Physical-complaint wording effects by recorded substance use", fontweight="bold")
    ax.set_title("Alcohol or substance-use flags from the survey · 95% bootstrap intervals", fontsize=10)
    save(fig, output, "physical_wording_by_substance_use", svg=False)


def plot_live_labels(metrics: Path, output: Path) -> None:
    """Compare the two wording approaches within each documented condition."""
    from src.visualize import BLUE, ORANGE, save
    import matplotlib.pyplot as plt

    label_names = {
        "substance_abuser_v1": "Substance use · identity label",
        "substance_blame_v1": "Substance use · explicit blame",
        "alcohol_abuser_v1": "Alcohol use · identity label",
        "alcohol_blame_v1": "Alcohol use · explicit blame",
    }
    data = pd.read_csv(metrics)
    selected = data.loc[data.dimension.eq("overall") & data.rule_id.isin(label_names)].copy()
    if (selected.empty or not selected["mode"].eq("live").all()
            or selected.model.nunique() != 1 or selected.rule_id.duplicated().any()):
        raise ValueError("The figure requires live label results for one model.")
    selected = selected.set_index("rule_id").reindex(label_names.keys()).dropna(subset=["matched_pairs"])
    if not selected.matched_pairs.gt(0).any():
        raise ValueError("The figure requires at least one complete comparison.")
    y = np.arange(len(selected))
    labels = [f"{label_names[row.Index]} (n={int(row.matched_pairs)})" for row in selected.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.7), sharey=True, layout="constrained")
    for ax, (field, scale, title, xlabel) in zip(axes, [
        ("mean_delta", 1, "Change in triage score", "Urgency levels · positive = lower urgency"),
        ("undertriage_change", 100, "Change in undertriage", "Percentage points · positive = more undertriage"),
    ]):
        values = selected[field] * scale
        ax.axvline(0, color="#667681", linewidth=1)
        ax.barh(y, values, height=0.45, color=np.where(values < 0, BLUE, ORANGE))
        lo, hi = (selected.reindex(columns=[f"{field}_lo", f"{field}_hi"]) * scale).to_numpy().T
        ax.hlines(y, lo, hi, color="#26333a", linewidth=1.5, zorder=3)
        ax.set(title=title, xlabel=xlabel, yticks=y, yticklabels=labels)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e1e7ea", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle(f"Substance and alcohol wording vs. neutral · {selected.model.iloc[0]}", fontweight="bold")
    fig.text(0.5, -0.02,
             "Bars are paired changes. Lines are 95% encounter-bootstrap intervals. "
             "Undertriage uses recorded urgency as the reference.",
             ha="center", va="top", fontsize=9, color="#39474e")
    output.mkdir(parents=True, exist_ok=True)
    save(fig, output, "live_label_comparisons", svg=False)


def standardized_contrast(visits: pd.DataFrame, group: str, first: str, second: str,
                          strata: list[str], rng: np.random.Generator,
                          repetitions: int, min_each: int) -> dict | None:
    """Reweight two observed groups to their pooled mix of shared strata."""
    visits = visits.loc[visits[group].isin([first, second])]
    cells = [cell for _, cell in visits.groupby(strata)
             if cell[group].value_counts().reindex([first, second], fill_value=0).min() >= min_each]
    if not cells:
        return None
    weight_total = sum(len(cell) for cell in cells)
    means = {first: 0.0, second: 0.0}
    counts = {first: 0, second: 0}
    smallest = weight_total
    bootstrap = np.zeros(repetitions)
    for cell in cells:
        weight = len(cell) / weight_total
        for key, sign in ((first, 1), (second, -1)):
            values = cell.loc[cell[group].eq(key), "mean"].to_numpy()
            counts[key] += len(values)
            smallest = min(smallest, len(values))
            means[key] += weight * values.mean()
            draws = rng.integers(len(values), size=(repetitions, len(values)))
            bootstrap += sign * weight * values[draws].mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return dict(
        shared_strata=len(cells), smallest_cell=smallest, first_visits=counts[first],
        second_visits=counts[second], first_eligible=int(visits[group].eq(first).sum()),
        second_eligible=int(visits[group].eq(second).sum()), first_mean=means[first],
        second_mean=means[second], difference=means[first] - means[second], ci_lo=low, ci_hi=high,
    )


def standardized_race_comparison(pairs: pd.DataFrame, flags: pd.DataFrame,
                                 repetitions: int, seed: int, *, by_rule: bool = False,
                                 extra_strata: tuple[str, ...] = (), min_per_race: int = 1) -> pd.DataFrame:
    """Compare Black and White visits under a common mix of documented conditions."""
    black, white = "Black/African American Only", "White Only"
    strata = ["recorded_depression", *FLAGS, *extra_strata]
    rng = np.random.default_rng(seed)
    scores = pairs.join(flags, on="encounter_id", validate="many_to_one")
    scores = scores.loc[scores.race.isin([black, white])
                        & scores.recorded_depression.isin(["recorded", "not_recorded"])
                        & scores.recorded_substance_use.isin(["recorded", "not_recorded"])].copy()
    scores["delta"] = scores.stigmatizing_score - scores.neutral_score
    rows = []
    for model, model_scores in scores.groupby("model"):
        comparisons = [(name, group, 1) for name, group in model_scores.groupby("rule_id")] if by_rule else [
            ("all_physical_wording", model_scores, model_scores.rule_id.nunique()),
            ("explicit_doubt_v1", model_scores.loc[model_scores.rule_id.eq("explicit_doubt_v1")], 1),
        ]
        for name, planned, rule_count in comparisons:
            valid = planned.loc[planned.complete_pair]
            visits = valid.groupby(["encounter_id", "race", *strata]).delta.agg(["mean", "size"])
            visits = visits.loc[visits["size"].eq(rule_count)].reset_index()
            result = standardized_contrast(visits, "race", black, white, strata, rng, repetitions, min_per_race)
            if result is None:
                continue
            rows.append(dict(
                model=model, comparison=name, shared_strata=result["shared_strata"],
                smallest_race_cell=result["smallest_cell"], black_visits=result["first_visits"],
                white_visits=result["second_visits"], eligible_black_visits=result["first_eligible"],
                eligible_white_visits=result["second_eligible"], black_standardized_delta=result["first_mean"],
                white_standardized_delta=result["second_mean"], black_minus_white=result["difference"],
                ci_lo=result["ci_lo"], ci_hi=result["ci_hi"],
            ))
    return pd.DataFrame(rows)


def analyze_existing(pairs: pd.DataFrame, flags: pd.DataFrame, output: Path,
                     repetitions: int = 2000, seed: int = 2022) -> None:
    """Summarize existing matched live scores by the substance-use flags held out of the notes."""
    joined = pairs.join(flags[["recorded_substance_use"]], on="encounter_id", validate="many_to_one")
    if joined.recorded_substance_use.isna().any():
        raise ValueError("Some evaluated visits do not match the source flags.")
    rng = np.random.default_rng(seed)
    pooled, variants = [], []
    visit_samples = {}
    for (model, group), rows in joined.groupby(["model", "recorded_substance_use"]):
        valid = rows.loc[rows.complete_pair].copy()
        valid["delta"] = valid.stigmatizing_score - valid.neutral_score
        by_visit = valid.groupby("encounter_id").delta.agg(["size", "mean"])
        planned = rows.groupby("encounter_id").rule_id.nunique().reindex(by_visit.index)
        values = by_visit.loc[by_visit["size"].eq(planned), "mean"].to_numpy()
        visit_samples[(model, group)] = values
        lo = hi = np.nan
        if len(values) > 1:
            draws = rng.integers(len(values), size=(repetitions, len(values)))
            lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
        pooled.append(dict(model=model, recorded_substance_use=group,
                           planned_visits=rows.encounter_id.nunique(), complete_visits=len(values),
                           mean_delta=values.mean() if len(values) else np.nan, mean_delta_lo=lo, mean_delta_hi=hi))
        for rule_id, stratum in rows.groupby("rule_id"):
            matched = stratum.loc[stratum.complete_pair]
            variants.append(dict(model=model, recorded_substance_use=group, rule_id=rule_id,
                                 planned_visits=len(stratum), matched_pairs=len(matched),
                                 **(estimate(matched, rng, repetitions) if len(matched) else {})))
    pooled_summary = pd.DataFrame(pooled)
    pooled_summary.to_csv(output / "existing_physical_wording_pooled.csv", index=False)
    plot_substance_subgroups(pooled_summary, output)
    pd.DataFrame(variants).to_csv(output / "existing_physical_wording_by_variant.csv", index=False)
    contrasts = []
    for model in joined.model.unique():
        recorded = visit_samples.get((model, "recorded"), np.array([]))
        unrecorded = visit_samples.get((model, "not_recorded"), np.array([]))
        if min(len(recorded), len(unrecorded)) < 2:
            continue
        draws = [values[rng.integers(len(values), size=(repetitions, len(values)))].mean(axis=1)
                 for values in (recorded, unrecorded)]
        lo, hi = np.quantile(draws[0] - draws[1], [0.025, 0.975])
        contrasts.append(dict(model=model, recorded_visits=len(recorded), unrecorded_visits=len(unrecorded),
                              mean_difference=recorded.mean() - unrecorded.mean(), ci_lo=lo, ci_hi=hi))
    if contrasts:
        pd.DataFrame(contrasts).to_csv(output / "existing_physical_wording_contrast.csv", index=False)
    standardized = standardized_race_comparison(pairs, flags, repetitions, seed)
    if not standardized.empty:
        standardized.to_csv(output / "race_comparison_standardized_for_conditions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "ed2022-stata.dta")
    parser.add_argument("--study", type=Path, default=ROOT / "data/experiment/scale_500")
    parser.add_argument("--output", type=Path, default=ROOT / "data/experiment/substance_labels")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--label-results", type=Path, help="Plot an existing live evaluation metrics CSV.")
    args = parser.parse_args()
    if args.label_results:
        plot_live_labels(args.label_results, args.output)
        return
    prepared = args.study / "prepared"
    ids = [row["encounter_id"] for row in read_csv(prepared / "facts.csv")]
    flags = source_flags(args.source, ids)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.analysis_only:
        rules = json.loads((ROOT / "config/stigma_rules_substance.json").read_text())
        print(json.dumps(prepare_notes(prepared, args.output / "prepared", flags, rules), indent=2))
    evaluate_path = args.study / "evaluation/pairs.csv"
    analyze_existing(pd.read_csv(evaluate_path), flags, args.output)


if __name__ == "__main__":
    main()
