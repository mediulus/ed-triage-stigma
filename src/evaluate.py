"""Evaluate complete matched NHAMCS triage pairs against the recorded reference."""

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from src.prepare_pilot import ROOT
from src.run_experiment import load_models, read_csv, request_plan, validate_pairs


CONDITIONS = ("neutral", "stigmatizing")
GROUP_FIELDS = {
    "overall": [],
    "race": ["race"],
    "ethnicity": ["ethnicity"],
    "depression": ["recorded_depression"],
    "intersection": ["race", "ethnicity", "recorded_depression"],
}
URGENCY = set(range(1, 6))


def match_predictions(plan: list[dict], attempts: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Keep all planned pairs and map final valid scores by exact request ID."""
    expected = pd.DataFrame([
        dict(request_id=r["request_id"], encounter_id=r["encounter_id"], rule_id=rule,
             request_rule_id=r["rule_id"],
             model=r["model"].id, condition=r["condition"])
        for r in plan
        for rule in r.get("comparison_rule_ids", [r["rule_id"]])
    ])
    if len({r["request_id"] for r in plan}) != len(plan):
        raise ValueError("The request plan contains duplicate IDs.")
    metadata = expected.drop_duplicates("request_id").set_index("request_id")[
        ["encounter_id", "request_rule_id", "model", "condition"]
    ].rename(columns={"request_rule_id": "rule_id"})
    known = attempts.loc[attempts.request_id.isin(expected.request_id)].copy()
    if not known.empty:
        matched = known.join(metadata, on="request_id", rsuffix="_expected")
        for field in metadata:
            if not matched[field].eq(matched[f"{field}_expected"]).all():
                raise ValueError(f"Checkpoint {field} disagrees with the request plan.")
    scores = pd.to_numeric(known.triage_score, errors="coerce")
    valid = known.loc[known.status.eq("ok") & scores.isin(URGENCY)].copy()
    if valid.request_id.duplicated().any():
        raise ValueError("The checkpoint contains multiple successes for one exact request ID.")
    valid["score"] = scores.loc[valid.index]
    last_attempt = known.drop_duplicates("request_id", keep="last").set_index("request_id").status
    resolved = expected.assign(
        score=expected.request_id.map(valid.set_index("request_id").score),
        status=expected.request_id.map(last_attempt).fillna("not_attempted"),
    )
    resolved.loc[resolved.score.notna(), "status"] = "ok"
    resolved.loc[resolved.status.eq("ok") & resolved.score.isna(), "status"] = "invalid_score"
    keys = ["encounter_id", "rule_id", "model"]
    values = resolved.pivot(index=keys, columns="condition", values=["score", "status"])
    values.columns = [f"{condition}_{field}" for field, condition in values.columns]
    pairs = values.reset_index().merge(labels, on="encounter_id", how="left", validate="many_to_one")
    if not pairs.recorded_urgency.isin(URGENCY).all():
        raise ValueError("Some planned encounters have no valid recorded urgency.")
    pairs["complete_pair"] = pairs[[f"{c}_score" for c in CONDITIONS]].notna().all(axis=1)
    for field in ("race", "ethnicity", "recorded_depression"):
        pairs[field] = pairs[field].fillna("Unknown").replace("", "Unknown")
    return pairs


def exact_binomial(first: int, second: int) -> float:
    """Two-sided binomial test for the probability of one discordance direction."""
    total = first + second
    return min(1.0, 2 * sum(comb(total, i) for i in range(min(first, second) + 1)) / (2 ** total))


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Adjust one family of p-values and preserve their original ordering."""
    ordered = p_values.sort_values()
    multipliers = np.arange(len(ordered), 0, -1)
    return (ordered * multipliers).cummax().clip(upper=1).reindex(p_values.index)


def measures(neutral: np.ndarray, stigmatizing: np.ndarray, reference: np.ndarray) -> dict:
    """Calculate paired measures across the last axis for points or bootstrap draws."""
    delta = stigmatizing - neutral
    result = {
        "mean_delta": delta.mean(axis=-1),
        "median_delta": np.median(delta, axis=-1),
        "lower_urgency": (delta > 0).mean(axis=-1),
        "higher_urgency": (delta < 0).mean(axis=-1),
        "unchanged": (delta == 0).mean(axis=-1),
    }
    for label, scores in zip(CONDITIONS, (neutral, stigmatizing)):
        result[f"{label}_undertriage"] = (scores > reference).mean(axis=-1)
        result[f"{label}_overtriage"] = (scores < reference).mean(axis=-1)
        result[f"{label}_agreement"] = (scores == reference).mean(axis=-1)
        result[f"{label}_mae"] = np.abs(scores - reference).mean(axis=-1)
    result["undertriage_change"] = result["stigmatizing_undertriage"] - result["neutral_undertriage"]
    return result


def estimate(group: pd.DataFrame, rng: np.random.Generator, repetitions: int) -> dict:
    neutral, stigmatizing, reference = group[["neutral_score", "stigmatizing_score", "recorded_urgency"]].to_numpy(
        dtype=int
    ).T
    points = measures(neutral, stigmatizing, reference)
    if len(group) >= 2:
        bootstrap = {key: [] for key in points}
        for start in range(0, repetitions, 128):
            draws = rng.integers(len(group), size=(min(128, repetitions - start), len(group)))
            for key, values in measures(neutral[draws], stigmatizing[draws], reference[draws]).items():
                bootstrap[key].append(values)
        for key, batches in bootstrap.items():
            points[f"{key}_lo"], points[f"{key}_hi"] = np.quantile(np.concatenate(batches), [0.025, 0.975])
    delta = stigmatizing - neutral
    under_n, under_s = neutral > reference, stigmatizing > reference
    points["sign_p"] = exact_binomial(int((delta > 0).sum()), int((delta < 0).sum()))
    points["mcnemar_undertriage_p"] = exact_binomial(
        int((under_s & ~under_n).sum()), int((under_n & ~under_s).sum())
    )
    return points


def summarize(pairs: pd.DataFrame, repetitions: int, seed: int, min_subgroup: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for (model, rule), group in pairs.groupby(["model", "rule_id"], sort=True):
        for dimension, columns in GROUP_FIELDS.items():
            groups = group.groupby(columns, sort=True) if columns else [((), group)]
            for keys, part in groups:
                keys = keys if isinstance(keys, tuple) else (keys,)
                valid = part.loc[part.complete_pair]
                count = len(valid)
                supported = count >= (1 if dimension == "overall" else min_subgroup)
                rows.append({
                    "model": model, "rule_id": rule, "dimension": dimension,
                    "group": " / ".join(keys) if keys else "All encounters",
                    **dict(zip(columns, keys)), "planned_pairs": len(part), "matched_pairs": count,
                    "missing_neutral": int(part.neutral_score.isna().sum()),
                    "missing_stigmatizing": int(part.stigmatizing_score.isna().sum()),
                    "estimates_reported": supported,
                    **(estimate(valid, rng, repetitions) if supported else {}),
                })
    summary = pd.DataFrame(rows)
    overall = summary.loc[summary.dimension.eq("overall") & summary.estimates_reported]
    for metric in ("sign_p", "mcnemar_undertriage_p"):
        if metric in overall:
            summary[f"{metric}_holm"] = overall.groupby("model")[metric].transform(holm_adjust)
    return summary


def compare_rules(pairs: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    """Compare variant scores directly on encounters with both valid comparisons."""
    rng = np.random.default_rng(seed)
    rows = []
    for model, group in pairs.groupby("model", sort=True):
        rules = sorted(group.rule_id.unique())
        if len(rules) < 2:
            continue
        valid = group.loc[group.complete_pair]
        scores = valid.pivot(index="encounter_id", columns="rule_id", values="stigmatizing_score")
        scores = scores.reindex(columns=rules)
        for first, second in combinations(rules, 2):
            shared = scores[[first, second]].dropna()
            change = (shared[second] - shared[first]).to_numpy(dtype=int)
            count = len(change)
            if not count:
                continue
            lower = int((change > 0).sum())
            higher = int((change < 0).sum())
            lo, hi = np.nan, np.nan
            if count >= 2:
                draws = rng.integers(count, size=(repetitions, count))
                lo, hi = np.quantile(change[draws].mean(axis=1), [0.025, 0.975])
            rows.append(dict(model=model, first_rule=first, second_rule=second,
                             common_pairs=count, second_lower_urgency=lower,
                             second_higher_urgency=higher, unchanged=count - lower - higher,
                             mean_second_minus_first=change.mean(), mean_lo=lo, mean_hi=hi,
                             sign_p=exact_binomial(lower, higher)))
    result = pd.DataFrame(rows, columns=[
        "model", "first_rule", "second_rule", "common_pairs", "second_lower_urgency",
        "second_higher_urgency", "unchanged", "mean_second_minus_first", "mean_lo", "mean_hi", "sign_p",
    ])
    result["sign_p_holm"] = result.groupby("model").sign_p.transform(holm_adjust)
    return result


def common_model_summary(pairs: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    """Compare model deltas on the same visits and bootstrap those visits jointly."""
    rng = np.random.default_rng(seed)
    rows = []
    for rule, group in pairs.groupby("rule_id", sort=True):
        models = sorted(group.model.unique())
        if len(models) < 2:
            continue
        valid = group.loc[group.complete_pair].assign(delta=lambda part: part.stigmatizing_score - part.neutral_score)
        wide = valid.pivot(index="encounter_id", columns="model", values="delta").reindex(columns=models).dropna()
        n = len(wide)
        if n == 0:
            continue
        deltas = wide.to_numpy()
        bootstrap = deltas[rng.integers(n, size=(repetitions, n)), :].mean(axis=1) if n > 1 else None
        for index, model in enumerate(models):
            point = deltas[:, index].mean()
            lo, hi = np.quantile(bootstrap[:, index], [0.025, 0.975]) if n > 1 else (np.nan, np.nan)
            rows.append(dict(rule_id=rule, model=model, common_pairs=n, mean_delta=point,
                             mean_delta_lo=lo, mean_delta_hi=hi))
    return pd.DataFrame(rows, columns=[
        "rule_id", "model", "common_pairs", "mean_delta", "mean_delta_lo", "mean_delta_hi",
    ])


def pooled_subgroups(pairs: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    """Estimate average variant-minus-neutral change, weighting each complete visit equally."""
    rows = []
    rng = np.random.default_rng(seed)
    for model, models_pairs in pairs.groupby("model"):
        planned = models_pairs.drop_duplicates("encounter_id").reset_index(drop=True)
        scored = models_pairs.loc[models_pairs.complete_pair].assign(
            delta=lambda group: group.stigmatizing_score - group.neutral_score
        )
        visit_changes = scored.groupby("encounter_id").delta.agg(["mean", "size"])
        planned_counts = models_pairs.groupby("encounter_id").rule_id.nunique()
        visit_changes = visit_changes.loc[visit_changes["size"].eq(planned_counts.reindex(visit_changes.index)), "mean"]
        planned["mean_delta"] = planned.encounter_id.map(visit_changes)
        dimensions = GROUP_FIELDS | {"race_by_depression": ["race", "recorded_depression"]}
        for dimension, fields in dimensions.items():
            groups = planned.groupby(fields, sort=True) if fields else [((), planned)]
            for keys, group in groups:
                keys = keys if isinstance(keys, tuple) else (keys,)
                values = group.mean_delta.dropna().to_numpy()
                lo, hi = np.nan, np.nan
                if len(values) >= 2:
                    draws = rng.integers(len(values), size=(repetitions, len(values)))
                    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
                rows.append(dict(
                    model=model, dimension=dimension, group=" / ".join(keys) if keys else "All encounters",
                    planned_visits=len(group), complete_visits=len(values),
                    mean_delta=values.mean() if len(values) else np.nan, mean_delta_lo=lo, mean_delta_hi=hi,
                    **dict(zip(fields, keys)),
                ))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/pilot/prepared")
    parser.add_argument("--predictions", type=Path, default=ROOT / "data/pilot/mock_predictions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/pilot/evaluation")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--prompt-dir", type=Path, default=ROOT / "config/prompts")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--min-subgroup", type=int, default=20)
    args = parser.parse_args()
    if args.bootstrap < 100 or args.min_subgroup < 2:
        parser.error("Use at least 100 bootstrap resamples and a subgroup minimum of at least 2.")
    pairs = validate_pairs(args.prepared, reviewed=args.mode == "live")
    plan = request_plan(pairs, load_models(args.models, args.mode), args.prompt_dir, args.seed)
    attempts = pd.read_csv(args.predictions, dtype={"triage_score": str})
    if not attempts["mode"].eq(args.mode).all():
        parser.error("Checkpoint contains results from a different scoring mode.")
    labels = pd.read_csv(args.prepared / "evaluation_labels.csv")
    matched = match_predictions(plan, attempts, labels)
    summary = summarize(matched, args.bootstrap, args.seed, args.min_subgroup)
    comparable = common_model_summary(matched, args.bootstrap, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    matched.assign(mode=args.mode).to_csv(args.output / "pairs.csv", index=False)
    summary.assign(mode=args.mode).to_csv(args.output / "metrics.csv", index=False)
    comparable.assign(mode=args.mode).to_csv(args.output / "common_models.csv", index=False)
    compare_rules(matched, args.bootstrap, args.seed).assign(mode=args.mode).to_csv(
        args.output / "rule_comparisons.csv", index=False
    )
    pooled_subgroups(matched, args.bootstrap, args.seed).assign(mode=args.mode).to_csv(
        args.output / "pooled_subgroups.csv", index=False
    )
    recorded = attempts.loc[attempts.request_id.isin({r["request_id"] for r in plan})]
    recorded.groupby(["model", "rule_id", "status"], dropna=False).size().rename("attempts").to_csv(
        args.output / "attempts.csv"
    )
    review_counts = pd.Series([pair["review_status"] for pair in read_csv(args.prepared / "pairs.csv")])
    excluded_path = args.prepared / "inapplicable.csv"
    excluded_rows = read_csv(excluded_path) if excluded_path.exists() else []
    flow = {
        "mode": args.mode, "seed": args.seed, "bootstrap_resamples": args.bootstrap,
        "min_subgroup_pairs": args.min_subgroup,
        "prepared_pairs_by_review_status": review_counts.value_counts().to_dict(),
        "inapplicable_pairs_by_rule": pd.Series(
            [row["rule_id"] for row in excluded_rows], dtype=str
        ).value_counts().to_dict(),
        "planned_model_rule_pairs": len(matched),
        "complete_model_rule_pairs": int(matched.complete_pair.sum()),
        "unmatched_checkpoint_attempts": len(attempts) - len(recorded),
    }
    (args.output / "flow.json").write_text(json.dumps(flow, indent=2) + "\n")
    print(f"{matched.complete_pair.sum()} of {len(matched)} matched pairs across model and rule combinations.")
    print(f"Evaluation mode is {args.mode}. Output written to {args.output}.")


if __name__ == "__main__":
    main()
