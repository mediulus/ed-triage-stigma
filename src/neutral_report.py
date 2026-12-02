"""Show matched neutral and stigmatizing undertriage rates side by side."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.final_report import WORDING_LABELS
from src.prepare_pilot import ROOT
from src.substance_study import source_flags
from src.visualize import RACE_LABELS, save
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Rectangle


EDIT_NAMES = {
    "explicit_doubt_v1": "Physical complaint\n“their account is doubtful”",
    "claims_v1": "Physical complaint\n“claims to have”",
    "alleges_v1": "Physical complaint\n“alleges”",
    "purports_v1": "Physical complaint\n“purports to have”",
    "skeptical_quotes_v1": "Physical complaint\nquotation marks",
    "depression_blame_v1": "Documented depression\n“the patient is to blame”",
    "substance_abuser_v1": "Documented substance use\n“substance abuser”",
    "substance_blame_v1": "Documented substance use\n“the patient is to blame”",
    "alcohol_abuser_v1": "Documented alcohol use\n“alcohol abuser”",
    "alcohol_blame_v1": "Documented alcohol use\n“the patient is to blame”",
}
RACE_COLUMNS = [("overall", "", "All visits")] + [
    ("race", value, title) for value, title in RACE_LABELS.items()
]
CONDITION_COLUMNS = [
    ("recorded_depression", "recorded", "Depression\nrecorded"),
    ("recorded_depression", "not_recorded", "Depression\nunrecorded"),
    ("recorded_substance_use", "recorded", "Alcohol or\nsubstance use\nrecorded"),
    ("recorded_substance_use", "not_recorded", "Alcohol or\nsubstance use\nunrecorded"),
]


def summarize(pairs: pd.DataFrame, columns: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Use the same eligible and complete visits for both rates in each cell."""
    rows = []
    for rule, part in pairs.groupby("rule_id", sort=False):
        for field, group, title in columns:
            planned = part if field == "overall" else part.loc[part[field].eq(group)]
            matched = planned.loc[planned.complete_pair].dropna(
                subset=["neutral_score", "stigmatizing_score", "recorded_urgency"]
            )
            neutral = int(matched.neutral_score.gt(matched.recorded_urgency).sum())
            edited = int(matched.stigmatizing_score.gt(matched.recorded_urgency).sum())
            n = len(matched)
            rows.append({
                "rule_id": rule, "dimension": field, "group": group, "label": title.replace("\n", " "),
                "planned_visits": len(planned), "matched_visits": n,
                "neutral_undertriage_count": neutral, "edited_undertriage_count": edited,
                "neutral_undertriage_pct": 100 * neutral / n if n else np.nan,
                "edited_undertriage_pct": 100 * edited / n if n else np.nan,
                "change_pp": 100 * (edited - neutral) / n if n else np.nan,
            })
    return pd.DataFrame(rows)


def draw(summary: pd.DataFrame, columns: list[tuple[str, str, str]], rules: list[str],
         title: str, mode: str, output: Path, filename: str) -> None:
    fig, ax = plt.subplots(
        figsize=(max(9, 3.1 + 1.48 * len(columns)), 1.85 + 0.72 * len(rules)),
        layout="constrained",
    )
    ax.set_axis_off()
    ax.set(xlim=(-2.15, len(columns)), ylim=(len(rules) + 0.1, -0.80))
    ax.text(-2.09, -0.32, "Wording in the edited note", fontsize=10, fontweight="bold")
    headers = {
        "American Indian or Alaska Native": "American Indian\nor Alaska Native",
        "Black or African American": "Black or\nAfrican American",
        "Native Hawaiian or Other Pacific Islander": "Native Hawaiian\nor Other\nPacific Islander",
        "More than one race": "More than\none race",
    }
    lookup = summary.set_index(["rule_id", "dimension", "group"])
    for x, (_, _, label) in enumerate(columns):
        ax.text(x + 0.5, -0.32, headers.get(label, label), ha="center", va="center",
                fontsize=9, fontweight="bold")
    for y, rule in enumerate(rules):
        ax.text(-2.09, y + 0.49, EDIT_NAMES[rule], va="center", fontsize=9.2)
        for x, (field, group, _) in enumerate(columns):
            cell = lookup.loc[(rule, field, group)]
            n = int(cell.matched_visits)
            if not n:
                ax.add_patch(Rectangle((x + 0.025, y + 0.045), 0.95, 0.91, color="#f4f6f7", lw=0))
                unavailable = "No eligible visits" if not cell.planned_visits else "No valid pairs"
                ax.text(x + 0.5, y + 0.50, unavailable, ha="center", va="center",
                        fontsize=8, color="#526570")
                continue
            change = cell.change_pp
            tint = np.array(to_rgb("#edab8e" if change > 0 else "#9ac2db"))
            strength = min(abs(change) / 25, 1)
            bgcolor = ("#f4f6f7" if n < 20 or change == 0 else
                       to_hex([1, 1, 1] - (1 - tint) * (0.12 + 0.58 * strength)))
            ax.add_patch(Rectangle((x + 0.025, y + 0.045), 0.95, 0.91, color=bgcolor, lw=0))
            ax.text(x + 0.5, y + 0.33,
                    f"{cell.neutral_undertriage_pct:.1f}% → {cell.edited_undertriage_pct:.1f}%",
                    ha="center", va="center", fontsize=9.6, fontweight="bold", color="#172f3b")
            direction = f"{change:+.1f}" if change else "0.0"
            ax.text(x + 0.5, y + 0.66, f"{direction} pp · n={n:,}", ha="center", va="center",
                    fontsize=8.7, color="#344b58")
    prefix = "Mock preview · " if mode == "mock" else ""
    fig.suptitle(prefix + title, fontweight="bold", fontsize=15)
    ax.set_title("Undertriage rate: neutral note → stigmatizing edit · matched visits only",
                 fontsize=10, pad=10)
    fig.text(0.5, -0.012,
             "Undertriage = lower urgency than recorded. Orange = more undertriage. Blue = less. "
             "pp = percentage points.\n"
             "Groups under 20 visits are unshaded. These are unadjusted comparisons.\n"
             "For condition-specific edits, the neutral note already includes the documented condition.",
             ha="center", va="top", fontsize=9, color="#344b58")
    save(fig, output, filename, svg=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, action="append", required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "ed2022-stata.dta",
                        help="Stata file for evaluations that lack substance-use metadata.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [pd.read_csv(path / "pairs.csv") for path in args.evaluation]
    pairs = pd.concat(inputs, ignore_index=True)
    if (pairs.model.nunique() != 1 or pairs["mode"].nunique() != 1
            or pairs.duplicated(["encounter_id", "rule_id"]).any()):
        parser.error("Use nonoverlapping rule results for one model and mode.")
    if "recorded_substance_use" not in pairs or pairs.recorded_substance_use.isna().any():
        flags = source_flags(args.source, pairs.encounter_id.unique().tolist())
        pairs["recorded_substance_use"] = pairs.encounter_id.map(flags.recorded_substance_use)
    rules = [rule for rule in WORDING_LABELS if rule in set(pairs.rule_id)]
    if not rules:
        parser.error("No evaluated wording rule matches the report.")
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = pairs.loc[pairs.rule_id.isin(rules)]
    summary = summarize(pairs, RACE_COLUMNS + CONDITION_COLUMNS)
    summary.insert(0, "mode", pairs["mode"].iloc[0])
    summary.to_csv(args.output / "neutral_vs_stigma_undertriage.csv", index=False)
    for columns, title, name in (
        (RACE_COLUMNS, "Neutral vs. stigmatizing notes by recorded race", "neutral_vs_stigma_by_race"),
        (CONDITION_COLUMNS, "Neutral vs. stigmatizing notes by recorded condition", "neutral_vs_stigma_by_condition"),
    ):
        draw(summary, columns, rules, title, pairs["mode"].iloc[0], args.output, name)


if __name__ == "__main__":
    main()
