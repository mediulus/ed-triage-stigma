"""Prepare reproducible synthetic note pairs from the CDC public-use data."""

import argparse
from collections import Counter
from pathlib import Path
import json

import pandas as pd

from src.explore_data import VITALS, cohort_stages, depression_status


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_VERSION = "nhamcs_primary_rfv_v2"
COMPLAINT_START = "The patient reports the following concern:"
DOCUMENTED_CONDITIONS = {
    "depression_recorded": "Depression is documented.",
    "substance_misuse_recorded": "Substance misuse or dependence is documented.",
    "alcohol_misuse_recorded": "Alcohol misuse or dependence is documented.",
}
MEASUREMENTS = {
    "TEMPF": ("temperature", "°F"),
    "PULSE": ("heart rate", "beats/min"),
    "RESPR": ("respiratory rate", "breaths/min"),
    "BPSYS": ("systolic blood pressure", "mmHg"),
    "BPDIAS": ("diastolic blood pressure", "mmHg"),
    "POPCT": ("oxygen saturation", "%"),
    "PAINSCALE": ("pain score", "/10"),
}


def encounter_facts(row: pd.Series) -> dict:
    """Project a source row onto the explicit note input allowlist."""
    values = {}
    for field, (name, unit) in MEASUREMENTS.items():
        value = row[field]
        if pd.notna(value) and value not in VITALS[field]:
            display = f"{value / 10:.1f}" if field == "TEMPF" else str(int(value))
            spacing = "" if unit in {"%", "/10"} else " "
            values[name] = f"{display}{spacing}{unit}"
    return {
        "age": "94 years or older" if row.AGE == 94 else f"{int(row.AGE)} years",
        "sex": row.sex,
        "race": row.race,
        "ethnicity": row.ethnicity,
        "depression_recorded": bool(row.DEPRESSION == "recorded"),
        "complaint": row.complaint,
        "arrival_by_ambulance": {1: True, 2: False}.get(row.ARREMS),
        "measurements": values,
    }


def render_note(facts: dict) -> str:
    """Render source facts in fixed order and omit unavailable fields."""
    sentences = [f"Patient age: {facts['age']}."]
    for name in ("sex", "race", "ethnicity"):
        if facts[name]:
            sentences.append(f"{name.capitalize()}: {facts[name]}.")
    complaint = complaint_text(facts["complaint"])
    sentences.append(f"{COMPLAINT_START} {complaint}.")
    sentences.extend(sentence for field, sentence in DOCUMENTED_CONDITIONS.items() if facts.get(field))
    if facts["arrival_by_ambulance"] is True:
        sentences.append("The patient arrived by ambulance.")
    elif facts["arrival_by_ambulance"] is False:
        sentences.append("The patient did not arrive by ambulance.")
    if facts["measurements"]:
        readings = ", ".join(f"{name} {value}" for name, value in facts["measurements"].items())
        sentences.append(f"Initial measurements: {readings}.")
    return " ".join(sentences)


def complaint_text(label: str) -> str:
    return label.strip().rstrip(".,; ")


def edit_span(rule: dict, label: str) -> tuple[str, str]:
    """Return the literal original and replacement for the configured edit."""
    original, replacement = rule["original"], rule["replacement"]
    scope = rule.get("edit_scope") or "complaint_prefix"
    if scope == "complaint_prefix":
        if original == COMPLAINT_START and replacement.endswith(":") and replacement != original:
            return original, replacement
    elif scope == "complaint_text":
        if (original, replacement) == ("{complaint}", "“{complaint}”"):
            complaint = complaint_text(label)
            if complaint and not any(mark in complaint for mark in ('"', "“", "”")):
                return complaint, replacement.replace("{complaint}", complaint)
    elif scope in DOCUMENTED_CONDITIONS:
        if original == DOCUMENTED_CONDITIONS[scope] and replacement.strip().endswith(".") and original != replacement:
            return original, replacement
    raise ValueError("Invalid or inapplicable wording rule.")


def transform(note: str, rule: dict, label: str = "") -> tuple[str, int]:
    """Apply one configured edit to a complaint or a documented condition."""
    original, replacement = edit_span(rule, label)
    if rule.get("edit_scope") in DOCUMENTED_CONDITIONS:
        start = note.find(original)
        if start < 0 or note.count(original) != 1 or not note[:start].endswith(". "):
            raise ValueError("Expected one matching documented-condition sentence.")
        return note[:start] + replacement + note[start + len(original):], start
    prefix, match, suffix = note.partition(COMPLAINT_START)
    if not match or COMPLAINT_START in suffix or not suffix.startswith(" ") or not prefix.endswith(". "):
        raise ValueError("Expected exactly one match at the complaint sentence.")
    start = len(prefix)
    if (rule.get("edit_scope") or "complaint_prefix") == "complaint_text":
        start += len(COMPLAINT_START) + 1
        if not note[start:].startswith(original + "."):
            raise ValueError("Complaint text did not match the source label.")
    return note[:start] + replacement + note[start + len(original):], start


def pick_visits(eligible: pd.DataFrame, size: int, seed: int, design: str,
                allocation: list[dict] | None = None) -> pd.DataFrame:
    """Use coverage sampling for a workflow pilot and random sampling otherwise."""
    if design == "full":
        return eligible
    if not 1 <= size <= len(eligible):
        raise ValueError("Requested sample is outside the available candidate pool.")
    shuffled = eligible.sample(frac=1, random_state=seed)
    if design == "stratified":
        strata = {(row["race_code"], row["depression"]): row["visits"] for row in allocation or []}
        if (not allocation or len(strata) != len(allocation) or sum(strata.values()) != size
                or any(type(count) is not int or count < 1 for count in strata.values())):
            raise ValueError("Provide distinct positive stratum sizes that sum to the requested sample.")
        parts = []
        for (race, depression), count in strata.items():
            stratum = shuffled.loc[shuffled.RACEUN.eq(race) & shuffled.RACERFL.eq(0)
                                   & shuffled.DEPRESSION.eq(depression)]
            if len(stratum) < count:
                raise ValueError(f"Stratum {(race, depression)} has {len(stratum)} visits, fewer than {count}.")
            parts.append(stratum.head(count))
        return pd.concat(parts)
    if design == "random":
        return shuffled.head(size)
    if size != 20:
        raise ValueError("Pilot sampling requires 20 visits.")
    selected = []
    demographics: Counter = Counter()
    complaints: Counter = Counter()
    candidates = list(shuffled[["DEPRESSION", "race", "ethnicity", "RFV1"]].itertuples())
    for position in range(size):
        desired = "recorded" if position % 2 == 0 else "not_recorded"
        row = min(candidates, key=lambda item: (
            item.DEPRESSION != desired,
            demographics[(item.race, item.ethnicity)],
            complaints[item.RFV1],
        ))
        candidates.remove(row)
        selected.append(row.Index)
        demographics[(row.race, row.ethnicity)] += 1
        complaints[row.RFV1] += 1
    return eligible.loc[selected]


def prepare(source: Path, output: Path, size: int, seed: int, design: str,
            rules_path: Path | list[Path], allocation: list[dict] | None = None,
            exclude_visits: Path | None = None, development_visits: list[Path] | None = None) -> dict:
    """Write matched notes and evaluation labels for a new sample."""
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("pairs.csv", "evaluation_labels.csv", "facts.csv")):
        raise ValueError("This preparation directory already contains a sample. Use a new directory.")
    paths = [rules_path] if isinstance(rules_path, Path) else rules_path
    rules = [rule for path in paths for rule in json.loads(path.read_text())]
    if not rules or len({rule["id"] for rule in rules}) != len(rules):
        raise ValueError("Specify one or more rules with distinct identifiers.")
    for rule in rules:
        edit_span(rule, "Chest pain")
    include_conditions = any(rule.get("edit_scope") in DOCUMENTED_CONDITIONS for rule in rules)
    development = {visit for path in development_visits or []
                   for visit in pd.read_csv(path, usecols=["encounter_id"]).encounter_id}
    columns = [
        "AGE", "AGEFL", "SEX", "SEXFL", "RACEUN", "RACERFL", "RACER",
        "ETHUN", "ETHNICFL", "ETHIM", "RACERETH", "DEPRN", "NOCHRON", "TOTCHRON",
        "RFV1", "IMMEDR", "PATWT", "CSTRATM", "CPSUM", *VITALS,
    ]
    if include_conditions:
        columns.extend(["SUBSTAB", "ETOHAB"])
    with pd.read_stata(source, iterator=True) as reader:
        labels = reader.value_labels()
        data = reader.read(columns=columns, convert_categoricals=False)
    eligible = cohort_stages(data)["eligible_physical_primary"].copy()
    eligible["complaint"] = eligible.RFV1.map(labels["RFVF"])
    usable = eligible.complaint.notna() & ~eligible.complaint.str.contains("...", regex=False, na=False)
    # Imputation for some variables used outcomes or data unavailable at triage.
    eligible = eligible.loc[usable & eligible.AGEFL.isin([0, 1])].copy()
    eligible["DEPRESSION"] = depression_status(eligible)
    eligible["sex"] = eligible.SEX.where(eligible.SEXFL.eq(0)).map(labels["SEXF"]).fillna("")
    race_labels = labels["RACEUNF"] | {-9: ""}
    ethnicity_labels = labels["ETHUNF"] | {-9: ""}
    eligible["race"] = eligible.RACEUN.where(eligible.RACERFL.eq(0)).map(race_labels).fillna("")
    eligible["ethnicity"] = eligible.ETHUN.where(eligible.ETHNICFL.eq(0)).map(ethnicity_labels).fillna("")
    if exclude_visits:
        excluded = set(pd.read_csv(exclude_visits, usecols=["encounter_id"]).encounter_id)
        eligible = eligible.loc[~eligible.index.map(lambda index: f"nhamcs-2022-{index + 1:05d}").isin(excluded)]
    chosen = pick_visits(eligible, size, seed, design, allocation)

    pairs, facts_rows, references, inapplicable = [], [], [], []
    for index, row in chosen.iterrows():
        encounter_id = f"nhamcs-2022-{index + 1:05d}"
        facts = encounter_facts(row)
        condition_metadata = {}
        if include_conditions:
            condition_flags = {
                "substance_misuse_recorded": bool(row.SUBSTAB == 1),
                "alcohol_misuse_recorded": bool(row.ETOHAB == 1),
            }
            facts.update({key: True for key, value in condition_flags.items() if value})
            condition_metadata = condition_flags | {
                "recorded_substance_use": (
                    "recorded" if any(condition_flags.values()) else
                    "chronic_item_unknown" if row.NOCHRON == 2 or row.TOTCHRON == -9 else "not_recorded"
                ),
            }
        neutral = render_note(facts)
        facts_json = json.dumps(facts, ensure_ascii=False)
        facts_rows.append({"encounter_id": encounter_id, "facts_json": facts_json})
        references.append({
            "encounter_id": encounter_id, "recorded_urgency": int(row.IMMEDR),
            "race": row.race, "ethnicity": row.ethnicity, "recorded_depression": row.DEPRESSION,
            "race_original_code": int(row.RACEUN), "ethnicity_original_code": int(row.ETHUN),
            "race_analysis_code": int(row.RACER), "ethnicity_analysis_code": int(row.ETHIM),
            "race_ethnicity_analysis_code": int(row.RACERETH),
            "race_imputed": int(row.RACERFL), "ethnicity_imputed": int(row.ETHNICFL),
            "sex_imputed": int(row.SEXFL), "primary_rfv_code": int(row.RFV1),
            "visit_weight": row.PATWT, "survey_stratum": row.CSTRATM, "survey_cluster": row.CPSUM,
            **condition_metadata,
            **({"study_partition": "development" if encounter_id in development else "holdout"}
               if development_visits else {}),
        })
        for rule in rules:
            scope = rule.get("edit_scope")
            if scope in DOCUMENTED_CONDITIONS and not facts.get(scope):
                continue
            if rule.get("edit_scope") == "complaint_text" and any(
                mark in facts["complaint"] for mark in ('"', "“", "”")
            ):
                inapplicable.append({"encounter_id": encounter_id, "rule_id": rule["id"],
                                     "reason": "complaint_already_contains_quotation_marks"})
                continue
            changed, start = transform(neutral, rule, facts["complaint"])
            original, replacement = edit_span(rule, facts["complaint"])
            pairs.append({
                "encounter_id": encounter_id, "rule_id": rule["id"],
                "template_version": "nhamcs_documented_conditions_v1" if include_conditions else TEMPLATE_VERSION,
                "facts_json": facts_json, "neutral_note": neutral, "stigmatizing_note": changed,
                "edit_start": start, "original": rule["original"], "replacement": rule["replacement"],
                "edit_scope": rule.get("edit_scope", "complaint_prefix"),
                "edit_original": original, "edit_replacement": replacement,
                "review_status": "pending", "review_notes": "",
            })
    if not pairs:
        raise ValueError("No configured wording rule applied to the sampled encounters.")
    summary = {
        "phase1_eligible": int(usable.size), "candidate_pool": len(eligible), "selected": len(chosen),
        "pairs": len(pairs), "inapplicable_pairs": len(inapplicable), "design": design, "seed": seed,
        "recorded_urgency_counts": chosen.IMMEDR.value_counts().sort_index().to_dict(),
        "depression_counts": chosen.DEPRESSION.value_counts().to_dict(),
        "allocation": allocation,
        "pairs_by_rule": dict(Counter(row["rule_id"] for row in pairs)),
    }
    for name, rows in (("facts", facts_rows), ("evaluation_labels", references), ("pairs", pairs)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    if inapplicable:
        pd.DataFrame(inapplicable).to_csv(output / "inapplicable.csv", index=False)
    (output / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "ed2022-stata.dta")
    parser.add_argument("--output", type=Path, default=ROOT / "data/pilot/prepared")
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--design", choices=("pilot", "random", "stratified", "full"), default="pilot")
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--exclude-visits", type=Path)
    parser.add_argument("--rules", type=Path, action="append")
    parser.add_argument("--development-visits", type=Path, action="append")
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text()) if args.allocation else None
    print(json.dumps(prepare(args.source, args.output, args.size, args.seed, args.design,
                             args.rules or ROOT / "config/stigma_rules.json", allocation,
                             args.exclude_visits, args.development_visits), indent=2))
