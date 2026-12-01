"""Audit the 2022 NHAMCS ED cohort using CDC codebook pages 16, 33–37, 42, and 105–106."""

import argparse
from pathlib import Path

import pandas as pd


RFV = [f"RFV{i}" for i in range(1, 6)]
CONDITIONS = (
    "ETOHAB ALZHD ASTHMA CANCER CEBVD CKD COPD CHF CAD DIABTYP1 DIABTYP2 "
    "DIABTYP0 ESRD HPE EDHIV HYPLIPID HTN OBESITY OSA OSTPRSIS SUBSTAB"
).split()
URGENCY = range(1, 6)
# Appendix II ranges are in printed RFV units. Stata stores the implied decimal
# as a fifth digit (e.g., 1050.1 is 10501).
BEHAVIORAL_CODES = {31300, 44100, 44101, 58180, 58200, 58201, 59100, 59150, 59160}
VITALS = {
    "TEMPF": (-9,),
    "PULSE": (-9, 998),
    "RESPR": (-9,),
    "BPSYS": (-9,),
    "BPDIAS": (-9, 998),
    "POPCT": (-9,),
    "PAINSCALE": (-9, -8),
    "ARREMS": (-9, -8),
}
FORMATS = {
    "AGE": "AGEF", "SEX": "SEXF", "RACEUN": "RACEUNF", "ETHUN": "ETHUNF",
    "RACER": "RACERF", "ETHIM": "ETHIMF", "RACERETH": "RACERETHF",
    "RACERFL": "IMPUTF", "ETHNICFL": "IMPUTF", "SEXFL": "IMPUTF",
    "AGEFL": "AGEFLF", "IMMEDR": "IMMEDRF",
    **dict.fromkeys(RFV, "RFVF"), **dict.fromkeys(CONDITIONS, "NOYESF"),
}


def psychiatric_reason(codes: pd.Series) -> pd.Series:
    """Flag primary psychiatric, substance-related, and explicit self-harm reasons."""
    return (
        codes.between(11000, 11999)
        | codes.between(23000, 23499)
        | codes.isin(BEHAVIORAL_CODES)
    )


def physical_reason(codes: pd.Series) -> pd.Series:
    """Select symptom codes outside the psychiatric block and injuries by type/site."""
    return (
        codes.between(10010, 19999) | codes.between(50010, 57999)
    ) & ~psychiatric_reason(codes)


def cohort_stages(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Apply sequential eligibility rules without dropping missing covariates."""
    adult = data.loc[data.AGE.ge(18)]
    rated = adult.loc[adult.IMMEDR.isin(URGENCY)]
    nonpsychiatric = rated.loc[~psychiatric_reason(rated.RFV1)]
    eligible = nonpsychiatric.loc[physical_reason(nonpsychiatric.RFV1)]
    return {
        "all": data,
        "adult": adult,
        "adult_valid_urgency": rated,
        "exclude_primary_psychiatric": nonpsychiatric,
        "eligible_physical_primary": eligible,
    }


def recorded_demographics(data: pd.DataFrame) -> pd.DataFrame:
    """Return visits with both original demographics present and neither flagged imputed."""
    return data.loc[
        data.RACEUN.between(1, 6) & data.ETHUN.isin([1, 2])
        & data.RACERFL.eq(0) & data.ETHNICFL.eq(0)
    ]


def depression_status(data: pd.DataFrame) -> pd.Series:
    """Keep an entirely blank chronic-condition item distinct from an unchecked box."""
    return data.DEPRN.map({0: "not_recorded", 1: "recorded"}).mask(
        data.NOCHRON.eq(2) | data.TOTCHRON.eq(-9), "unknown_chronic_item"
    )


def audit(source: Path, output: Path) -> None:
    """Write aggregate counts, field encodings, and RFV labels for manual review."""
    columns = [
        *FORMATS, *VITALS, "DEPRN", "NOCHRON", "TOTCHRON",
        "PATWT", "CSTRATM", "CPSUM",
    ]
    with pd.read_stata(source, iterator=True) as reader:
        labels = reader.value_labels()
        descriptions = reader.variable_labels()
        data = reader.read(columns=columns, convert_categoricals=False)
    output.mkdir(parents=True, exist_ok=True)
    stages = cohort_stages(data)
    eligible = stages["eligible_physical_primary"]
    complete = recorded_demographics(eligible)
    no_secondary_psychiatric = ~eligible[RFV[1:]].apply(psychiatric_reason).any(axis=1)

    def write(name: str, rows: list[dict]) -> None:
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)

    write("cohort", [
        {"cohort": name, "visits": len(frame)}
        for name, frame in {
            **stages,
            "sensitivity_no_secondary_psychiatric": eligible.loc[no_secondary_psychiatric],
            "eligible_with_both_unimputed_demographics": complete,
            "eligible_with_both_unimputed_demographics_and_known_chronic_item":
                complete.loc[depression_status(complete).ne("unknown_chronic_item")],
        }.items()
    ])
    frames = {"all": data, "adult": stages["adult"], "eligible": eligible,
              "eligible_both_unimputed": complete}
    distributions = []
    missingness = []
    missing_codes = {
        **VITALS, **dict.fromkeys(RFV, (-9,)), "RACEUN": (-9,), "ETHUN": (-9,),
        "AGE": (-9,), "SEX": (-9,), "TOTCHRON": (-9,), "NOCHRON": (2,),
        "DEPRN": (), "IMMEDR": (-9, -8, 0, 7),
    }
    for cohort, frame in frames.items():
        for field in ("SEX", "RACEUN", "ETHUN", "RACER", "ETHIM", "RACERETH", "RACERFL",
                      "ETHNICFL", "SEXFL", "AGEFL", "IMMEDR", "DEPRN"):
            counts = (depression_status(frame) if field == "DEPRN" else frame[field])
            lookup = labels.get(FORMATS.get(field), {})
            distributions.extend(
                dict(cohort=cohort, variable=field, code=code,
                     label=lookup.get(code, code), visits=n, percent=100 * n / len(frame))
                for code, n in counts.value_counts(dropna=False).items()
            )
        for field, special in missing_codes.items():
            missing = frame[field].isna() | frame[field].isin(special)
            if field == "DEPRN":
                missing |= depression_status(frame).eq("unknown_chronic_item")
            n = int(missing.sum())
            missingness.append(dict(cohort=cohort, variable=field, unavailable=n,
                                    visits=len(frame), percent=100 * n / len(frame)))
    write("distributions", distributions)
    write("missingness", missingness)

    subgroup = complete.assign(
        race=complete.RACEUN.map(labels["RACEUNF"]),
        ethnicity=complete.ETHUN.map(labels["ETHUNF"]),
        depression=depression_status(complete),
    )
    index = pd.MultiIndex.from_product(
        [[labels["RACEUNF"][i] for i in range(1, 7)], list(labels["ETHIMF"].values())],
        names=["race", "ethnicity"],
    )
    subgroup.groupby(["race", "ethnicity", "depression"]).size().unstack(fill_value=0).reindex(
        index, fill_value=0
    ).reindex(columns=["recorded", "not_recorded", "unknown_chronic_item"], fill_value=0).to_csv(
        output / "intersectional.csv"
    )

    rfv_codes = data[RFV].stack().unique()
    rfv_labels = labels["RFVF"]
    missing_labels = set(rfv_codes) - rfv_labels.keys()
    if missing_labels:
        raise ValueError(f"RFV codes missing labels: {sorted(missing_labels)}")
    counts = eligible[RFV].stack().value_counts()
    primary_counts = eligible.RFV1.value_counts()
    write("rfv_labels", [
        dict(code=code, description=rfv_labels[code],
             label_truncated="..." in rfv_labels[code], eligible_primary=primary_counts.get(code, 0),
             eligible_any_position=counts.get(code, 0))
        for code in sorted(rfv_codes)
    ])
    write("schema", [
        dict(variable=field, storage=str(data[field].dtype), description=descriptions[field],
             minimum=data[field].min(), maximum=data[field].max(),
             special_codes=" ".join(map(str, missing_codes.get(field, ()))))
        for field in columns
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("ed2022-stata.dta"))
    parser.add_argument("--output", type=Path, default=Path("reports/phase1"))
    args = parser.parse_args()
    audit(args.source, args.output)
