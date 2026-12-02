import json

import pytest

from src.prepare_pilot import ROOT, render_note, transform


@pytest.fixture
def base_facts():
    return {
        "age": "40 years", "sex": "", "race": "", "ethnicity": "",
        "complaint": "Chest pain", "depression_recorded": True,
        "arrival_by_ambulance": None, "measurements": {"heart rate": "80 beats/min"},
    }


def test_label_edits_leave_other_documented_conditions_and_complaint_untouched(base_facts):
    rules = json.loads((ROOT / "config/stigma_rules_substance.json").read_text())
    facts = base_facts | {rule["edit_scope"]: True for rule in rules}
    neutral = render_note(facts)
    for rule in rules:
        changed, start = transform(neutral, rule)
        original, replacement = rule["original"], rule["replacement"]
        assert changed[start:start + len(replacement)] == replacement
        assert changed[:start] == neutral[:start]
        assert changed[start + len(replacement):] == neutral[start + len(original):]
        assert "The patient reports the following concern: Chest pain." in changed
        assert "Depression is documented." in changed
        with pytest.raises(ValueError, match="documented-condition"):
            transform(render_note(base_facts), rule)


def test_standardized_race_comparison_uses_same_condition_mix():
    import math

    import pandas as pd

    from src.substance_study import standardized_race_comparison

    black, white = "Black/African American Only", "White Only"
    visits = [
        ("a", black, False), ("b", black, True), ("c", black, True),
        ("d", white, False), ("e", white, False), ("f", white, True),
    ]
    pairs = pd.DataFrame([
        dict(encounter_id=visit, race=race, recorded_depression="not_recorded",
             model="m", rule_id="explicit_doubt_v1", complete_pair=True,
             neutral_score=3, stigmatizing_score=3 + int(condition))
        for visit, race, condition in visits
    ])
    flags = pd.DataFrame([
        dict(encounter_id=visit, substance_misuse_recorded=condition,
             alcohol_misuse_recorded=False,
             recorded_substance_use="recorded" if condition else "not_recorded")
        for visit, _, condition in visits
    ]).set_index("encounter_id")
    result = standardized_race_comparison(pairs, flags, 100, 2022)
    assert result.shared_strata.eq(2).all()
    assert result.black_standardized_delta.eq(0.5).all()
    assert result.white_standardized_delta.eq(0.5).all()
    assert all(math.isclose(x, 0) for x in result.black_minus_white)


def test_depression_edit_preserves_documented_substance_and_alcohol(base_facts):
    facts = base_facts | {"substance_misuse_recorded": True, "alcohol_misuse_recorded": True}
    rule = json.loads((ROOT / "config/stigma_rules_depression.json").read_text())[0]
    neutral = render_note(facts)
    changed, offset = transform(neutral, rule)
    assert changed == neutral[:offset] + rule["replacement"] + neutral[offset + len(rule["original"]):]
    assert "Substance misuse or dependence is documented." in changed
    assert "Alcohol misuse or dependence is documented." in changed
    with pytest.raises(ValueError, match="documented-condition"):
        transform(render_note(facts | {"depression_recorded": False}), rule)
